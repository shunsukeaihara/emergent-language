// Six-cell emergent communication, C++17. See README.md for build and usage.
// The only inter-agent message is the payload of a Word. Training and evaluation
// use distinct RNG streams. No gradients, codebook or target cross the channel.
#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(VECTOR_TANH) && defined(__AVX512F__) && defined(__GLIBC__)
#include <immintrin.h>
extern "C" __m512d _ZGVeN8v_tanh(__m512d);
#endif

namespace experiment {
using namespace std;
constexpr int C = 6, H = 8, N = 16, L = 12, Turns = 4;
constexpr int Solo = 96000, Dialogue = 224000, Batch = 16;
constexpr int All = (1 << C) - 1, Ear = 1 << 16;
using RNG = mt19937_64;
using Vec = array<double, H>;
using Word = int;  // sentinel 1 followed by payload, thus 1 alone is silence
constexpr Word Silence = 1;
int length_of(Word m) { return 31 - __builtin_clz(unsigned(m)); }
double uniform(RNG& r) { return (r() >> 11) * 0x1.0p-53; }
double sigmoid(double x) { return 1. / (1. + exp(-x)); }
void require(bool ok, const string& message) {
    if (!ok) throw runtime_error(message);
}
void activate(Vec& a) {
#if defined(VECTOR_TANH) && defined(__AVX512F__) && defined(__GLIBC__)
    _mm512_storeu_pd(a.data(), _ZGVeN8v_tanh(_mm512_loadu_pd(a.data())));
#else
    for (auto& x : a) x = tanh(x);
#endif
}

// Storage offsets match the original initialization. Only 182 independent
// communication coefficients are active. The motor MLP uses 9 separate slots.
constexpr int R = 136, Bit = 200, Bias = 216, Send = 224, Sb = 248;
constexpr int Read = 251, Rb = 315, P = 323;
using Weights = array<double, P>;
int motor_index(int k) { return Send + 3*k + 2; }

struct Net {
    Weights w{}, grad{}, m{}, v{};
    int updates = 0;

    // Input columns and output rows 4..7 are shifted views of 0..3.
    void tie(bool backward) {
        auto link = [&](int dst, int src) {
            if (backward) {
                grad[src] += grad[dst];
                grad[dst] = 0.;
            } else w[dst] = w[src];
        };
        for (int j = 4; j < 8; ++j) {
            for (int h = 0; h < H; ++h) {
                int src = (h + 4) % H;
                link(j*H + h, (j-4)*H + src);
                link(Read + h*H + j, Read + src*H + j-4);
            }
            link(Rb + j, Rb + j-4);
        }
    }

    void initialize() {
        // Orthogonal change of coordinates, then use the third slot for motor.
        for (int j = 0; j <= H; ++j) {
            auto a = &w[Send + 3*j];
            double x = a[0], y = a[1], z = a[2];
            a[0] = (y-x) * (1./sqrt(2.));
            a[1] = (2*z-x-y)/sqrt(6.);
            a[2] = (x+y+z)/sqrt(3.);
        }
        for (int k = 0; k < 9; ++k)
            w[motor_index(k)] = (k == 4 || k == 5 || k == 8) ? 0. : w[64+k]*sqrt(17./2.);
        tie(false);
    }

    void reset_optimizer() { grad = {}; m = {}; v = {}; updates = 0; }

    void update(double lr) {
        tie(true);
        ++updates;
        double norm = 0.;
        for (double a : grad) norm += a*a;
        double scale = 1./max(1., sqrt(norm));
        double rate = lr/(1.-pow(.9, updates)), adjust = 1./(1.-pow(.999, updates));
        for (int j = 0; j < P; ++j) {
            double a = grad[j]*scale;
            m[j] = .9*m[j] + .1*a;
            v[j] = .999*v[j] + .001*a*a;
            w[j] += rate*m[j]/(sqrt(v[j]*adjust) + 1e-8);
        }
        grad = {};
        tie(false);
    }
};

// Learn a motor mask from two observed boards. The repeated four-row block
// applies to cells 4,5 with wraparound. Adaptation occurs in solo play only.
struct Inverse {
    double u[4][4], v[4][4];
    explicit Inverse(int seed) {
        RNG rng(seed);
        for (auto p : {u,v}) for (int k = 0; k < 4; ++k)
            for (double& x : p[k]) x = .5*(uniform(rng)-.5);
    }
    int infer(int x, int y, int motor = -1) {
        int result = 0;
        for (int cell = 0; cell < C; ++cell) {
            int k = cell%4;
            int a = cell < 4 ? x : ((x>>4) | (x<<(C-4)));
            int b = cell < 4 ? y : ((y>>4) | (y<<(C-4)));
            double l = 0, r = 0;
            for (int j = 0; j < 4; ++j) {
                l += u[k][j]*((a>>j&1)*2-1);
                r += v[k][j]*((b>>j&1)*2-1);
            }
            if (l*r > 0.) result |= 1<<cell;
            if (motor >= 0) {
                double step = .025*clamp(double((motor>>cell&1)*2-1)-l*r, -1., 1.);
                for (int j = 0; j < 4; ++j) {
                    u[k][j] += step*r*((a>>j&1)*2-1);
                    v[k][j] += step*l*((b>>j&1)*2-1);
                }
            }
        }
        return result;
    }
};

struct Agent {
    Net net;
    Inverse inverse;
    explicit Agent(int seed) : inverse(seed) {}
};

Vec readout(const Net& n, const Vec& h) {
    Vec l;
    for (int i = 0; i < H; ++i) l[i] = n.w[Rb+i];
    for (int j = 0; j < H; ++j)
        for (int i = 0; i < H; ++i) l[i] += h[j]*n.w[Read+j*H+i];
    return l;
}

Vec recurrent(const Net& n, const Vec& prev, Vec h, int bit) {
    if (bit >= 0) for (int i = 0; i < H; ++i) h[i] += n.w[Bit+bit*H+i];
    for (int j = 0; j < H; ++j)
        for (int i = 0; i < H; ++i) h[i] += prev[j]*n.w[R+j*H+i];
    activate(h);
    return h;
}

// Each role has its own recurrent state. A tape holds exactly one utterance.
// Its backward pass can carry a hidden-state derivative into the previous one.
struct Step {
    Vec h, score;
    int bit, outputs;
};
struct Tape {
    Net& net;
    Step steps[L+2];
    int k = 0, input = 0;
    Vec embedding;
    explicit Tape(Net& n) : net(n) {}
    Vec state() const { return steps[k].h; }
    Step& last() { return steps[k]; }
    void tick(int bit) {
        Vec h;
        for (int i = 0; i < H; ++i) h[i] = embedding[i] + net.w[Bias+i];
        auto next = recurrent(net, state(), h, bit);
        Step& a = steps[++k];
        a.h = next;
        a.bit = bit;
        a.outputs = 0;
        a.score = {};
    }
    void start(int in, Vec previous = {}) {
        input = in;
        steps[0].h = previous;
        embedding = {};
        for (int q = input; q; q &= q-1) {
            int u = __builtin_ctz(q);
            for (int i = 0; i < H; ++i) embedding[i] += net.w[u*H+i];
        }
        activate(embedding);
        tick(-1);
    }
    void append(Word word) {
        for (int j = length_of(word)-1; j >= 0; --j) tick(word>>j&1);
    }
    Vec probabilities() const {
        auto p = readout(net, state());
        for (int j = 0; j < C; ++j) p[j] = sigmoid(p[j]);
        return p;
    }
    double logit(int channel) const {
        double z = net.w[Sb+channel];
        for (int j = 0; j < H; ++j) z += state()[j]*net.w[Send+3*j+channel];
        return z;
    }
    Vec back(double scale, bool speaker, Vec carry = {}) {
        auto& g = net.grad;
        const auto& w = net.w;
        int width = speaker ? 3 : H, head = speaker ? Send : Read, bias = speaker ? Sb : Rb;
        for (int t = k; t > 0; --t) {
            const auto& a = steps[t];
            for (int l = 0; l < a.outputs; ++l) {
                double d = a.score[l]*scale;
                g[bias+l] += d;
                for (int j = 0; j < H; ++j) {
                    int z = head+j*width+l;
                    g[z] += a.h[j]*d;
                    carry[j] += w[z]*d;
                }
            }
            Vec prior{}, de{}, dh;
            for (int i = 0; i < H; ++i) {
                double d = carry[i]*(1.-a.h[i]*a.h[i]);
                g[Bias+i] += d;
                if (a.bit >= 0) g[Bit+a.bit*H+i] += d;
                de[i] = d*(1.-embedding[i]*embedding[i]);
                dh[i] = d;
            }
            for (int j = 0; j < H; ++j) {
                for (int i = 0; i < H; ++i) g[R+j*H+i] += steps[t-1].h[j]*dh[i];
                for (int i = 0; i < H; ++i) prior[j] += w[R+j*H+i]*dh[i];
            }
            for (int q = input; q; q &= q-1) {
                int u = __builtin_ctz(q);
                for (int i = 0; i < H; ++i) g[u*H+i] += de[i];
            }
            carry = prior;
        }
        return carry;
    }
};

// Shared 2-2-1 MLP over (cell, mean of other cells). Training the motor
// and propagating a policy score to the ear are mutually exclusive operations.
int motor(Net& n, const Vec& command, RNG* rng, int recorded = -1, Step* ear = nullptr) {
    auto w = [&](int k) { return n.w[motor_index(k)]; };
    auto g = [&](int k) -> double& { return n.grad[motor_index(k)]; };
    double sum = accumulate(command.begin(), command.begin()+C, 0.);
    Vec h[2]{}, dz{};
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < C; ++i) {
            double x = command[i], other = (sum-x)/double(C-1);
            h[j][i] = w(2*j)*x + w(2*j+1)*other + w(j+4);
        }
        activate(h[j]);
    }
    double common = 0.;
    int action = 0;
    for (int i = 0; i < C; ++i) {
        double l = w(6)*h[0][i] + w(7)*h[1][i] + w(8);
        double p = sigmoid(l);
        int b = recorded >= 0 ? ((recorded>>i)&1) : (rng ? uniform(*rng)<p : l>0.);
        action |= b<<i;
        if (recorded < 0 && !ear) continue;
        double delta = recorded >= 0 ? (b-p)/Batch : b-p;
        if (recorded >= 0) g(8) += delta;
        for (int j = 0; j < 2; ++j) {
            double a = h[j][i], u = delta*w(6+j)*(1.-a*a);
            if (recorded >= 0) {
                g(6+j) += delta*a;
                g(4+j) += u;
                g(2*j) += u*command[i];
                g(2*j+1) += u*((sum-command[i])/double(C-1));
            } else {
                double rest = u*w(2*j+1)/double(C-1);
                common += rest;
                dz[i] += u*w(2*j)-rest;
            }
        }
    }
    if (ear) {
        ear->outputs = C;
        for (int i = 0; i < C; ++i)
            ear->score[i] = (dz[i]+common)*command[i]*(1.-command[i]);
    }
    return action;
}

Vec bits(int z) {
    Vec x{};
    for (int j = 0; j < C; ++j) x[j] = (z>>j)&1;
    return x;
}

void explore(Agent& a, int x, int move) {
    int y = x^move;
    a.inverse.infer(x, y, move);
    int z = a.inverse.infer(x, y);
    motor(a.net, bits(z), nullptr, move);
    Tape t(a.net);
    t.start(z);
    Vec p = t.probabilities();
    t.last().outputs = C;
    for (int i = 0; i < C; ++i) t.last().score[i] = ((z>>i)&1)-p[i];
    t.back(1./Batch, false);
}

// Search uses the speaker's own ear, with exactly the same recurrent transition.
Vec ear_bias(const Net& n) {
    Vec v;
    for (int i = 0; i < H; ++i) v[i] = n.w[16*H+i];
    activate(v);
    for (int i = 0; i < H; ++i) v[i] += n.w[Bias+i];
    return v;
}

double cost(const Vec& l, int z) {
    double loss = 0;
    for (int i = 0; i < C; ++i) {
        double d = (z>>i&1) ? l[i] : -l[i];
        loss += sqrt(d*d+1.)-d;
    }
    return loss;
}

Word propose(const Net& s, int z, const Vec& own, RNG& rng, int probes) {
    Vec ctx = ear_bias(s), start = recurrent(s, own, ctx, -1);
    int best = Silence;
    double low = 1e100;
    for (int r = 0; r < probes; ++r) {
        int path = rng() & ((1<<L)-1);
        Vec v = start;
        int m = Silence;
        for (int k = 0; k < L; ++k) {
            int b = (path>>k)&1;
            v = recurrent(s, v, ctx, b);
            m = m*2+b;
            double c = cost(readout(s,v), z);
            if (c < low) { low = c; best = m; }
        }
    }
    return best;
}

bool draw(double p, RNG* rng) { return rng ? uniform(*rng)<p : p>.5; }
double stop_prob(double p) { return .025+.975*p; }

// Direct emission. At step zero the same vector stores both the first-bit
// score and the silence score. A nonempty utterance can end at any later step.
Word generate(Tape& t, RNG* rng) {
    Word m = Silence;
    for (int k = 0; k < L; ++k) {
        auto& a = t.last();
        a.outputs = 2;
        double end = sigmoid(t.logit(1));
        bool stop = draw(!k && rng ? stop_prob(end) : end, rng);
        if (k) a.score[1] = int(stop)-end;
        if (stop) break;
        double p = sigmoid(t.logit(0));
        int bit = draw(p,rng);
        a.score[0] = bit-p;
        m = 2*m+bit;
        t.tick(bit);
    }
    return m;
}

enum class Reward { Old, Sample, Add, Terminal };
struct Config {
    int probes = 6; // 0 selects the direct policy
    Reward reward = Reward::Old;
    bool terminal() const { return reward == Reward::Terminal; }
    bool actor_credit() const { return reward == Reward::Add || terminal(); }
    bool sample() const { return reward != Reward::Old; }
};
struct Baselines {
    double action = -3., self = -4.15888308336, speaker = 0., actor = 0.;
};
double advantage(double& avg, double score) {
    double d = score-avg;
    avg += .01*d;
    return d;
}

// The legacy signal is private to the speaker, computed after an actual move.
void local_feedback(Tape& self, Tape& voice, int z, int observed,
                    Baselines& stats, bool direct) {
    Vec p = self.probabilities();
    auto& a = self.last();
    a.outputs = C;
    double likelihood = 0.;
    for (int i = 0; i < C; ++i) {
        double target = (z>>i)&1, actual = (observed>>i)&1;
        a.score[i] = .55*target+(1.-.55)*actual-p[i];
        if (direct) likelihood += log(max(1e-10, target ? p[i] : 1-p[i]));
    }
    if (!direct) return;
    double value = -__builtin_popcount(z^observed);
    double adv = (1./C)*advantage(stats.action, value) + (1./C)*advantage(stats.self, likelihood);
    for (int i = 1; i <= voice.k; ++i)
        for (int j = 0; j < 2; ++j) voice.steps[i].score[j] *= adv;
}

struct Outcome { int actions = 0; bool won = false; };
Outcome play(Agent& A, Agent& B, int x, int goal, Config cfg, RNG& voice_rng,
             RNG& act_rng, Baselines& am, Baselines& bm) {
    optional<Tape> voice[Turns], ear[Turns], self[Turns];
    Vec h_voice{}, h_ear{}, h_self{};
    Outcome d;
    int spoken = 0;
    for (int k = 0; k < Turns; ++k) {
        int z = A.inverse.infer(x,goal);
        auto& v = voice[k].emplace(A.net);
        v.start(z,h_voice);
        ++spoken;
        double p = sigmoid(v.logit(1));
        Word word = Silence;
        if (!cfg.probes) word = generate(v,&voice_rng);
        else if (!draw(stop_prob(p), &voice_rng)) {
            word = propose(A.net,z,h_self,voice_rng,cfg.probes);
            v.append(word);
        }
        h_voice = v.state();
        auto& gate = v.steps[1];
        if (cfg.terminal()) {
            gate.outputs = 2;
            gate.score[1] = word == Silence ? .975*p*(1.-p)/stop_prob(p) : -p;
        }
        if (word == Silence) {
            d.won = (x == goal);
            if (!cfg.terminal()) {
                gate.outputs = 2;
                gate.score[1] = (int(d.won)-p)*(cfg.probes ? 1. : 1.6);
                if (cfg.probes) v.back(.1,true);
            }
            break;  // No actor transition on silence, even at the first turn.
        }

        auto& h = ear[k].emplace(B.net);
        h.start(Ear,h_ear);
        h.append(word);
        h_ear = h.state();
        int f = motor(B.net,h.probabilities(),cfg.sample() ? &act_rng : nullptr,
                      -1,cfg.actor_credit() ? &h.last() : nullptr);
        int y = x^f;
        ++d.actions;
        if (!cfg.terminal() || cfg.probes) {
            auto& u = self[k].emplace(A.net);
            u.start(Ear,h_self);
            u.append(word);
            h_self = u.state();
            if (!cfg.terminal())
                local_feedback(u,v,z,A.inverse.infer(x,y),am,!cfg.probes);
        }
        x = y;
    }

    // Episode-level reward covers earlier moves even when the last event is silence.
    if (cfg.actor_credit() && d.actions) {
        double scale = advantage(bm.actor,d.won)/Batch;
        Vec carry{};
        for (int k = d.actions-1; k >= 0; --k) carry = ear[k]->back(scale,false,carry);
    }
    double scale = cfg.terminal() ? advantage(am.speaker,d.won)/Batch : 1./Batch;
    Vec vh{}, eh{};
    for (int k = spoken-1; k >= 0; --k) {
        if (!cfg.terminal() && self[k]) eh = self[k]->back(1./Batch,false,eh);
        if (cfg.terminal() || !cfg.probes) vh = voice[k]->back(scale,true,vh);
    }
    return d;
}

struct Group {
    vector<Agent> pop;
    RNG pairs, roles, world;
    explicit Group(int seed, const string& path)
        : pairs(seed+65537), roles(seed+320003), world(seed+700001) {
        // The table contains only initial random numbers, rounded through float32.
        ifstream file(path);
        require(bool(file), "Cannot read " + path + " (run from the repository root)");
        string line;
        for (int i = 0; i < N*(seed-4001); ++i) getline(file,line);
        pop.reserve(N);
        for (int i = 0; i < N; ++i) {
            int s, id;
            require(bool(file >> s >> id) && s == seed && id == i, "Invalid initialization row");
            pop.emplace_back(seed+1013+i*85237);
            Net& n = pop.back().net;
            for (double& x : n.w) {
                float f;
                if (!(file >> f) || !isfinite(f)) throw runtime_error("Bad initial coefficient");
                x = f;
            }
            n.initialize();
        }
    }
    template<class Fn> void round(Fn fn) {
        array<int,N> ids;
        iota(ids.begin(),ids.end(),0);
        shuffle(ids.begin(),ids.end(),pairs);
        for (int k = 0; k < N; k += 2) {
            int i = ids[k], j = ids[k+1];
            if (roles()&1) swap(i,j);
            int goal = world()&All, x = world()&All;
            fn(i,j,x,goal);
        }
    }

    void pretrain(int seed) {
        RNG moves(seed+32000911);
        for (int t = 1; t <= Solo; ++t) {
            round([&](int i,int j,int x,int y) {
                explore(pop[i],x,moves()&All);
                explore(pop[j],y,moves()&All);
            });
            if (t == 1 || t%Batch == 0)
                for (auto& a : pop) a.net.update(.02*pow(.05,double(t)/160000));
        }
        for (auto& a : pop) {
            a.net.reset_optimizer();
            for (int x = 0; x <= All; ++x) {
                for (int y = 0; y <= All; ++y)
                    if (a.inverse.infer(x,y) != (x^y)) throw runtime_error("Inverse check failed");
                require(motor(a.net,bits(x),nullptr) == x, "Motor check failed");
            }
        }
    }

    void train(int seed, Config cfg, int steps) {
        array<Baselines,N> stats{};
        RNG words(seed+222222), actions(seed+908170);
        for (int t = 1; t <= steps; ++t) {
            round([&](int i,int j,int x,int goal) {
                play(pop[i],pop[j],x,goal,cfg,words,actions,stats[i],stats[j]);
            });
            if (t%Batch == 0)
                for (auto& a : pop) a.net.update(.008*pow(.1,t/double(Dialogue)));
        }
        for (auto& a : pop) {
            require(a.net.updates == steps/Batch, "Incorrect update count");
            for (double w : a.net.w) require(isfinite(w), "Nonfinite coefficient");
        }
    }
};

// Traverse nonempty words in depth-first order, bit 0 before bit 1.
// Records the best word separately for each requested intention. These caches
// are evaluation-only and contain no information about the actual partner.
struct Search {
    array<Word,All+1> best{};
    array<double,All+1> low;
    array<bool,All+1> reachable{};
    Search() { low.fill(1e100); }

    void visit(Net& n, const Vec& h, const Vec& ctx, Word prefix, int target) {
        if (length_of(prefix) == L) return;
        for (int b : {0,1}) {
            Word word = prefix*2+b;
            auto state = recurrent(n,h,ctx,b);
            Vec l = readout(n,state);
            if (target < 0) {
                Vec p{};
                for (int i = 0; i < C; ++i) p[i] = sigmoid(l[i]);
                reachable[motor(n,p,nullptr)] = true;
            }
            for (int z = target<0 ? 1 : target; z <= (target<0 ? All : target); ++z) {
                double c = cost(l,z);
                if (c < low[z]) { low[z] = c; best[z] = word; }
            }
            visit(n,state,ctx,word,target);
        }
    }
    void run(Net& n, const Vec& own, int target = -1) {
        Vec ctx = ear_bias(n);
        visit(n,recurrent(n,own,ctx,-1),ctx,Silence,target);
    }
};

struct Results {
    int n = 0, success = 0, one = 0, two = 0, three = 0, first = 0, ever = 0;
    int early = 0, timeout = 0, initial_silence = 0;
    int actions = 0, agents = 0, reach = 0, complete = 0, stop0 = 0;
    void add(int count, bool win, bool hit, bool hit_first) {
        actions += count;
        ++n;
        success += win;
        one += win && count==1;
        two += win && count==2;
        three += win && count==3;
        first += hit_first;
        ever += hit;
        early += !win && count < Turns;
        timeout += count == Turns;
        initial_silence += count==0;
    }
    Results& operator+=(const Results& r) {
        actions += r.actions;
        n += r.n;
        success += r.success;
        one += r.one;
        two += r.two;
        three += r.three;
        first += r.first;
        ever += r.ever;
        early += r.early;
        timeout += r.timeout;
        initial_silence += r.initial_silence;
        agents += r.agents;
        reach += r.reach;
        complete += r.complete;
        stop0 += r.stop0;
        return *this;
    }
    void print(string seed, Config cfg, int steps, bool full, bool self) const {
        require(one+two+three == success && success+early+timeout == n &&
                success <= ever && first <= ever && n == agents*All*(self ? 1 : N-1),
                "Inconsistent evaluation counts");
        cout << seed << ',' << steps << ',' << cfg.probes << ','
             << array<string,4>{"old","sample","add","terminal"}[int(cfg.reward)] << ','
             << (full ? "all" : "native") << ',' << (self ? "self" : "peer") << ','
             << n << ',' << success << ',' << one << ',' << two << ',' << three << ','
             << first << ',' << ever << ',' << early << ',' << timeout << ','
             << initial_silence << ',' << agents << ',' << complete << ',' << stop0 << ','
             << fixed << setprecision(8) << double(reach)/agents << ','
             << 100.*success/n << ',' << 100.*one/n << ',' << actions << ',';
        if (actions) cout << 100.*success/actions;
        cout << '\n';
    }
};
using Scores = array<array<Results,2>,2>;

struct Trace { int speaker = -1, listener = -1, delta = -1; };

void evaluate(Group& g, int seed, Config cfg, Scores& output, Trace trace = {}) {
    for (int i = 0; i < N; ++i) {
        Net& s = g.pop[i].net;
        Search root;
        root.run(s,{});
        int reach = count(root.reachable.begin()+1,root.reachable.end(),true);
        Tape zero(s);
        zero.start(0);
        for (auto& mode : output) for (auto& r : mode) {
            ++r.agents;
            r.reach += reach;
            r.complete += reach == All;
            r.stop0 += zero.logit(1)>0;
        }
        map<uint64_t,Word> cache;
        for (int d = 1; d <= All; ++d) for (int j = 0; j < N; ++j) {
            auto& listener = g.pop[j].net;
            for (int full : {1,0}) {
                RNG picks(1000000000ULL+seed*65536ULL+i*1024ULL+d*16ULL+j);
                bool show = i==trace.speaker && j==trace.listener && d==trace.delta;
                if (show)
                    cerr << (full ? "all" : "native") << " | " << i << " -> " << j
                         << " | start " << bitset<C>(0) << " | goal " << bitset<C>(d) << '\n';
                Vec voice{}, own{}, ear{};
                int z = d, moves = 0;
                uint64_t history = 0;
                bool win = false, hit = false, first = false;
                for (int k = 0; k < Turns; ++k) {
                    // Inverse was checked on all 4096 board pairs in pretrain().
                    Tape v(s);
                    v.start(z,voice);
                    if (v.logit(1)>0) { win = z==0; break; }
                    // A fourth action leaves no opportunity to stop.
                    if (k == Turns-1) { moves = Turns; break; }
                    Word word;
                    if (full) {
                        if (!k) word = root.best[z];
                        else {
                            uint64_t key = (history<<C) | z;
                            auto [it,unused] = cache.try_emplace(key,Silence);
                            if (unused) {
                                Search tree;
                                tree.run(s,own,z);
                                it->second = tree.best[z];
                            }
                            word = it->second;
                        }
                        v.append(word);
                    } else if (cfg.probes) {
                        word = propose(s,z,own,picks,cfg.probes);
                        v.append(word);
                    } else {
                        word = generate(v,nullptr);
                        if (word == Silence) { win = z==0; break; }
                    }
                    if (word <= Silence) throw runtime_error("Empty word scheduled an action");
                    history = (history<<(L+1)) | word;
                    voice = v.state();
                    Tape u(s), h(listener);
                    u.start(Ear,own);
                    u.append(word);
                    own = u.state();
                    h.start(Ear,ear);
                    h.append(word);
                    ear = h.state();
                    int action = motor(listener,h.probabilities(),nullptr);
                    z ^= action;
                    if (show)
                        cerr << "  " << k+1 << "  word " << bitset<L+1>(word).to_string().substr(L+1-length_of(word))
                             << "  flip " << bitset<C>(action) << "  board " << bitset<C>(d^z) << '\n';
                    ++moves;
                    if (!k) first = z==0;
                    hit |= z==0;
                }
                if (show) cerr << (moves==Turns ? "  turn 4: timeout (action omitted)" :
                                   win ? "  silence: success" : "  silence: failure") << '\n';
                output[full][i==j].add(moves,win,hit,first);
            }
        }
    }
}

// In-process checks exercise the same transition, score and learning paths.
void tests() {
    for (int m = 2; m < (1<<(L+1)); ++m) {
        int w = Silence;
        for (int j = length_of(m)-1; j >= 0; --j) w = 2*w+(m>>j&1);
        require(w==m,"Message serialization");
    }
    for (int probes : {0,6}) for (auto reward : {Reward::Old,Reward::Sample,Reward::Add,Reward::Terminal}) {
        Agent a(10), b(11);
        RNG words(24), moves(35), untouched = moves;
        a.net.w[Sb+1] = 60.;
        Baselines pa, pb;
        auto d = play(a,b,0,1,{probes,reward},words,moves,pa,pb);
        require(!d.actions && !d.won && moves==untouched && b.net.grad==Weights{} &&
                pb.actor==0., "Actor updated on first silence");
        d = play(a,b,0,0,{probes,reward},words,moves,pa,pb);
        require(!d.actions && d.won && moves==untouched, "Initial goal");
    }
    Agent a(1), b(2);
    RNG words(1), moves(1);
    Baselines pa,pb;
    // A positive hidden state after receiving either bit flips the stop decision.
    a.net.w[Sb+1] = -50.;
    a.net.w[Send+1] = 100.;
    a.net.w[Bit] = a.net.w[Bit+H] = 4.;
    a.net.w[R] = 4.;
    b.net.w[motor_index(8)] = 50.;
    auto d = play(a,b,0,All,{0,Reward::Terminal},words,moves,pa,pb);
    require(d.won && d.actions==1 && pb.actor==.01 && pa.speaker==.01,
            "Terminal reward after one action");
    require(a.net.grad[Sb]!=0., "Lost first-bit score");
    Search tree;
    tree.run(a.net,{});
    require(tree.best[1] == 2, "First candidate must win a tie");
    // Check the actor gradient through the frozen MLP on a fixed sampled action.
    Net n;
    for (int i = 0; i < 9; ++i) n.w[motor_index(i)] = (i-3)*.21;
    Vec logits{.1,.2,-.3,.4,-.5,.6};
    auto command = [](Vec l) {
        for (auto& x : l) x = sigmoid(x);
        return l;
    };
    Step ear{};
    int f = motor(n,command(logits),&moves,-1,&ear);
    auto log_prob = [&](Vec l) {
        Vec p = command(l);
        double sum = accumulate(p.begin(),p.begin()+C,0.), result = 0.;
        auto w = [&](int k) { return n.w[motor_index(k)]; };
        for (int i = 0; i < C; ++i) {
            double log_odds = w(8);
            for (int j = 0; j < 2; ++j)
                log_odds += w(6+j)*tanh(w(2*j)*p[i]+w(2*j+1)*(sum-p[i])/(C-1)+w(4+j));
            result += log(sigmoid((f>>i&1) ? log_odds : -log_odds));
        }
        return result;
    };
    for (int i = 0; i < C; ++i) {
        Vec left = logits, right = logits;
        left[i] -= 1e-5;
        right[i] += 1e-5;
        double deriv = (log_prob(right)-log_prob(left))/2e-5;
        require(abs(ear.score[i]-deriv)<1e-8,"Actor derivative");
    }
    require(n.grad == Weights{}, "Frozen MLP received gradients");
    cout << "PASS\n";
}

int number(const string& s, int lo, int hi) {
    size_t pos = 0;
    int x = stoi(s,&pos);
    require(pos==s.size() && lo<=x && x<=hi, "Out of range: "+s);
    return x;
}
int run(int argc, char** argv) {
    Config cfg;
    Trace trace;
    int seed = 4001, seeds = 1, steps = Dialogue;
    string path = "data/initial.tsv";
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--test") { tests(); return 0; }
        if (arg == "--help") {
            cout << "experiment [--probes 0..16] [--reward old|sample|add|terminal]\n"
                    "           [--seed 4001..4016] [--seeds 1..16] [--steps 0..224000]\n"
                    "           [--trace SPEAKER LISTENER DELTA] [--init data/initial.tsv] [--test]\n"
                    "0 probes = direct. Default: 6 probes, old, 4001, 1 seed, 224000 dialogues.\n";
            return 0;
        }
        require(i+1<argc,"Missing argument for "+arg);
        string v = argv[++i];
        if (arg == "--probes") cfg.probes = number(v,0,16);
        else if (arg == "--seed") seed = number(v,4001,4016);
        else if (arg == "--seeds") seeds = number(v,1,16);
        else if (arg == "--steps") steps = number(v,0,Dialogue);
        else if (arg == "--init") path = v;
        else if (arg == "--trace") {
            require(i+2<argc,"Expected --trace SPEAKER LISTENER DELTA");
            trace.speaker = number(v,0,N-1);
            trace.listener = number(argv[++i],0,N-1);
            trace.delta = number(argv[++i],1,All);
        }
        else if (arg == "--reward") {
            if (v=="old") cfg.reward = Reward::Old;
            else if (v=="sample") cfg.reward = Reward::Sample;
            else if (v=="add") cfg.reward = Reward::Add;
            else if (v=="terminal") cfg.reward = Reward::Terminal;
            else throw runtime_error("Unknown reward: "+v);
        } else throw runtime_error("Unknown option: "+arg);
    }
    require(seed+seeds<=4017 && steps%Batch==0,"Last seed must be <=4016 and steps a multiple of 16");
    cout << "seed,dialogues,probes,reward,evaluation,partner,n,success,one,two,three,"
            "first,ever,early,timeout,noact,agents,complete,stop0,mean_reachable,success_pct,one_pct,actions,efficiency_pct\n";
    Scores total{};
    for (int s = seed; s < seed+seeds; ++s) {
        cerr << "seed " << s << " | solo " << Solo << " | dialogues " << steps << endl;
        Group g(s,path);
        g.pretrain(s);
        g.train(s,cfg,steps);
        Scores score{};
        evaluate(g,s,cfg,score,trace);
        for (int full : {1,0}) for (int self : {0,1}) {
            const auto& r = score[full][self];
            r.print(to_string(s),cfg,steps,full,self);
            total[full][self] += r;
        }
        cout.flush();
    }
    if (seeds>1) for (int full : {1,0}) for (int self : {0,1})
        total[full][self].print("total",cfg,steps,full,self);
    return 0;
}
} // namespace experiment

int main(int argc, char** argv) {
    try { return experiment::run(argc,argv); }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 2;
    }
}
