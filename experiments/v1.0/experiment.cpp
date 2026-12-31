#include "model.hpp"
#include <charconv>
#include <limits>
#include <map>
#include <sstream>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <string>
#include <filesystem>

using namespace std;
namespace transfer {
using Voice = Network<6,3>;
using Hand = Network<4,5>;
constexpr int batch = 32;

void check(bool ok, const string& why) {
    if (!ok) throw runtime_error(why);
}

struct Agent {
    Voice voice;
    Hand hand;
    // Map the shared recurrent, state, symbol and bias parameters.
    // Only the voice copy owns their optimizer state.
    template<class F> void tied(F f) {
        for (int i=0; i<16; ++i) f(i,i);
        for (int i=0; i<4; ++i) {
            f(Voice::B+i, Hand::B+i);
            for (int j=0; j<4; ++j)
                f(Voice::U+6*i+j+(j>=2 ? 2 : 0), Hand::U+4*i+j);
        }
    }
    void sync() {
        tied([&](int i, int j){ hand.w[j]=voice.w[i]; });
    }
    void update(int t, bool shared, double lr) {
        if (shared) tied([&](int i, int j){
            voice.grad[i]+=hand.grad[j];
            hand.grad[j]=0;
        });
        voice.update(t,lr);
        hand.update(t,lr);
        if (shared) sync();
    }
};

using Pair = array<Agent,2>;
Pair initial(int seed, bool shared) {
    Engine rng(seed);
    Pair pair;
    for (auto& a : pair) {
        a.voice.init(rng);
        a.hand.init(rng);
        if (shared) a.sync();
    }
    return pair;
}

Vec<6> scene(int x, int g) {
    return {double(x>>1), double(x&1), double(g>>1), double(g&1), 0, 0};
}
Vec<4> world(int x) { return {double(x>>1), double(x&1), 0, 0}; }

int write_bit(int x, int op) {
    int mask = op < 2 ? 2 : 1;
    return (op&1) ? x|mask : x&~mask;
}

// If forced, replay a received utterance to recover the speaker state and
// its exact likelihood, including voluntary stop for one-symbol messages.
string speak(Voice::Run& r, Stream rng, const string& forced = "") {
    string msg;
    for (int i=0; i<2; ++i) {
        auto p = r.probabilities(2+i);
        int a = forced.empty() ? sample(p,rng,2+i) :
                (i == int(forced.size()) ? 2 : forced[i]-'a');
        r.choose(p,a);
        if (a==2) break;
        msg += char('a'+a);
        r.push({0,0,0,0,double(a==0),double(a==1)});
    }
    return msg;
}

void listen(Hand::Run& r, int x, const string& msg) {
    r.push(world(x));
    for (char c : msg) r.push({0,0,double(c=='a'),double(c=='b')});
}

struct Outcome {
    int x = 0;
    string ops;
    Vec<5> first{};
};

struct Trace {
    ostream& log;
    string phase;
    int index = 0, turn = 0;
    uint64_t state = 0;
    size_t writes = 0;
    double stop = 0;
    void record(const string& why) const {
        log << phase << ' ' << index << ' ' << turn << ' ' << state << ' '
            << writes << ' ' << stop << ' ' << why << endl;
    }
};

Outcome act(Hand::Run& r, int x, Stream rng, Trace& trace) {
    Outcome out;
    trace.writes=0;
    while (true) {
        trace.state=rng.state;
        auto p = r.probabilities();
        if (out.ops.empty()) out.first=p;
        trace.stop=p[4];
        if (trace.writes==72) trace.record("long");
        int a=r.choose(p,sample(p,rng));
        if (a==4) break;
        x=write_bit(x,a);
        out.ops+=char('0'+a);
        ++trace.writes;
        r.push(world(x));
    }
    out.x=x;
    return out;
}

// C: classify the actor's own observed outcome using the distance between
// the first listening state and the four possible intention states.
double associate(Voice& voice, Hand::Run& actor, size_t pos, int x, int outcome) {
    auto& step=actor.tape.at(pos);
    vector<Voice::Run> goals;
    Vec<4> p{};
    for (int u=0; u<4; ++u) {
        auto& r=goals.emplace_back(voice,true);
        r.push(scene(x,u));
        double d2=0;
        for (int j=0; j<4; ++j) {
            double d=step.h[j]-r.h[j];
            d2+=d*d;
        }
        p[u]=exp(-d2);
    }
    double sum=accumulate(p.begin(),p.end(),0.);
    for (int u=0; u<4; ++u) {
        double factor=2*((u==outcome)-p[u]/sum)/batch;
        for (int j=0; j<4; ++j) {
            double d=factor*(step.h[j]-goals[u].h[j]);
            step.extra[j]+=d;
            goals[u].tape.back().extra[j]=-d;
        }
        goals[u].backward(0);
    }
    return -log(p[outcome]/sum);
}

struct Keys {
    array<uint64_t,2> voice, hand;
    Keys(Engine& a, Engine& b) : voice{a(),a()}, hand{b(),b()} {}
};
struct Episode {
    array<string,2> msg;
    array<Outcome,2> action;
    Vec<4> intention{}, received{};
    int end = 0;
    double aux = 0;
};

Episode play(Agent& a, Agent& b, int x, int g, int rounds, const Keys& keys,
             Trace& trace, bool train=false, bool association=false, int replace=-1, const string& alt="") {
    Voice::Run speaker(a.voice,train);
    Hand::Run actor(b.hand,train);
    Episode e;
    size_t first=0;
    int y=x;
    for (int t=0; t<rounds; ++t) {
        trace.turn=t;
        speaker.push(scene(y,g));
        if (!t) e.intention=speaker.h;
        e.msg[t]=speak(speaker,{keys.voice[t]});
        if (t==replace) e.msg[t]=alt; // sender remembers what it actually said
        listen(actor,y,e.msg[t]);
        if (!t) {
            e.received=actor.h;
            if (train) first=actor.tape.size()-1;
        }
        e.action[t]=act(actor,y,{keys.hand[t]},trace);
        y=e.action[t].x;
    }
    e.end=y;
    if (train) {
        if (association && y==g) e.aux=associate(b.voice,actor,first,x,y);
        double factor=(0.25-(y==g))/batch;
        speaker.backward(factor);
        actor.backward(factor);
    }
    return e;
}

Vec<4> posterior(Voice& voice, int x, const string& first) {
    Vec<4> p{};
    for (int u=0; u<4; ++u) {
        Voice::Run r(voice,false);
        r.push(scene(x,u));
        speak(r,{0},first);
        p[u]=exp(r.logp);
    }
    double sum=accumulate(p.begin(),p.end(),0.);
    for (auto& v:p) v/=sum;
    return p;
}

string substitute(Voice& voice, int x, const Episode& e, int t, Stream rng) {
    Vec<4> p = t ? posterior(voice,x,e.msg[0]) : Vec<4>{.25,.25,.25,.25};
    int goal=sample(p,rng);
    Voice::Run r(voice,false);
    r.push(scene(x,goal));
    if (t) {
        speak(r,{0},e.msg[0]);
        r.push(scene(e.action[0].x,goal));
    }
    return speak(r,rng);
}

ostream& operator<<(ostream& os, const Episode& e) {
    for (int i=0; i<2; ++i) os << ',' << e.msg[i] << ',' << e.action[i].ops;
    return os << ',' << e.end;
}

void evaluate(Pair& pair, int seed, int rounds, int phase, int repeats, ostream& out, Trace& trace) {
    Engine rng(1000ULL+seed+100*phase), swap_rng(2000ULL+seed+100*phase);
    Engine probe(3000ULL+seed+100*phase);
    trace.phase="eval"+to_string(phase);
    for (int i=0; i<batch*repeats; ++i) {
        trace.index=i;
        int role=i%2, x=(i/8)%4, g=(i/2)%4;
        auto& a=pair[role];
        auto& b=pair[1-role];
        Keys keys(rng,rng);
        Episode e=play(a,b,x,g,rounds,keys,trace);

        // Two zero-shot transfers. No hidden vector goes to another agent.
        Hand::Run direct(a.hand,false);
        direct.h=e.intention;
        trace.turn=2;
        Outcome self=act(direct,x,{probe()},trace);
        Voice::Run relay(b.voice,false);
        relay.h=e.received;
        string retold=speak(relay,{probe()});
        Hand::Run fresh(a.hand,false);
        listen(fresh,x,retold);
        trace.turn=3;
        Outcome back=act(fresh,x,{probe()},trace);
        out << phase << ',' << i << ',' << role << ',' << x << ',' << g << e
            << ',' << self.x << ',' << retold << ',' << back.x;
        for (int t=0; t<rounds; ++t) {
            auto alt=substitute(a.voice,x,e,t,{swap_rng()});
            auto cf=play(a,b,x,g,rounds,keys,trace,false,false,t,alt);
            double tv=0;
            for (int j=0; j<5; ++j)
                tv+=abs(e.action[t].first[j]-cf.action[t].first[j])/2;
            if (alt==e.msg[t])
                check(tv==0 && e.end==cf.end && e.action[t].ops==cf.action[t].ops,
                      "replay mismatch");
            out << cf << ',' << tv;
        }
        out << '\n';
    }
}

void learn(Pair& pair, int seed, int rounds, bool shared, bool association, double lr,
           int updates, ostream& out, Trace& trace) {
    Engine order(4000ULL+seed);
    Engine choice[2]={Engine(5000ULL+seed),Engine(6000ULL+seed)};
    trace.phase="train";
    for (int t=1; t<=updates; ++t) {
        int tasks[2][16];
        for (auto& row: tasks) {
            iota(begin(row),end(row),0);
            shuffle(begin(row),end(row),order);
        }
        for (int i=0; i<batch; ++i) {
            trace.index=(t-1)*batch+i;
            int role=i%2, task=tasks[role][i/2], x=task/4, g=task%4;
            Keys keys(choice[role],choice[1-role]);
            auto e=play(pair[role],pair[1-role],x,g,rounds,keys,trace,true,association);
            out << t << ',' << role << ',' << x << ',' << g << e << ',' << e.aux << '\n';
        }
        for (auto& a:pair) a.update(t,shared,lr);
    }
}

ofstream output(const string& file) {
    ofstream out;
    out.exceptions(ios::failbit|ios::badbit);
    out.open(file);
    out << setprecision(17);
    return out;
}

void run(const string& name, int seed, int rounds, bool shared, bool association, double lr,
         int passes, int repeats) {
    auto pair=initial(seed,shared);
    auto log=output("raw/"+name+".log");
    Trace trace{log,"start"};
    auto train=output("raw/"+name+"-train.csv");
    auto eval=output("raw/"+name+"-eval.csv");
    auto weights=output("checkpoints/"+name+".txt");
    train << "update,role,x,g,m1,a1,m2,a2,end,aux\n";
    eval << "phase,id,role,x,g,m1,a1,m2,a2,end,self,relay,back";
    for (int t=1; t<=rounds; ++t)
        for (auto col:{"m1","a1","m2","a2","end","tv"}) eval << ",cf" << t << col;
    eval << '\n';
    try {
        evaluate(pair,seed,rounds,0,repeats,eval,trace);
        learn(pair,seed,rounds,shared,association,lr,passes,train,trace);
        evaluate(pair,seed,rounds,1,repeats,eval,trace);
        for (auto& a:pair) {
            for (double v:a.voice.w) weights << v << ' ';
            for (double v:a.hand.w) weights << v << ' ';
            weights << '\n';
        }
        train.close();
        eval.close();
        weights.close();
        log << "complete\n";
        log.close();
    } catch (const exception& e) {
        trace.record(e.what());
        throw;
    }
}

// Post-hoc upper bound for an ideal listener given x and only the first
// message. This does not select or modify utterances in any trial.
double first_bound(Pair& pair) {
    double accuracy=0;
    for (auto& a:pair) for (int x=0; x<4; ++x) {
        for (const char* msg:{"a","b","aa","ab","ba","bb"}) {
            double best=0;
            for (int g=0; g<4; ++g) {
                Voice::Run s(a.voice,false);
                s.push(scene(x,g));
                speak(s,{0},msg);
                best=max(best,exp(s.logp));
            }
            accuracy+=best/batch;
        }
    }
    return accuracy;
}

void diagnose(const string& name, int seed, bool shared) {
    auto pair=initial(seed,shared);
    auto before=first_bound(pair);
    ifstream in("checkpoints/"+name+".txt");
    for (auto& a:pair) {
        for (double& v:a.voice.w) in >> v;
        for (double& v:a.hand.w) in >> v;
    }
    check(bool(in),"missing or incomplete weights");
    cout << setprecision(17) << before << ',' << first_bound(pair) << '\n';
}

#include "tests.hpp"
} // namespace transfer

void usage(ostream& out) {
    out << "One run: experiment --model direct --lr RATE [--gamma RATE] [--failure-reward VALUE] --seed N --passes N --repeats N\n"
        << "With --from-pass N, resume from N (0 starts fresh), evaluate and save at --passes.\n"
        << "With --self-dialogue, evaluate only, using the checkpoint at --passes.\n"
        << "Direct: one recurrent core per agent and separate speech/action outputs.\n"
        << "Success reward: gamma^(symbols + writes), 0 < gamma <= 1 (default 1).\n"
        << "Failure reward: fixed nonpositive value (default 0), independent of time.\n"
        << "Alternative: experiment --model grounded --seed N --passes N --repeats N\n"
        << "          --language-lr RATE --motor-lr RATE\n"
        << "          [--suppress-utterance] [--suppress-interpretation]\n"
        << "Each pass covers 16 tasks in both directions. Repeats are per task and direction.\n"
        << "Rates accept decimals and fractions. Suppression applies only after failure.\n"
        << "The RNN chooses when to end each utterance and the dialogue.\n"
        << "Archived fixed protocols require --legacy --output STEM. For the old transfer\n"
        << "models use --model independent|shared|associated --rounds 1|2 --lr RATE\n"
        << "in place of grounded and its learning options.\n"
        << "Other commands: --test, --help, --diagnose (one archived checkpoint).\n";
}

template<class T>
T number(const string& s) {
    T v{};
    auto parsed=from_chars(s.data(),s.data()+s.size(),v);
    if (parsed.ec!=errc{} || parsed.ptr!=s.data()+s.size() || !isfinite(v) || v<0)
        throw invalid_argument("expected nonnegative number: "+s);
    return v;
}

double rate(const string& s) {
    auto slash=s.find('/');
    double value=number<double>(s.substr(0,slash));
    if (slash!=string::npos) {
        double divisor=number<double>(s.substr(slash+1));
        if (divisor==0) throw invalid_argument("zero denominator: "+s);
        value/=divisor;
    }
    if (!isfinite(value) || value<0) throw invalid_argument("invalid learning rate: "+s);
    return value;
}

// Use round-trippable rates so different runs cannot share an output by rounding.
string decimal(double value) {
    char buf[64];
    auto result=to_chars(begin(buf),end(buf),value);
    if (result.ec!=errc{}) throw runtime_error("cannot format learning rate");
    return string(buf,result.ptr);
}

struct Arguments {
    map<string,string> options;
    Arguments(int argc, char** argv) {
        for (int i=1;i<argc;++i) {
            string key=argv[i], value;
            if (key!="--legacy" && key!="--diagnose" && key!="--self-dialogue" &&
                key!="--suppress-utterance" && key!="--suppress-interpretation") {
                if (++i==argc || string(argv[i]).rfind("--",0)==0)
                    throw invalid_argument("missing value for "+key);
                value=argv[i];
            }
            if (!options.emplace(key,value).second) throw invalid_argument("duplicate option: "+key);
        }
    }
    string take(const string& key) {
        auto item=options.extract(key);
        if (!item) throw invalid_argument("missing "+key+" (see --help)");
        return item.mapped();
    }
    int count(const string& key) {
        int n=number<int>(take(key));
        if (n==0 || n>numeric_limits<int>::max()/32)
            throw invalid_argument("invalid count for "+key);
        return n;
    }
    bool flag(const string& key) { return options.erase(key); }
    void done() const {
        if (!options.empty()) throw invalid_argument("unexpected option: "+options.begin()->first);
    }
};

int main(int argc, char** argv) try {
    if (argc==2 && string(argv[1])=="--test") {
        transfer::tests();
        return 0;
    }
    if (argc==2 && string(argv[1])=="--help") {
        usage(cout);
        return 0;
    }
    Arguments args(argc,argv);
    string model=args.take("--model");
    int seed=number<int>(args.take("--seed"));
    bool legacy=args.flag("--legacy");
    string name;
    if (legacy) {
        // The file stem preserves historical CSV names. It never selects a learning rule.
        name=args.take("--output");
        if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=string::npos)
            throw invalid_argument("invalid output stem");
    }
    if (model=="direct" && !legacy) {
        int passes=args.count("--passes"), repeats=args.count("--repeats");
        double lr=rate(args.take("--lr"));
        double gamma=args.options.count("--gamma") ? rate(args.take("--gamma")) : 1.0;
        if (!(gamma>0 && gamma<=1)) throw invalid_argument("expected 0 < gamma <= 1");
        double failure=0;
        if (args.options.count("--failure-reward")) {
            auto s=args.take("--failure-reward");
            failure=s.rfind("-",0)==0 ? -rate(s.substr(1)) : rate(s);
            if (failure>0) throw invalid_argument("expected --failure-reward <= 0");
        }
        int from=args.options.count("--from-pass") ? number<int>(args.take("--from-pass")) : -1;
        bool self=args.flag("--self-dialogue");
        if (self && from>=0) throw invalid_argument("cannot resume in evaluation mode");
        if (from>=passes) throw invalid_argument("--from-pass must precede --passes");
        args.done();
        // Keep the original filenames for the zero-reward control.
        name="direct_lr"+decimal(lr)+"_gamma"+decimal(gamma)
            +(failure==0 ? "" : "_failure"+decimal(failure));
        string config=name;
        name+=(from<0 ? "" : "_from"+to_string(from))
            +"_passes"+to_string(passes)+"_repeats"+to_string(repeats);
        filesystem::create_directories("raw");
        direct::run(name+"_seed"+to_string(seed),seed,passes,repeats,lr,{gamma,failure},config,from,self);
    } else if (model=="grounded") {
        int passes=args.count("--passes"), repeats=args.count("--repeats");
        grounded::Settings settings{rate(args.take("--language-lr")), rate(args.take("--motor-lr")),
                                    args.flag("--suppress-utterance"), args.flag("--suppress-interpretation")};
        args.done();
        if (!legacy) {
            name="grounded_language"+decimal(settings.language_lr)+"_motor"+decimal(settings.motor_lr)
                +"_utterance"+to_string(settings.suppress_utterance)
                +"_interpretation"+to_string(settings.suppress_interpretation)
                +"_passes"+to_string(passes)+"_repeats"+to_string(repeats)+"_seed"+to_string(seed);
        }
        filesystem::create_directories("raw");
        grounded::run(name,seed,passes,repeats,settings,legacy);
    } else {
        if (!legacy || (model!="independent" && model!="shared" && model!="associated"))
            throw invalid_argument("unknown or incompatible model: "+model);
        bool shared=model!="independent";
        if (args.flag("--diagnose")) {
            args.done();
            transfer::diagnose(name,seed,shared);
            return 0;
        }
        int passes=args.count("--passes"), repeats=args.count("--repeats");
        int rounds=number<int>(args.take("--rounds"));
        if (rounds!=1 && rounds!=2) throw invalid_argument("archived rounds must be 1 or 2");
        double lr=rate(args.take("--lr"));
        args.done();
        filesystem::create_directories("raw");
        filesystem::create_directories("checkpoints");
        transfer::run(name,seed,rounds,shared,model=="associated",lr,passes,repeats);
    }
} catch (const exception& e) {
    cerr << e.what() << endl;
    return 1;
}
