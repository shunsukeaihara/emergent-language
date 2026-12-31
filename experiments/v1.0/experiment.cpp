#include "model.hpp"
#include <charconv>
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
constexpr int batch = 32, updates = 3100, repeats = 160;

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
    void update(int t, bool shared) {
        if (shared) tied([&](int i, int j){
            voice.grad[i]+=hand.grad[j];
            hand.grad[j]=0;
        });
        voice.update(t);
        hand.update(t);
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
             Trace& trace, char train=0, int replace=-1, const string& alt="") {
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
        if (train=='C' && y==g) e.aux=associate(b.voice,actor,first,x,y);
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

void evaluate(Pair& pair, int seed, int rounds, int phase, ostream& out, Trace& trace) {
    Engine rng(1000+seed+100*phase), swap_rng(2000+seed+100*phase);
    Engine probe(3000+seed+100*phase);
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
            auto cf=play(a,b,x,g,rounds,keys,trace,0,t,alt);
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

void learn(Pair& pair, int seed, int rounds, char model, ostream& out, Trace& trace) {
    Engine order(4000+seed);
    Engine choice[2]={Engine(5000+seed),Engine(6000+seed)};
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
            auto e=play(pair[role],pair[1-role],x,g,rounds,keys,trace,model);
            out << t << ',' << role << ',' << x << ',' << g << e << ',' << e.aux << '\n';
        }
        for (auto& a:pair) a.update(t,model!='D');
    }
}

ofstream output(const string& file) {
    ofstream out;
    out.exceptions(ios::failbit|ios::badbit);
    out.open(file);
    out << setprecision(17);
    return out;
}

void run(int seed, int rounds, char model) {
    string name=string(1,model)+to_string(rounds)+"-"+to_string(seed);
    auto pair=initial(seed,model!='D');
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
        evaluate(pair,seed,rounds,0,eval,trace);
        learn(pair,seed,rounds,model,train,trace);
        evaluate(pair,seed,rounds,1,eval,trace);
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

void diagnose() {
    cout << setprecision(17) << "condition,seed,pre_bound,bound\n";
    for (char model:string("DSC")) for (int t:{1,2}) for (int seed=0; seed<30; ++seed) {
        auto pair=initial(seed,model!='D');
        auto before=first_bound(pair);
        auto name=string(1,model)+to_string(t);
        ifstream in("checkpoints/"+name+"-"+to_string(seed)+".txt");
        for (auto& a:pair) {
            for (double& v:a.voice.w) in >> v;
            for (double& v:a.hand.w) in >> v;
        }
        check(bool(in),"missing or incomplete weights");
        cout << name << ',' << seed << ',' << before << ',' << first_bound(pair) << '\n';
    }
}

#include "tests.hpp"
} // namespace transfer

void usage(ostream& out) {
    out << "Usage: experiment [--legacy] CONDITION SEED | --test | --diagnose | --help\n"
        << "Default: RNN chooses message length and when to finish dialogue.\n"
        << "--legacy reproduces the previous fixed protocol, including D/S/C.\n"
        << "D1 D2  independent RNNs, one or two utterances\n"
        << "S1 S2  shared RNN, one or two utterances\n"
        << "C1 C2  shared RNN with association, one or two utterances\n"
        << "P N F G  failure feedback: none, interpretation, speaker, both\n"
        << "H J    both, with language learning rate divided by 3 or 32\n"
        << "Seeds: 0-29 for all conditions, 30-59 for G/H/J confirmation.\n";
}

int main(int argc, char** argv) try {
    if (argc==2 && string(argv[1])=="--test") {
        transfer::tests();
        return 0;
    }
    if (argc==2 && string(argv[1])=="--diagnose") {
        transfer::diagnose();
        return 0;
    }
    if (argc==2 && string(argv[1])=="--help") {
        usage(cout);
        return 0;
    }
    bool legacy=argc>1 && string(argv[1])=="--legacy";
    if (legacy) { ++argv; --argc; }
    if (argc!=3) {
        usage(cerr);
        return 1;
    }
    string name=argv[1], arg=argv[2];
    int seed=0;
    auto parsed=from_chars(arg.data(),arg.data()+arg.size(),seed);
    bool confirm=name=="G" || name=="H" || name=="J";
    if (parsed.ec!=errc{} || parsed.ptr!=arg.data()+arg.size() ||
        seed<0 || seed>=(confirm ? 60 : 30))
        throw invalid_argument("invalid seed for "+name+": "+arg);
    if (legacy && name.size()==2 && string("DSC").find(name[0])!=string::npos &&
        (name[1]=='1' || name[1]=='2')) {
        filesystem::create_directories("raw");
        filesystem::create_directories("checkpoints");
        transfer::run(seed,name[1]-'0',name[0]);
        return 0;
    }
    for (auto condition:grounded::conditions) {
        if (name==string(1,condition.id)) {
            filesystem::create_directories("raw");
            grounded::run(seed,condition,legacy);
            return 0;
        }
    }
    throw invalid_argument("unknown condition: "+name+" (see --help)");
} catch (const exception& e) {
    cerr << e.what() << endl;
    return 1;
}
