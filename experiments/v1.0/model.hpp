#pragma once
#include "rnn.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <string>

namespace grounded {
using namespace std;
using Language = Network<6,7>;
const bool trace_dialogue=std::getenv("DIALOGUE_TRACE")!=nullptr;
struct Settings {
    double language_lr, motor_lr;
    bool suppress_utterance, suppress_interpretation;
};
double bit(int x,int mask) { return (x&mask) ? 1 : -1; }
int change(int x,int a) {
    int mask = a<2 ? 2 : 1;
    return a&1 ? x|mask : x&~mask;
}

template<size_t N>
int draw(const array<double,N>& p, Stream& rng, bool greedy) {
    if (greedy) return max_element(p.begin(),p.end())-p.begin();
    return sample(p,rng);
}

struct Motor {
    double step{};
    array<Vec<5>,5> w{};
    Vec<5> input(int x,int target) const {
        return {bit(x,2), bit(x,1), bit(target,2), bit(target,1), 1};
    }
    Vec<5> probabilities(int x,int target) const {
        Vec<5> p;
        auto u=input(x,target);
        for (int i=0;i<5;++i) p[i]=inner_product(u.begin(),u.end(),w[i].begin(),0.);
        double top=*max_element(p.begin(),p.end()), total=0;
        for (double& v:p) total+=(v=exp(v-top));
        for (double& v:p) v/=total;
        return p;
    }
    void observe(int x,int y,int a) {
        if (x==y && a!=4) return;
        auto u=input(x,y), p=probabilities(x,y);
        for (int i=0;i<5;++i) for (int j=0;j<5;++j)
            w[i][j]+=step*((i==a)-p[i])*u[j];
    }
    int act(int x,int target,Stream rng,bool learn,bool greedy=false,string* writes=nullptr) {
        bool seen[4]={};
        while (true) {
            if (greedy && seen[x]) return -1;
            seen[x]=true;
            int a=draw(probabilities(x,target),rng,greedy);
            int y=a==4 ? x : change(x,a);
            if (learn) observe(x,y,a);
            if (a==4) return x;
            if (writes) *writes+=char('0'+a);
            x=y;
        }
    }
};

struct Agent {
    Language net;
    double step{};
    Motor motor;
    void init(Engine& rng) {
        net.init(rng);
        double limit=sqrt(6./9);
        uniform_real_distribution<double> dist(-limit,limit);
        for (auto& row:motor.w) for (int i=0;i<4;++i) row[i]=dist(rng);
    }
    static void symbol(Language::Run& r,char c) {
        r.push({0,0,0,0,double(c=='a'),double(c=='b')});
    }

    // The old two-symbol channel is used only for reproducing archived runs.
    bool legacy=false;

    void start(Language::Run& r,int x,int target) const {
        r.push({bit(x,2),bit(x,1),bit(target,2),bit(target,1),0,0});
    }

    string say(int x,int target,Stream rng,bool greedy=false,
               const string* replay=nullptr,bool suppress=false,double weight=1) {
        Language::Run r(net,replay!=nullptr);
        start(r,x,target);
        string m;
        while (!legacy || m.size()<2) {
            int choices=legacy && m.empty() ? 2 : 3;
            auto p=r.probabilities(choices);
            if (trace_dialogue && !replay && !legacy && (m.size() & (m.size()-1))==0)
                clog<<"state="<<x<<" goal="<<target<<" length="<<m.size()<<" stop="<<p[2]<<'\n';
            int a;
            if (replay) {
                a=m.size()==replay->size() ? 2 : (*replay)[m.size()]-'a';
            } else if (greedy) {
                a=int(max_element(p.begin(),p.begin()+choices)-p.begin());
            } else {
                a=sample(p,rng,choices);
            }
            r.choose(p,a);
            if (a==2) break;
            m+=char('a'+a);
            symbol(r,m.back());
        }
        if (replay) {
            // Include the final stop decision even for an empty utterance.
            if (suppress && r.logp>=0) throw runtime_error("saturated utterance");
            // Average per emitted choice, including STOP. A long utterance
            // should not implicitly multiply the language learning rate.
            if (!legacy) weight/=m.size()+1;
            r.backward(suppress ? weight/expm1(-r.logp) : -weight);
        }
        return m;
    }

    Vec<4> hear(int x,const string& m,int outcome=-1,bool success=false) {
        Language::Run r(net,outcome>=0);
        r.push({bit(x,2),bit(x,1),0,0,0,0});
        for (char c:m) symbol(r,c);
        // Only the four interpretation logits are active here.
        Vec<4> logits{};
        for (int i=0;i<4;++i) {
            int k=i+3;
            logits[i]=net.w[Language::C+k]+inner_product(
                r.h.begin(),r.h.end(),net.w.begin()+Language::V+4*k,0.);
        }
        auto softmax=[&](int omit) {
            Vec<4> p=logits;
            if (omit>=0) p[omit]=-INFINITY;
            double top=*max_element(p.begin(),p.end()), total=0;
            for (double& v:p) total+=(v=exp(v-top));
            for (double& v:p) v/=total;
            return p;
        };
        auto p=softmax(-1);
        if (r.training) {
            // -log(1-p[y]) = logsumexp(all) - logsumexp(all except y).
            Vec<4> label{};
            if (success) label[outcome]=1;
            else label=softmax(outcome);
            for (int i=0;i<4;++i) r.tape.back().score[i+3]=p[i]-label[i];
            r.backward(1);
        }
        return p;
    }

    int respond(int x,const string& msg,Engine& hand,bool train,int& target,string* writes=nullptr) {
        Stream rng{hand()};
        target=sample(hear(x,msg),rng);
        return motor.act(x,target,{hand()},train,false,writes);
    }

    void update(int x,int y,const string& msg,bool success,bool negative,int failed_goal) {
        if (!success && !negative && failed_goal<0) return;
        if (failed_goal>=0) say(x,failed_goal,{0},false,&msg,true);
        if (success) say(x,y,{0},false,&msg);
        if (success || negative) hear(x,msg,y,success);
        apply();
    }
    void apply() {
        for (size_t j=0;j<net.w.size();++j) {
            net.w[j]-=step*net.grad[j];
            net.grad[j]=0;
            if (!isfinite(net.w[j])) throw runtime_error("nonfinite weights");
        }
    }
};

using Pair=array<Agent,2>;
void evaluate(Pair& agents,int seed,int phase,int repeats,ostream& out) {
    Engine rng(1000ULL+seed+phase*100);
    for (int i=0;i<32*(phase==2?1:repeats);++i) {
        bool greedy=phase==2;
        int x=i/8%4, g=i/2%4;
        auto& a=agents[i%2];
        auto& b=agents[1-i%2];
        auto m=a.say(x,g,{rng()},greedy);
        Stream listener{rng()};
        int u=draw(b.hear(x,m),listener,greedy);
        int y=b.motor.act(x,u,{rng()},false,greedy);
        int self=a.motor.act(x,g,{rng()},false,greedy);
        auto echo=b.say(x,u,{rng()},greedy);
        int v=draw(a.hear(x,echo),listener,greedy);
        int back=a.motor.act(x,v,{rng()},false,greedy);
        out<<phase<<','<<i%2<<','<<x<<','<<g<<','<<m<<','<<u<<','<<y<<','
           <<self<<','<<echo<<','<<back<<'\n';
    }
}

struct Turn {
    int state;
    string message;
};

struct ObservedTurn {
    int before, guess, after;
    string message, writes;
};

struct Dialogue {
    int first, end;
    size_t turns=0, symbols=0, longest=0;
};

// Both models use the same protocol. Only the sender is given the goal.
template<class Speak, class Respond>
Dialogue exchange(int x, Speak speak, Respond respond) {
    Dialogue result{x,x};
    for (;;) {
        auto msg=speak(x);
        if (msg.empty()) break;
        x=respond(x,msg);
        if (!result.turns) result.first=x;
        ++result.turns;
        result.symbols+=msg.size();
        result.longest=max(result.longest,msg.size());
    }
    result.end=x;
    return result;
}

Dialogue converse(Agent& speaker,Agent& listener,int x,int g,
                  Engine& voice,Engine& hand,const Settings& settings,bool train,
                  vector<ObservedTurn>* observed=nullptr) {
    vector<Turn> history;
    auto result=grounded::exchange(x,[&](int state){
        auto msg=speaker.say(state,g,{voice()});
        if (train) history.push_back({state,msg});
        return msg;
    },[&](int state,const string& msg){
        int target;
        string writes;
        int after=listener.respond(state,msg,hand,train,target,observed ? &writes : nullptr);
        if (observed) observed->push_back({state,target,after,msg,std::move(writes)});
        return after;
    });
    x=result.end;
    if (!train) return result;

    // Only the final state determines the shared reward. Before this point
    // neither agent receives a success signal, even if the goal was visited.
    bool success=x==g;
    if (success || settings.suppress_utterance) {
        for (const auto& t:history)
            speaker.say(t.state,g,{0},false,&t.message,!success,1.0/history.size());
    }
    if (result.turns && (success || settings.suppress_interpretation)) {
        const auto& last=history[result.turns-1];
        speaker.hear(last.state,last.message,x,success);
        listener.update(last.state,x,last.message,success,settings.suppress_interpretation,-1);
    }
    speaker.apply();
    return result;
}

void evaluate_dialogue(Pair& pair,int seed,int phase,int repeats,const Settings& settings,
                       ostream* out,ostream* log=nullptr) {
    Engine rng(1000ULL+seed+phase*100);
    size_t successes=0, turns=0, symbols=0, longest=0, most=0, silent=0;
    for (int i=0;i<32*repeats;++i) {
        int x=i/8%4, g=i/2%4;
        Agent& a=pair[i%2];
        Language::Run r(a.net,false);
        a.start(r,x,g);
        double stop=r.probabilities(3)[2];
        vector<ObservedTurn> observed;
        auto d=converse(a,pair[1-i%2],x,g,rng,rng,settings,false,log ? &observed : nullptr);
        if (log) {
            size_t turn=0;
            for (const auto& t:observed) {
                *log<<i<<','<<++turn<<','<<i%2<<','<<x<<','<<g<<','<<t.before<<','
                    <<t.message<<','<<t.guess<<','<<t.writes<<','<<t.after<<'\n';
            }
            // Explicit final silence also covers trials with no operations.
            *log<<i<<','<<turn+1<<','<<i%2<<','<<x<<','<<g<<','<<d.end<<",EOS,,,"<<d.end<<'\n';
        }
        if (out) *out<<phase<<','<<i%2<<','<<x<<','<<g<<','<<d.first<<','<<d.end<<','
           <<d.turns<<','<<d.symbols<<','<<d.longest<<','<<stop<<'\n';
        successes+=d.end==g;
        turns+=d.turns;
        silent+=d.turns==0;
        symbols+=d.symbols;
        longest=max(longest,d.longest);
        most=max(most,d.turns);
    }
    cout<<(out ? (phase ? "after" : "before") : "snapshot")<<" success="<<successes<<"/"<<32*repeats
        <<" silent="<<silent<<" turns="<<turns<<" symbols="<<symbols
        <<" max_turns="<<most<<" max_length="<<longest<<endl;
}

// Replay after all ordinary evaluations. There is no speaker or goal in this probe.
void replay_boundaries(Pair& pair,int seed,int repeats,ostream& out) {
    Engine rng(2000ULL+seed);
    out<<"listener,symbol,repeat,joined,intermediate,split\n";
    for (int listener=0;listener<2;++listener) {
        auto& agent=pair[listener];
        for (char c : {'a','b'}) for (int i=0;i<repeats;++i) {
            Engine paired=rng;
            int target;
            int joined=agent.respond(3,string(2,c),paired,false,target);
            int mid=agent.respond(3,string(1,c),rng,false,target);
            int split=agent.respond(mid,string(1,c),rng,false,target);
            out<<listener<<','<<c<<','<<i<<','<<joined<<','<<mid<<','<<split<<'\n';
        }
    }
}

using Tasks = array<array<int,16>,2>;
Tasks shuffled_tasks(Engine& order) {
    Tasks task;
    for (auto& row:task) {
        iota(begin(row),end(row),0);
        shuffle(begin(row),end(row),order);
    }
    return task;
}

void run(const string& name, int seed, int passes, int repeats, const Settings& settings, bool legacy) {
    ofstream out;
    out.exceptions(ios::failbit|ios::badbit);
    const string path=(legacy ? "raw/" : "raw/dialogue-")+name+".csv";
    out.open(path+".partial");
    if (legacy) out<<"phase,role,x,g,msg,guess,end,self,echo,back\n";
    else out<<"phase,role,x,g,first,end,turns,symbols,longest,stop_probability\n";
    Engine init(seed),order(4000ULL+seed), choices[2]={Engine(5000ULL+seed),Engine(6000ULL+seed)};
    Pair pair;
    for (auto& a:pair) {
        a.init(init);
        a.step=settings.language_lr;
        a.motor.step=settings.motor_lr;
        a.legacy=legacy;
    }
    if (legacy) evaluate(pair,seed,0,repeats,out);
    else evaluate_dialogue(pair,seed,0,repeats,settings,&out);
    auto record=[&](const string& label,ostream* summary) {
        const string trace_path="raw/turns-"+label+".csv";
        ofstream log;
        log.exceptions(ios::failbit|ios::badbit);
        log.open(trace_path+".partial");
        log<<"trial,turn,role,initial,goal,before,message,guess,writes,after\n";
        evaluate_dialogue(pair,seed,1,repeats,settings,summary,&log);
        log.close();
        filesystem::rename(trace_path+".partial",trace_path);
    };
    int wins=0;
    int next_probe=(passes+1)/2;
    for (int t=0;t<passes;++t) {
        auto task=shuffled_tasks(order);
        for (int i=0;i<32;++i) {
            auto& a=pair[i%2];
            auto& b=pair[1-i%2];
            int j=task[i%2][i/2],x=j/4,g=j%4;
            if (!legacy) {
                if (trace_dialogue) clog<<"trial="<<32*t+i<<'\n';
                auto d=converse(a,b,x,g,choices[i%2],choices[1-i%2],settings,true);
                wins+=d.end==g;
                continue;
            }
            auto m=a.say(x,g,{choices[i%2]()});
            Stream listener{choices[1-i%2]()};
            int u=sample(b.hear(x,m),listener);
            int y=b.motor.act(x,u,{choices[1-i%2]()},true);
            wins+=y==g;
            a.update(x,y,m,y==g,settings.suppress_interpretation,settings.suppress_utterance && y!=g ? g : -1);
            b.update(x,y,m,y==g,settings.suppress_interpretation,-1);
        }
        // Bisect the remaining training interval without touching its RNGs.
        if (!legacy && t+1==next_probe && next_probe<passes) {
            record(name+"-"+to_string(32*next_probe),nullptr);
            next_probe+=(passes-next_probe+1)/2;
        }
    }
    if (legacy) {
        evaluate(pair,seed,1,repeats,out);
        evaluate(pair,seed,2,repeats,out);
    } else {
        record(name,&out);
        const string probe_path="raw/boundaries-"+name+".csv";
        ofstream probe;
        probe.exceptions(ios::failbit|ios::badbit);
        probe.open(probe_path+".partial");
        replay_boundaries(pair,seed,repeats,probe);
        probe.close();
        filesystem::rename(probe_path+".partial",probe_path);
    }
    out.close();
    filesystem::rename(path+".partial",path);
    cout<<name<<" training "<<wins<<"/"<<32*passes<<endl;
}

} // namespace grounded

namespace direct {
using namespace std;
using Net = Network<6,8>;
using grounded::bit;
using grounded::change;
constexpr int batch=32;

// Speech and listening happen together. Neither kind of STOP advances the clock.
struct Trial : grounded::Dialogue {
    size_t steps;
    double reward;
};

struct Reward {
    double gamma;
    double failure;
};

Trial outcome(const grounded::Dialogue& d,size_t writes,int goal,Reward reward) {
    size_t steps=d.symbols+writes;
    return {d,steps,d.end==goal ? pow(reward.gamma,steps) : reward.failure};
}

struct Response {
    int state;
    size_t writes;
};

struct Agent {
    Net net;
    // These are sums of policy scores within one balanced pass, not
    // learned parameters. They are discarded at every SGD update.
    Net::Params all{}, rewarded{};

    static Vec<6> environment(int x) {
        return {bit(x,2),bit(x,1),0,0,0,0};
    }
    static Vec<6> symbol(char c) {
        return {0,0,0,0,double(c=='a'),double(c=='b')};
    }
    static int draw(Net::Run& r, Stream& rng, int count, int offset) {
        auto p=r.probabilities(count,offset);
        return r.choose(p,sample(p,rng,count),offset);
    }

    string say(int x,int goal,Stream rng,bool train) {
        Net::Run r(net,train);
        r.push({bit(x,2),bit(x,1),bit(goal,2),bit(goal,1),0,0});
        string message;
        for (;;) {
            int a=draw(r,rng,3,0);
            if (a==2) break;
            message+=char('a'+a);
            r.push(symbol(message.back()));
        }
        if (train) r.backward(1);
        return message;
    }

    // Fresh recurrent state, same network, no goal or sender state.
    Response act(int x,const string& message,Stream rng,bool train,string* writes=nullptr) {
        size_t count=0;
        Net::Run r(net,train);
        r.push(environment(x));
        for (char c:message) r.push(symbol(c));
        for (;;) {
            int a=draw(r,rng,5,3);
            if (a==4) break;
            ++count;
            if (writes) *writes+=char('0'+a);
            x=change(x,a);
            r.push(environment(x));
        }
        if (train) r.backward(1);
        return {x,count};
    }

    void finish(double reward) {
        for (size_t j=0;j<all.size();++j) {
            all[j]+=net.grad[j];
            rewarded[j]+=reward*net.grad[j];
        }
        net.grad.fill(0);
    }

    void update(double reward_sum,double lr) {
        // Mean of (R_i - mean of the other 31 rewards) * grad log p_i.
        for (size_t j=0;j<all.size();++j) {
            double gradient=(rewarded[j]-reward_sum/batch*all[j])/(batch-1);
            net.w[j]+=lr*gradient;
            if (!isfinite(net.w[j])) throw runtime_error("nonfinite policy update");
        }
        all.fill(0);
        rewarded.fill(0);
    }
};
using Pair=array<Agent,2>;

struct Trace {
    ostream* out;
    Engine& self;
    int trial,initial,goal;
    size_t turn=0;
    Response first_self{};
    size_t first_symbols=0;

    void prefix(int x,const string& message) {
        *out<<trial<<','<<++turn<<','<<trial%2<<','<<initial<<','<<goal<<','<<x<<','<<message;
    }
};

Trial converse(Agent& speaker, Agent& actor, int x, int goal, Engine& voice, Engine& hand,
               bool train, Reward reward, Trace* trace=nullptr) {
    size_t write_count=0;
    auto result=grounded::exchange(x,[&](int state){
        return speaker.say(state,goal,{voice()},train);
    },[&](int state,const string& message){
        string writes;
        auto [after,count]=actor.act(state,message,{hand()},train,trace && trace->out ? &writes : nullptr);
        write_count+=count;
        if (trace) {
            // Probe only: neither this result nor its random draws affect the interaction.
            string own_writes;
            auto own=speaker.act(state,message,{trace->self()},false,trace->out ? &own_writes : nullptr);
            if (!trace->first_symbols) {
                trace->first_self=own;
                trace->first_symbols=message.size();
            }
            if (trace->out) {
                trace->prefix(state,message);
                *trace->out<<','<<writes<<','<<after<<','<<own_writes<<','<<own.state<<'\n';
            }
        }
        return after;
    });
    auto trial=outcome(result,write_count,goal,reward);
    if (train) {
        speaker.finish(trial.reward);
        actor.finish(trial.reward);
    }
    if (trace && trace->out) {
        trace->prefix(result.end,"EOS");
        *trace->out<<",,"<<result.end<<",,\n";
    }
    return trial;
}

void evaluate(Pair& pair,int seed,int repeats,int pass,Reward reward,ostream& progress,
              ostream* summary=nullptr,ostream* log=nullptr) {
    Engine voice(1000ULL+seed),hand(2000ULL+seed),self(3000ULL+seed);
    size_t success=0,first=0,turns=0,symbols=0,most=0,longest=0,silent=0,steps=0;
    for (int i=0;i<batch*repeats;++i) {
        int x=i/8%4,goal=i/2%4;
        Trace trace{log,self,i,x,goal};
        auto d=converse(pair[i%2],pair[1-i%2],x,goal,voice,hand,false,reward,log ? &trace : nullptr);
        if (summary) *summary<<i%2<<','<<x<<','<<goal<<','<<d.first<<','
                             <<d.end<<','<<d.turns<<','<<d.symbols<<','<<d.longest<<','<<d.steps<<','<<d.reward<<'\n';
        steps+=d.steps;
        success+=d.end==goal;
        first+=d.first==goal;
        turns+=d.turns;
        symbols+=d.symbols;
        most=max(most,d.turns);
        longest=max(longest,d.longest);
        silent+=!d.turns;
    }
    progress<<pass<<','<<batch*repeats<<','<<first<<','<<success<<','<<silent<<','
            <<turns<<','<<symbols<<','<<most<<','<<longest<<','<<steps<<endl;
}

// Reproduce the original paired first utterance and self response. Only the
// speaker's own resulting state is fed back into the rest of its dialogue.
void evaluate_self(Pair& pair,int seed,int repeats,Reward reward,ostream& out) {
    Engine voice(1000ULL+seed),hand(2000ULL+seed),self(3000ULL+seed);
    Engine next_voice(7000ULL+seed),next_hand(8000ULL+seed);
    out<<setprecision(17)<<"role,x,g,first,end,turns,steps,reward\n";
    for (int i=0;i<batch*repeats;++i) {
        int x=i/8%4,goal=i/2%4;
        auto& speaker=pair[i%2];
        Trace trace{nullptr,self,i,x,goal};
        converse(speaker,pair[1-i%2],x,goal,voice,hand,false,reward,&trace);
        int first=x,end=x;
        size_t turns=0,steps=0;
        if (trace.first_symbols) {
            first=trace.first_self.state;
            auto rest=converse(speaker,speaker,first,goal,next_voice,next_hand,false,reward);
            end=rest.end;
            turns=1+rest.turns;
            steps=trace.first_symbols+trace.first_self.writes+rest.steps;
        }
        out<<i%2<<','<<x<<','<<goal<<','<<first<<','<<end<<','<<turns<<','<<steps<<','
           <<(end==goal ? pow(reward.gamma,steps) : reward.failure)<<'\n';
    }
}

// Between balanced passes SGD has no pending gradients or optimizer state.
struct Training {
    Pair pair;
    Engine order;
    array<Engine,2> choices;
    int wins=0;

    explicit Training(int seed) : order(4000ULL+seed), choices{Engine(5000ULL+seed),Engine(6000ULL+seed)} {
        Engine init(seed);
        for (auto& a:pair) a.net.init(init);
    }

    void save(ostream& out,const string& id) const {
        out<<"direct-v1 "<<id<<' '<<wins<<'\n'<<setprecision(numeric_limits<double>::max_digits10);
        for (auto& a:pair) for (double w:a.net.w) out<<w<<'\n';
        out<<order<<'\n'<<choices[0]<<'\n'<<choices[1]<<'\n';
    }

    void restore(istream& in,const string& id,int pass) {
        string version,key;
        if (!(in>>version>>key>>wins) || version!="direct-v1" || key!=id || wins<0 || wins>batch*pass)
            throw runtime_error("missing or incompatible checkpoint: "+id);
        for (auto& a:pair) for (double& w:a.net.w)
            if (!(in>>w) || !isfinite(w)) throw runtime_error("invalid weights: "+id);
        if (!(in>>order>>choices[0]>>choices[1]) || !(in>>ws).eof())
            throw runtime_error("invalid RNG state: "+id);
    }
};

void run(const string& name,int seed,int passes,int repeats,double lr,Reward reward,
         const string& config,int from,bool self_dialogue) {
    Training training(seed);
    auto& [pair,order,choices,total]=training;
    auto key=[&](int t) { return config+"_seed"+to_string(seed)+"_at"+to_string(t); };
    int start=self_dialogue ? passes : from;
    if (start>0) {
        ifstream in("checkpoints/"+key(start)+".txt");
        training.restore(in,key(start),start);
    }
    if (self_dialogue) {
        string path="raw/self-"+name+".csv";
        ofstream out;
        out.exceptions(ios::failbit|ios::badbit);
        out.open(path+".partial");
        evaluate_self(pair,seed,repeats,reward,out);
        out.close();
        filesystem::rename(path+".partial",path);
        return;
    }
    const string curve="raw/progress-"+name+".csv";
    ofstream progress;
    progress.exceptions(ios::failbit|ios::badbit);
    progress.open(curve+".partial");
    progress<<"pass,trials,first,success,silent,turns,symbols,max_turns,max_length,steps\n";
    if (from<0) evaluate(pair,seed,repeats,0,reward,progress);
    auto snapshot=[&](int t) {
        string suffix=name+"_at"+to_string(t)+".csv";
        string summary="raw/dialogue-"+suffix,turns="raw/turns-"+suffix;
        ofstream out,log;
        for (auto* stream:{&out,&log}) stream->exceptions(ios::failbit|ios::badbit);
        out.open(summary+".partial");
        log.open(turns+".partial");
        out<<setprecision(17)<<"role,x,g,first,end,turns,symbols,longest,steps,reward\n";
        log<<"trial,turn,role,initial,goal,before,message,writes,after,self_writes,self_after\n";
        evaluate(pair,seed,repeats,t,reward,progress,&out,&log);
        log.close();
        out.close();
        for (auto& path:{turns,summary}) filesystem::rename(path+".partial",path);
    };
    int next_probe=(passes+1)/2;
    for (int t=max(0,from)+1;t<=passes;++t) {
        auto task=grounded::shuffled_tasks(order);
        int wins=0;
        double reward_sum=0;
        size_t turns=0,symbols=0,longest=0;
        for (int i=0;i<batch;++i) {
            int role=i%2,j=task[role][i/2];
            auto d=converse(pair[role],pair[1-role],j/4,j%4,choices[role],choices[1-role],true,reward);
            reward_sum+=d.reward;
            turns+=d.turns;
            symbols+=d.symbols;
            longest=max(longest,d.longest);
            wins+=d.end==j%4;
        }
        if (grounded::trace_dialogue)
            clog<<"seed="<<seed<<" pass="<<t<<" wins="<<wins<<" turns="<<turns
                <<" symbols="<<symbols<<" longest="<<longest<<" reward="<<reward_sum<<endl;
        total+=wins;
        for (auto& a:pair) a.update(reward_sum,lr);
        if (from>=0 && t!=passes) continue;
        if (t==passes || t==(passes+7)/8 || t==(passes+3)/4 || t==(passes+1)/2)
            snapshot(t);
        else if (t==next_probe) evaluate(pair,seed,repeats,t,reward,progress);
        if (t==next_probe) next_probe+=(passes-t+1)/2;
    }
    if (from>=0) {
        filesystem::create_directories("checkpoints");
        string path="checkpoints/"+key(passes)+".txt";
        ofstream out;
        out.exceptions(ios::failbit|ios::badbit);
        out.open(path+".partial");
        training.save(out,key(passes));
        out.close();
        filesystem::rename(path+".partial",path);
    }
    progress.close();
    filesystem::rename(curve+".partial",curve);
    cout<<name<<" training "<<total<<"/"<<batch*passes<<endl;
}
} // namespace direct
