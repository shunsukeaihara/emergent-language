#pragma once
#include "rnn.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>

namespace grounded {
using namespace std;
using Language = Network<6,7>;
const bool trace_dialogue=std::getenv("DIALOGUE_TRACE")!=nullptr;
constexpr double rate=1.0/5;
constexpr int trials=32*3100;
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
            w[i][j]+=rate*((i==a)-p[i])*u[j];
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
    double step = rate;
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
void evaluate(Pair& agents,int seed,int phase,ostream& out) {
    Engine rng(1000+seed+phase*100);
    for (int i=0;i<32*(phase==2?1:160);++i) {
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

struct Condition {
    char id;
    bool negative;  // adjust interpretation after failure
    bool feedback;  // suppress failed utterance for the speaker
    int divisor;    // language learning rate relative to the motor rate
};

constexpr Condition conditions[] = {
    {'P', false, false, 1},
    {'N', true,  false, 1},
    {'F', false, true,  1},
    {'G', true,  true,  1},
    {'H', true,  true,  3},
    {'J', true,  true, 32},
};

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

Dialogue converse(Agent& speaker,Agent& listener,int x,int g,
                  Engine& voice,Engine& hand,const Condition& condition,bool train,
                  vector<ObservedTurn>* observed=nullptr) {
    Dialogue result{x,x};
    vector<Turn> history;
    for (;;) {
        auto msg=speaker.say(x,g,{voice()});
        if (train) history.push_back({x,msg});
        if (msg.empty()) break;
        Stream rng{hand()};
        int target=sample(listener.hear(x,msg),rng);
        int before=x;
        string writes;
        x=listener.motor.act(x,target,{hand()},train,false,observed ? &writes : nullptr);
        if (observed) observed->push_back({before,target,x,msg,std::move(writes)});
        if (!result.turns) result.first=x;
        ++result.turns;
        result.symbols+=msg.size();
        result.longest=max(result.longest,msg.size());
    }
    result.end=x;
    if (!train) return result;

    // Only the final state determines the shared reward. Before this point
    // neither agent receives a success signal, even if the goal was visited.
    bool success=x==g;
    if (success || condition.feedback) {
        for (const auto& t:history)
            speaker.say(t.state,g,{0},false,&t.message,!success,1.0/history.size());
    }
    if (result.turns && (success || condition.negative)) {
        const auto& last=history[result.turns-1];
        speaker.hear(last.state,last.message,x,success);
        listener.update(last.state,x,last.message,success,condition.negative,-1);
    }
    speaker.apply();
    return result;
}

void evaluate_dialogue(Pair& pair,int seed,int phase,Condition condition,ostream* out,ostream* log=nullptr) {
    Engine rng(1000+seed+phase*100);
    size_t successes=0, turns=0, symbols=0, longest=0, most=0, silent=0;
    for (int i=0;i<32*160;++i) {
        int x=i/8%4, g=i/2%4;
        Agent& a=pair[i%2];
        Language::Run r(a.net,false);
        a.start(r,x,g);
        double stop=r.probabilities(3)[2];
        vector<ObservedTurn> observed;
        auto d=converse(a,pair[1-i%2],x,g,rng,rng,condition,false,log ? &observed : nullptr);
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
    cout<<(out ? (phase ? "after" : "before") : "snapshot")<<" success="<<successes<<"/5120"
        <<" silent="<<silent<<" turns="<<turns<<" symbols="<<symbols
        <<" max_turns="<<most<<" max_length="<<longest<<endl;
}

void run(int seed, Condition condition, bool legacy) {
    auto [id, negative, feedback, divisor] = condition;
    string name=string(1,id)+to_string(seed);
    ofstream out;
    out.exceptions(ios::failbit|ios::badbit);
    const string path=(legacy ? "raw/" : "raw/dialogue-")+name+".csv";
    out.open(path+".partial");
    if (legacy) out<<"phase,role,x,g,msg,guess,end,self,echo,back\n";
    else out<<"phase,role,x,g,first,end,turns,symbols,longest,stop_probability\n";
    Engine init(seed),order(4000+seed), choices[2]={Engine(5000+seed),Engine(6000+seed)};
    Pair pair;
    for (auto& a:pair) { a.init(init); a.step=rate/divisor; a.legacy=legacy; }
    if (legacy) evaluate(pair,seed,0,out);
    else evaluate_dialogue(pair,seed,0,condition,&out);
    auto record=[&](const string& label,ostream* summary) {
        const string trace_path="raw/turns-"+label+".csv";
        ofstream log;
        log.exceptions(ios::failbit|ios::badbit);
        log.open(trace_path+".partial");
        log<<"trial,turn,role,initial,goal,before,message,guess,writes,after\n";
        evaluate_dialogue(pair,seed,1,condition,summary,&log);
        log.close();
        filesystem::rename(trace_path+".partial",trace_path);
    };
    int wins=0;
    constexpr int passes=trials/32;
    int next_probe=(passes+1)/2;
    for (int t=0;t<passes;++t) {
        int task[2][16];
        for (auto& row:task) {
            iota(begin(row),end(row),0);
            shuffle(begin(row),end(row),order);
        }
        for (int i=0;i<32;++i) {
            auto& a=pair[i%2];
            auto& b=pair[1-i%2];
            int j=task[i%2][i/2],x=j/4,g=j%4;
            if (!legacy) {
                if (trace_dialogue) clog<<"trial="<<32*t+i<<'\n';
                auto d=converse(a,b,x,g,choices[i%2],choices[1-i%2],condition,true);
                wins+=d.end==g;
                continue;
            }
            auto m=a.say(x,g,{choices[i%2]()});
            Stream listener{choices[1-i%2]()};
            int u=sample(b.hear(x,m),listener);
            int y=b.motor.act(x,u,{choices[1-i%2]()},true);
            wins+=y==g;
            a.update(x,y,m,y==g,negative,feedback && y!=g ? g : -1);
            b.update(x,y,m,y==g,negative,-1);
        }
        // Bisect the remaining training interval without touching its RNGs.
        if (!legacy && t+1==next_probe && next_probe<passes) {
            record(name+"-"+to_string(32*next_probe),nullptr);
            next_probe+=(passes-next_probe+1)/2;
        }
    }
    if (legacy) {
        evaluate(pair,seed,1,out);
        evaluate(pair,seed,2,out);
    } else {
        record(name,&out);
    }
    out.close();
    filesystem::rename(path+".partial",path);
    cout<<name<<" training "<<wins<<"/"<<trials<<endl;
}

} // namespace grounded
