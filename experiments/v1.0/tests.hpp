// Finite differences for a fixed two-round trajectory. Check the joint
// derivative, including a first-round association and tied parameters.
double objective(Agent& a, bool grad) {
    Voice::Run s(a.voice,grad);
    Hand::Run h(a.hand,true);
    s.push(scene(0,3));
    speak(s,{0},"a");
    s.push(scene(2,3));
    speak(s,{0},"ba");
    listen(h,0,"bb");
    size_t first=h.tape.size()-1;
    h.choose(h.probabilities(),1);
    h.push(world(2));
    h.choose(h.probabilities(),4);
    listen(h,2,"a");
    h.choose(h.probabilities(),3);
    h.push(world(3));
    h.choose(h.probabilities(),4);
    double aux=associate(a.voice,h,first,0,3);
    if (grad) {
        s.backward(-.75/batch);
        h.backward(-.75/batch);
    }
    return (aux-.75*(s.logp+h.logp))/batch;
}

void tests() {
    int normal=0,control=0,ignore=0;
    const array<string,6> words={"a","b","aa","ab","ba","bb"};
    // A fixed dictionary and a listener that ignores all messages.
    for (int x=0; x<4; ++x) for (int g=0; g<4; ++g) {
        auto decode=[&](const string& m) {
            int u=find(words.begin(),words.end(),m)-words.begin();
            return write_bit(write_bit(x,u>>1),2+(u&1));
        };
        normal+=decode(words[g])==g;
        for (int u=0; u<4; ++u) {
            control+=decode(words[u])==g;
            ignore+=x==g;
        }
    }
    check(normal==16 && control==16 && ignore==16,"fixed policies");
    auto agents=initial(0,true);
    Agent a=agents[0];
    objective(a,true);
    a.tied([&](int i,int j){ a.voice.grad[i]+=a.hand.grad[j]; });
    auto verify=[&](auto member, int start) {
        auto& n=a.*member;
        for (size_t i=start; i<n.w.size(); ++i) {
            auto f=[&](double d) {
                Agent tmp=a;
                (tmp.*member).w[i]+=d;
                tmp.sync();
                return objective(tmp,false);
            };
            double approx=(f(1e-5)-f(-1e-5))/2e-5;
            check(abs(approx-n.grad[i])<1e-8,"gradient mismatch");
        }
    };
    verify(&Agent::voice,0);
    verify(&Agent::hand,Hand::V);
    for (int x=0; x<4; ++x) {
        Vec<4> sum{};
        for (auto& m:words) {
            auto post=posterior(a.voice,x,m);
            Vec<4> p{};
            for (int g=0; g<4; ++g) {
                Voice::Run s(a.voice,false);
                s.push(scene(x,g));
                speak(s,{0},m);
                sum[g]+=(p[g]=exp(s.logp));
            }
            for (int g=0; g<4; ++g)
                check(abs(post[g]*accumulate(p.begin(),p.end(),0.)-p[g])<1e-12,"posterior");
        }
        for (auto z:sum) check(abs(z-1)<1e-12,"message distribution");
    }
    // Force a long but finite constant-policy rollout, including rewrites.
    Hand fixed;
    fixed.w[Hand::C+4]=-5;
    Hand::Run actor(fixed,false);
    Trace trace{cerr,"test"};
    auto result=act(actor,0,{42},trace);
    check(result.ops.size()>72,"unexpected truncation");
    cout << "fixed policies, reachability, gradients, posterior and long rollout OK\n";
}
