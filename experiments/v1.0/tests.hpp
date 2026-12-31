void dialogue_tests() {
    // At zero logits every choice has probability 1/3, even the first STOP.
    grounded::Agent speaker, listener;
    const string silence, long_msg="abbaaba";
    auto stop=grounded::Language::C+2;
    speaker.say(0,0,{0},false,&silence);
    check(abs(speaker.net.grad[stop]+2./3)<1e-12,"silent success gradient");
    speaker.net.grad.fill(0);
    speaker.say(0,1,{0},false,&silence,true);
    check(abs(speaker.net.grad[stop]-1./3)<1e-12,"silent failure gradient");
    speaker.net.grad.fill(0);
    check(speaker.say(0,1,{0},false,&long_msg)==long_msg,"long replay truncated");
    check(abs(speaker.net.grad[stop]-(1./3-1./(long_msg.size()+1)))<1e-12,
          "missing final STOP or incorrect length normalization");

    speaker.net.grad.fill(0);
    Engine voice(0), hand(1);
    bool silent=false, repeated=false, long_seen=false;
    for (int i=0;i<32;++i) {
        auto before=hand;
        // Initial equality must not cause automatic termination.
        auto d=grounded::converse(speaker,listener,0,0,voice,hand,
                                  {0,0,false,false},false);
        if (!d.turns) {
            check(d.end==0 && !d.symbols && hand==before,"listener acted on silence");
            silent=true;
        }
        repeated |= d.turns>2;
        long_seen |= d.longest>2;
    }
    check(silent && repeated && long_seen,"missing variable dialogue behavior");
    // Zero and nonzero learning rates must act independently.
    speaker.net.grad.fill(1);
    speaker.motor.step=0.2;
    speaker.apply();
    speaker.motor.observe(0,2,1);
    check(speaker.net.w[0]==0 && speaker.motor.w[1][4]>0,"independent motor rate");
    auto previous=speaker.motor.w;
    speaker.motor.step=0;
    speaker.step=0.1;
    speaker.net.grad.fill(1);
    speaker.apply();
    speaker.motor.observe(0,2,1);
    check(speaker.net.w[0]==-0.1 && speaker.motor.w==previous,"independent language rate");

    grounded::Pair pair{speaker,listener};
    for (auto& agent:pair) {
        agent.init(voice);
        agent.step=agent.motor.step=0.1;
    }
    auto frozen=pair;
    ostringstream first, second;
    grounded::replay_boundaries(pair,0,3,first);
    grounded::replay_boundaries(pair,0,3,second);
    string records=first.str();
    check(records==second.str() && count(records.begin(),records.end(),'\n')==13,
          "incomplete or nondeterministic boundary replay");
    for (size_t i=0;i<pair.size();++i)
        check(pair[i].net.w==frozen[i].net.w && pair[i].motor.w==frozen[i].motor.w,
              "replay changed weights");
    cout<<"dialogue, STOP gradients, learning rates and frozen replay OK\n";
}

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
    dialogue_tests();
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
