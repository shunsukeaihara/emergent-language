void direct_tests() {
    using Net=direct::Net;
    direct::Pair pair;
    Engine init(0);
    for (auto& a:pair) a.net.init(init);
    auto& a=pair[0];
    // Check both actual policy gradients against fixed-trajectory likelihoods.
    string message,writes;
    for (uint64_t key=0;message.empty();++key) {
        a.net.grad.fill(0);
        message=a.say(3,1,{key},true);
    }
    for (int i=3;i<8;++i) check(a.net.grad[Net::C+i]==0,"action score during speech");
    const auto speech=a.net.grad;
    for (uint64_t key=0;writes.empty();++key) {
        a.net.grad.fill(0);
        a.act(3,message,{key},true,&writes);
    }
    for (int i=0;i<3;++i) check(a.net.grad[Net::C+i]==0,"speech score during action");
    for (int i=0;i<Net::H;++i) for (int j:{2,3})
        check(a.net.grad[Net::U+6*i+j]==0,"goal leaked into action");
    auto likelihood=[&](){
        Net::Run voice(a.net,false),hand(a.net,false);
        voice.push({1,1,-1,1,0,0});
        hand.push({1,1,0,0,0,0});
        for (char c:message) {
            voice.choose(voice.probabilities(3),c-'a');
            voice.push(direct::Agent::symbol(c));
            hand.push(direct::Agent::symbol(c));
        }
        voice.choose(voice.probabilities(3),2);
        int x=3;
        for (char c:writes) {
            hand.choose(hand.probabilities(5,3),c-'0',3);
            x=direct::change(x,c-'0');
            hand.push(direct::Agent::environment(x));
        }
        hand.choose(hand.probabilities(5,3),4,3);
        return voice.logp+hand.logp;
    };
    for (size_t i=0;i<speech.size();++i) {
        double& w=a.net.w[i], saved=w;
        w=saved+1e-5;
        double hi=likelihood();
        w=saved-1e-5;
        double lo=likelihood();
        w=saved;
        check(abs((hi-lo)/2e-5-speech[i]-a.net.grad[i])<1e-8,"direct gradient mismatch");
    }
    a.net.grad.fill(0);
    // One "bb" or two "b" messages and two writes cost four steps either way.
    const direct::Reward penalty{0.5,-1}, control_reward{0.5,0};
    auto joined=direct::outcome({0,0,1,2,2},2,0,penalty);
    auto split=direct::outcome({1,0,2,2,1},2,0,penalty);
    auto silent=direct::outcome({0,0},0,0,penalty);
    check(joined.steps==4 && joined.reward==0.0625 && split.reward==joined.reward &&
          silent.steps==0 && silent.reward==1 && direct::outcome(joined,2,1,control_reward).reward==0,
          "dialogue clock or success discount");
    check(direct::outcome(silent,0,1,penalty).reward==-1 &&
          direct::outcome(joined,100,1,penalty).reward==-1 &&
          direct::outcome(joined,2,0,control_reward).reward==joined.reward,
          "failure must not depend on silence or duration");
    direct::Agent z;
    z.net.grad[0]=1;
    z.finish(0.5);
    z.net.grad[1]=1;
    z.finish(0);
    z.update(0.5,1);
    check(z.net.w[0]==0.5/32 && z.net.w[1]==-0.5/(32*31) &&
          z.all==Net::Params{} && z.rewarded==Net::Params{},"terminal reward or reset");
    Engine voice(10),hand(11);
    bool success=false,failed_silent=false,failed_spoken=false;
    for (int i=0;i<64;++i) {
        auto trial_pair=pair;
        auto d=direct::converse(trial_pair[0],trial_pair[1],0,1,voice,hand,true,penalty);
        success |= d.end==1;
        failed_silent |= d.end!=1 && !d.turns;
        failed_spoken |= d.end!=1 && d.turns;
        check(d.end==1 ? (d.reward>0 && d.reward<1) : d.reward==-1,"wrong terminal reward");
        for (int role:{0,1}) {
            const auto& agent=trial_pair[role];
            check((agent.all!=Net::Params{})==(role==0 || d.turns>0),"missing policy score");
            for (size_t j=0;j<agent.all.size();++j)
                check(agent.rewarded[j]==agent.all[j]*d.reward,"unequal terminal feedback");
        }
    }
    check(success && failed_silent && failed_spoken,"missing outcome in policy tests");
    auto original=pair;
    ostringstream curve,control,with_self,without_self,trace;
    direct::evaluate(pair,0,1,1,penalty,curve,&with_self,&trace);
    direct::evaluate(pair,0,1,1,penalty,control,&without_self);
    check(!trace.str().empty() && with_self.str()==without_self.str() &&
          curve.str()==control.str(),"self replay changed dialogue");
    ostringstream solo;
    direct::evaluate_self(pair,0,1,penalty,solo);
    auto rows=solo.str();
    check(count(rows.begin(),rows.end(),'\n')==33,"missing self dialogue");
    direct::Training first(13),restored(5);
    first.wins=10;
    first.order();
    first.choices[0]();
    first.choices[1]();
    stringstream checkpoint;
    first.save(checkpoint,"test");
    restored.restore(checkpoint,"test",1);
    check(first.order==restored.order && first.choices==restored.choices &&
          first.wins==restored.wins,"training RNG or score lost");
    for (int i:{0,1})
        check(first.pair[i].net.w==restored.pair[i].net.w,"checkpoint lost precision");
    for (int i:{0,1})
        check(pair[i].net.w==original[i].net.w && pair[i].net.grad==Net::Params{} &&
              pair[i].all==Net::Params{} && pair[i].rewarded==Net::Params{},"evaluation trained");
    cout<<"shared RNN, both outputs, signed rewards and isolated self replay OK\n";
}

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
    direct_tests();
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
