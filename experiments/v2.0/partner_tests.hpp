#pragma once
#include "partners.hpp"

void partnerTests() {
  Config c{"rnn","independent","none",1,2,1,0,799,16,64,false,true,true};
  c.balancedPartners = true;
  Simulation base(c);
  for (int n : {2,3,5,9}) {
    c.n = n;
    c.validate();
    Simulation s(c);
    for (int i : {0,1})
      check(s.agents[i].weights == base.agents[i].weights);
    for (int start : {0,9992}) {
      int pairs[MaxAgents][MaxAgents][16]{};
      for (int t = start; t < start+8; ++t) {
        auto ref = schedule(base.c,t);
        int count[MaxAgents][MaxAgents]{}, heard[MaxAgents][16]{};
        auto trials = schedule(c,t);
        check(trials.size() == size_t(16*n));
        for (int k = 0; k < 16*n; ++k) {
          auto [i,j,x,g] = trials[k];
          check(i == k%n && i != j && j >= 0 && j < n);
          check(x == ref[k/n*2].x && g == ref[k/n*2].g);
          check(s.trialIndex(t,x,g,i,k) == base.trialIndex(t,x,g,i,0));
          ++heard[j][4*x+g];
          ++count[i][j];
          ++pairs[i][j][4*x+g];
        }
        for (int i = 0; i < n; ++i) {
          for (int v : heard[i]) check(v == 1);
          for (int j = 0; j < n; ++j) check(count[i][j] == (i==j ? 0 : 16/(n-1)));
        }
      }
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          for (int v : pairs[i][j]) check(v == (i==j ? 0 : 8/(n-1)));
    }
    Simulation control(c);
    vector<FirstResponse> rows;
    s.evaluate(8,false,false,nullptr,{},&rows);
    auto baseline = s.aggregate(0);
    auto sham = replayDialogue(s,rows,false,true).stats;
    check(baseline.n == 96*n && sham.n == baseline.n && sham.first == baseline.first &&
          sham.last == baseline.last && sham.fast == baseline.fast && sham.time == baseline.time);
    auto agreement = compareListeners(s,rows);
    check(agreement.n > 0 && agreement.n <= baseline.n);
    for (bool same : {false,true}) {
      auto probe = replayDialogue(s,rows,same);
      check(probe.stats.n == baseline.n && probe.changes.eligible >= agreement.n);
    }
    s.train(0);
    control.train(0);
    for (int i = 0; i < n; ++i)
      check(s.agents[i].weights == control.agents[i].weights);
  }
  cout << "Partner coverage, paired draws, replay and training isolation OK\n";
}
