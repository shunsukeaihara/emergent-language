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
  c.n = 3;
  Simulation small(c);
  for (int x = 0; x < 4; ++x)
    for (int a = 0; a < 4; ++a) {
      check(c.moveCell(x,a) == grounded::change(x,a));
      check(small.agents[0].bits(x)[a/2].x == grounded::bit(x,a<2 ? 2 : 1));
    }
  c.side = 4;
  Simulation wide(c), control(c);
  for (int x = 0; x < 16; ++x)
    for (int g = 0; g < 16; ++g) {
      int y = x, cost = 4; // Four binary symbols encode g.
      for (int stride : {4,1})
        while (y/stride%4 != g/stride%4) {
          y = c.moveCell(y, (stride==1 ? 2 : 0) + (y/stride%4 < g/stride%4));
          check(++cost <= 10);
        }
      check(y == g);
      for (int k = 0; k < 10; ++k)
        check(wide.evalIndex(k,x,g,0,0) ==
              small.evalIndex(k+10*(4*c.fine(x)+c.fine(g)),c.coarse(x),c.coarse(g),0,0));
    }
  int visits[3][3][256]{};
  for (int t = 0; t < 10000; ++t) {
    auto a = schedule(c,t), b = schedule(small.c,t);
    check(a.size()==48);
    for (int k = 0; k < 48; ++k) {
      auto [i,j,x,g] = a[k];
      check(i==b[k].i && j==b[k].j && c.coarse(x)==b[k].x && c.coarse(g)==b[k].g);
      check(wide.trialIndex(t,x,g,i,k)==small.trialIndex(t,b[k].x,b[k].g,i,k));
      ++visits[i][j][16*x+g];
    }
  }
  for (int i = 0; i < 3; ++i) {
    check(wide.agents[i].weights==small.agents[i].weights);
    for (int t = 0; t < 256; ++t) {
      int a = visits[i][(i+1)%3][t], b = visits[i][(i+2)%3][t];
      check(a+b==625 && abs(a-b)==1);
    }
  }
  vector<FirstResponse> rows;
  wide.evaluate(10,false,false,nullptr,{},&rows);
  check(wide.aggregate(0).n==7200 && rows.size()==15360);
  for (bool same : {false,true}) {
    check(replayDialogue(wide,rows,same,true).stats.last==wide.aggregate(0).last);
    check(replayDialogue(wide,rows,same).stats.n==7200);
  }
  wide.train(0);
  control.train(0);
  for (int i = 0; i < 3; ++i)
    check(wide.agents[i].weights==control.agents[i].weights);
  cout << "Partner coverage, paired draws, replay and training isolation OK\n";
}
