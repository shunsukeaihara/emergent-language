#pragma once
#include "initiation.hpp"
#include <sstream>

void initiationTests() {
  Config c{"rnn","map","none",1,2,1,0,599,2,64,true,false,true,3000};
  Simulation s(c);
  auto &m = s.agents[0];
  m.weights.fill(0);
  for (bool required : {false,true}) {
    auto p = messageMass(m, 1, 3, required);
    check(abs(p.silent - (required ? 0 : 1./3)) < 1e-12);
    check(abs(p.complete() - (required ? 5./9 : 10./27)) < 1e-12);
    check(abs(p.unfinished - (required ? 4./9 : 8./27)) < 1e-12);
    int n = 27000, silent = 0, unfinished = 0, words[6]{}, first[3]{};
    Random r(599);
    for (int k = 0; k < n; ++k) {
      auto msg = s.speak(0, 1, 3, r, nullptr, nullptr, 0, required);
      first[msg.front()]++;
      if (msg.back() != 2) unfinished++;
      else if (msg.size() == 1) silent++;
      else words[wordIndex(msg)]++;
    }
    check(abs(double(silent)/n - p.silent) < .015 &&
          abs(double(unfinished)/n - p.unfinished) < .015);
    for (int a : {0,1})
      check(abs(double(first[a])/n - (required ? .5 : 1./3)) < .015);
    for (int k = 0; k < 6; ++k)
      check(abs(double(words[k])/n - p.words[k]) < .015);
  }

  // Isolate the first decision so later EOS gradients cannot mask an error.
  auto objective = [&](bool train, Params &grad) {
    m.start(train);
    V logp = logarithm(m.startProbabilities(m.env(0), m.intent(0, 2))[0]);
    m.backward(logp, grad);
    return logp.x;
  };
  Params grad{};
  objective(true, grad);
  for (int k = D+15; k <= D+17; ++k) {
    m.weights[k] = 1e-5;
    double plus = objective(false, grad);
    m.weights[k] = -1e-5;
    double minus = objective(false, grad);
    m.weights[k] = 0;
    check(abs(grad[k] - (plus-minus)/2e-5) < 1e-8);
  }
  check(grad[D+15] == .5 && grad[D+16] == -.5 && grad[D+17] == 0);

  for (auto &a : s.agents) {
    a.weights.fill(0);
    a.weights[D+17] = a.weights[W+24] = 100;
  }
  for (int round : {2999,3000}) {
    TaskCounts counts;
    s.train(round, &counts);
    for (auto &agent : counts.tasks)
      for (auto &state : agent)
        for (auto &v : state)
          check(v.silent == (round == 3000) && v.words[0]+v.words[1] == (round == 2999));
  }

  Simulation a(c), b(c);
  c.requireStartRounds = 0;
  Simulation baseline(c);
  for (int i : {0,1})
    check(a.agents[i].weights == baseline.agents[i].weights);
  for (int round : {0,2999,3000,9999}) {
    auto x = schedule(a.c, round), y = schedule(c, round);
    check(x.size() == y.size());
    for (size_t k = 0; k < x.size(); ++k)
      check(x[k].i == y[k].i && x[k].j == y[k].j &&
            x[k].x == y[k].x && x[k].g == y[k].g);
  }
  vector<FirstResponse> free, forced;
  stringstream ta, tb;
  a.evaluate(5,false,false,&ta,{},&free);
  b.evaluate(5,false,false,&tb,{},&forced,true);
  check(free.size() == 320 && free.size() == forced.size());
  for (size_t k = 0; k < free.size(); k += 2) {
    check(forced[k].msg.size() > 1 && forced[k].msg == forced[k+1].msg);
    for (int mode = 0; mode < 3; ++mode) {
      string x, y;
      check(bool(getline(ta,x)) && bool(getline(tb,y)));
      if (free[k].msg != Message{2})
        check(x == y);
    }
  }
  for (int own : {0,1})
    check(b.aggregate(own).first >= a.aggregate(own).first);
  ostringstream out;
  reportMass(b, out);
  probeAll(b, 4, out);
  TaskCounts counts;
  b.train(0, &counts);
  a.train(0);
  for (int i : {0,1})
    check(a.agents[i].weights == b.agents[i].weights);
  cout << "Start masking, gradients, interval boundary and paired traces OK\n";
}
