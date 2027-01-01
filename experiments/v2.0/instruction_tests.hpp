#pragma once
#include "responses.hpp"

// Force a known pair of writes then STOP through the real action sampler.
// The listener's logits are uniform. Its scripted choices depend only on x
// and the delivered message, never on the goal.
Random scriptedWrites(int left, int right) {
  for (int seed = 0; seed < 10000; ++seed) {
    Random r(seed);
    Stream a = r.actions;
    if (int(a.uniform()*5) == left && int(a.uniform()*5) == 2+right &&
        int(a.uniform()*5) == 4)
      return r;
  }
  throw runtime_error("scripted action stream");
}

void knownPolicies() {
  Config c{"rnn", "independent", "none", 1, 2, 1, 0, 399, 2, 64};
  c.reinstruct = false;
  Simulation s(c);
  s.agents[1].weights.fill(0);
  for (int policy : {1, 2, 3}) {
    Stats v;
    Simulation::Replay replay{v, {}};
    for (int x = 0; x < 4; ++x)
      for (int g = 0; g < 4; ++g) {
        if (x == g)
          continue;
        Message msg = policy == 3 ? Message{g / 2, g % 2, 2}
                      : policy == 2 && g == (x+2)%4 ? Message{0, 0, 2}
                                                    : Message{0, 2};
        int target = policy == 3 ? 2*msg[0] + msg[1] : (x+int(msg.size())-1)%4;
        Random r = scriptedWrites(target/2, target%2);
        int y = s.branch({0,1,x,g}, 0, msg, {}, false, nullptr, &r, &replay);
        check(y == target);
      }
    check(v.n == 12 && v.first == 4*policy && v.last == v.first &&
          v.fast == v.last && v.writes == 24 && v.turns == 12);
    cout << "Policy " << policy << ": " << v.last << "/12 OK\n";
  }

  // 00 -> 10 -> 11. Reaching 10 midway earns nothing.
  s.other = scriptedWrites(1,1);
  check(s.branch({0,1,0,2}, 0, {0,2}, {}, false) == 3);
  auto &v = s.stats[0][0][0][1];
  check(!v.first && !v.last && v.time == 3);
  s.branch({0,1,0,2}, 0, {2}, {}, false);
  s.branch({0,1,0,0}, 0, {2}, {}, false);
  s.branch({0,1,0,2}, 0, {0,1,0}, {}, false);
  check(v.n == 3 && v.silent == 1 && v.cuts.message == 1 && v.time == 5 &&
        !v.first && !v.last && v.writes == 2 && s.stats[1][0][0][1].last == 1);
  for (int limit : {2, 3}) {
    s.c.maxTime = limit;
    s.other = scriptedWrites(1,1);
    int y = s.branch({0,1,0,3}, 0, {0,2}, {}, false);
    check(y == (limit == 3 ? 3 : -1));
  }
  check(v.cuts.dialogue == 1 && v.first == 1 && v.last == 1 && v.time == 10);
}

void instructionTests() {
  knownPolicies();
  for (int limit : {2, 16}) {
    Config c{"rnn", "map", "none", 1, 2, 1, 0, 399, limit, 64, true, true, true};
    Simulation repeat(c);
    c.reinstruct = false;
    Simulation once(c), control(c);
    vector<FirstResponse> a, b;
    repeat.evaluate(5, false, false, nullptr, {}, &a);
    once.evaluate(5, false, false, nullptr, {}, &b);
    check(a.size() == 320 && a.size() == b.size());
    for (size_t t = 0; t < a.size(); ++t) {
      check(a[t].msg == b[t].msg && a[t].state == b[t].state &&
            a[t].before.actions.state == b[t].before.actions.state);
      if (t % 2)
        check(b[t-1].msg == b[t].msg &&
              b[t-1].before.actions.state != b[t].before.actions.state);
    }
    for (int own : {0,1}) {
      auto v = once.aggregate(own);
      check(v.n == 120 && v.first == v.last && v.last == repeat.aggregate(own).first);
    }
    auto all = swapFirst(once, b, false), same = swapFirst(once, b, true);
    for (int own : {0,1}) {
      check(same[own].n == 120 && same[own].edits.changed > 0 &&
            same[own].edits.eligible == all[own].edits.eligible &&
            same[own].edits.changed == same[0].edits.changed);
    }
    // Re-evaluate the training schedule before the gradient update.
    for (auto *s : {&once, &repeat}) {
      Stats v;
      Simulation::Replay replay{v, [](int, Message &) {}};
      double sum = 0;
      for (auto t : schedule(s->c, 0)) {
        Random r = s->fresh(20, v.n);
        Message m = s->speak(t.i, t.x, t.g, r, nullptr);
        long start = v.time, wins = v.last;
        s->branch(t, 0, m, {}, false, nullptr, &r, &replay);
        sum += v.last > wins ? pow(.99, v.time - start) : -1;
      }
      s->train(0);
      check(v.n == 32 && v.time == s->total && v.last == s->wins &&
            v.writes == s->action.units && v.cuts.message == s->cuts.message &&
            v.cuts.dialogue == s->cuts.dialogue && sum == s->returns);
    }
    control.train(0);
    for (int i : {0,1})
      check(control.agents[i].weights == once.agents[i].weights);
  }
  cout << "First responses, stopping, paired probes and evaluation isolation OK\n";
}
