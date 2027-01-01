#pragma once
#include "frozen.hpp"

struct StopStats {
  long n = 0, first = 0, last = 0, fast = 0, time = 0, cut = 0;
  long silent = 0, turns = 0, recovered = 0, missed = 0;

  void finish(int t, bool success, bool initialSuccess, bool reached, bool limit) {
    n++;
    first += initialSuccess;
    last += success;
    fast += success && t <= 6;
    time += t;
    cut += limit;
    recovered += success && !initialSuccess;
    missed += reached && !success;
  }
};

// Only the binary decision crosses the boundary. Neither generation cost
// nor the number of generation draws changes the actor's budget or streams.
bool endNow(Simulation &s, int i, int x, int goal, Random &rng, bool oracle) {
  return oracle ? x == goal : s.speak(i,x,goal,rng,nullptr).front() == 2;
}

int actWithoutMessage(Model &actor, int x, const string &signal, Random &rng,
                      int &writes, int remaining, int fixed) {
  actor.start(false);
  V score;
  Z z{};
  if (signal != "neutral")
    z = actor.listen(fixed < 0 ? x : fixed, {int(signal == "b"),2}, rng, score);
  return actor.act(x,z,rng,score,writes,remaining,nullptr,fixed);
}

void stopTrial(Simulation &s, Trial trial, int target, bool end, bool oracle,
               const string &signal, int fixed, uint64_t key, StopStats &v) {
  auto [i,j,x,g] = trial;
  Random speaker(key), actor(key+4);
  int t = 0, turns = 0;
  bool first = end && x == g, reached = x == g;
  v.silent += end;
  while (!end) {
    if (t == s.c.maxTime)
      return v.finish(t,false,first,reached,true);
    ++t;
    int writes = 0;
    x = actWithoutMessage(s.agents[j],x,signal,actor,writes,s.c.maxTime-t,fixed);
    t += writes;
    if (x < 0)
      return v.finish(t,false,first,reached,true);
    v.turns++;
    if (++turns == 1)
      first = x == g;
    reached |= x == g;
    end = endNow(s,i,x,target,speaker,oracle);
  }
  v.finish(t,x == g,first,reached,false);
}

void stopping(const Frozen &f, int seed, string signal, string stop, string observe) {
  check((signal == "neutral" || signal == "a" || signal == "b") &&
        (stop == "learned" || stop == "blind" || stop == "oracle") &&
        (observe == "current" || observe == "initial"));
  Config c = f.c;
  c.seed = seed;
  Simulation s(c);
  for (int i = 0; i < c.n; i++)
    s.agents[i].weights = f.weights[i];

  StopStats stats[2][2]{};
  for (int k = 0; k < 160; k++)
    for (int x = 0; x < 4; x++)
      for (int i = 0; i < c.n; i++) {
        int j = (i+1+k%(c.n-1))%c.n;
        // Couple all goals for one initial state. Under blind stopping even
        // the full trajectories coincide, so at most one of three can win.
        uint64_t key = s.key(12) + 32*((k*4+x)*c.n+i);
        Stream draw{key};
        int dummy = (x+1+int(3*draw.uniform()))%4;
        for (int g = 0; g < 4; g++) {
          int target = stop == "blind" ? dummy : g;
          Random common(key+4);
          bool end = endNow(s,i,x,target,common,stop=="oracle");
          for (int own : {0,1})
            stopTrial(s,{i,own ? i : j,x,g},target,end,stop=="oracle",signal,
                      observe=="initial" ? x : -1,key+8+8*own,stats[x==g][own]);
        }
      }
  for (int i = 0; i < c.n; i++)
    check(s.agents[i].weights == f.weights[i]);
  for (int a : {0,1})
    for (int own : {0,1}) {
      const auto &v = stats[a][own];
      if (!a && stop=="blind")
        check(3*v.last <= v.n);
      cout << "stop " << a << " " << own << " " << v.n << " " << v.first
           << " " << v.last << " " << v.fast << " " << v.time << " " << v.cut
           << " " << v.silent << " " << v.turns << " " << v.recovered
           << " " << v.missed << '\n';
    }
  cout << "complete " << cpu() << endl;
}
