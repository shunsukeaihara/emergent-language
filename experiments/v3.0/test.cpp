#include "frozen.hpp"

// Compare every emitted symbol and action under a null intervention.
void checkTrace(const string &file) {
  Frozen frozen(file);
  Simulation s(frozen.c);
  for (int i = 0; i < s.c.n; i++)
    s.agents[i].weights = frozen.weights[i];
  auto inspect = [&](int, Trial t, const Message &first) {
    for (int own : {0,1}) {
      Random a = own ? s.self : s.other, b = a;
      ostringstream original, replayed;
      Stats scratch;
      Simulation::Replay sham{scratch, [](int,Message &) {}};
      s.branch(t,own,first,{},false,&original,&a);
      s.branch(t,own,first,{},false,&replayed,&b,&sham);
      check(original.str() == replayed.str() &&
            a.symbols.state == b.symbols.state && a.actions.state == b.actions.state &&
            a.internal.state == b.internal.state && a.decision.state == b.decision.state);
    }
  };
  s.evaluate(160,false,false,nullptr,inspect);
}

int main(int argc, char **argv) {
  for (int i = 1; i < argc; i++)
    checkTrace(argv[i]);
  Engine rng(7);
  Pool pool;
  Changes e;
  Message silence{2}, excess{1,0}, a{0,2}, b{1,2}, ab{0,1,2};
  pool.draw(silence,false,rng,e);
  pool.draw(excess,false,rng,e);
  check(!e.eligible && silence == Message{2} && excess == Message({1,0}));
  pool.draw(a,false,rng,e);
  check(e.missing == 1 && !e.changed);
  pool.add(a);
  pool.add(a);
  pool.add(ab);
  pool.draw(a,true,rng,e);
  check(e.noAlternative == 1 && !e.changed && pool.words[1].size() == 2);
  pool.draw(b,true,rng,e);
  check(b == a && e.changed == 1);
  pool.add({1,2});
  int unchanged = 0;
  for (int k = 0; k < 1000; k++) {
    auto m = a;
    pool.draw(m,true,rng,e);
    check(m.size() == a.size());
    unchanged += m == a;
  }
  check(unchanged > 550 && unchanged < 780);

  Config c{"rnn","independent","none",1,2,1,0,7,16,2};
  Simulation s(c);
  for (auto &agent : s.agents) {
    agent.weights.fill(0);
    agent.weights[D+17] = agent.weights[W+24] = 100;
  }
  Stats v;
  Simulation::Replay replay{v, [](int,Message &) { check(false); }};
  Random copy = s.other;
  for (Message msg : {silence, ab, Message{0,1,0,2}, Message{0,1,0}})
    s.branch({0,1,0,0},0,msg,{},false,nullptr,&copy,&replay);
  check(v.n == 4 && v.silent == 1 && v.utterances == 1 && v.last == 2 &&
        v.first == 2 && v.time == 6 && v.cuts.dialogue == 2 && !v.recovered);
  check(!s.stats[1][0][0][1].n && s.other.actions.state != copy.actions.state);
  cout << "Pools, silence, replay isolation and time boundary OK\n";
}
