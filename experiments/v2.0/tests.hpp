#pragma once
#include "simulation.hpp"
void closeTo(double x, double y, double eps = 1e-8) {
  if (!(abs(x - y) < eps)) {
    cerr << x << " vs " << y << endl;
    throw runtime_error("tolerance");
  }
}
void gradients(Model &m) {
  auto objective = [&](bool train, Params &g) {
    Random r(911);
    m.start(train);
    V score;
    auto z = m.intent(1, 3);
    m.say(1, z, r, score);
    auto h = m.listen(2, {0, 1, 2}, r, score);
    int w = 0;
    m.act(2, h, r, score, w);
    score = score + dot(h, Z{.2, .3, -.5, .1});
    m.backward(score, g);
    return score.x;
  };
  Params g{};
  objective(true, g);
  for (int i = 0; i < Size; i++) {
    double &v = m.weights[i], old = v;
    v = old + 1e-5;
    double a = objective(false, g);
    v = old - 1e-5;
    double b = objective(false, g);
    v = old;
    closeTo((a - b) / 2e-5, g[i], 2e-5);
  }
}
void distribution(Model &m) {
  Random r(54);
  m.start(false);
  Z h = m.env(1), z = m.intent(1, 2);
  if (m.cfg.gen == "energy") {
    // All prefixes have the same EOS probability here; EOS resets h, so
    // acceptance is constant.
    for (int i = D; i < WH; i++)
      m.w[i] = 0;
    for (int i = R; i < R + 16; i++)
      m.w[i] = 0;
    Z y = m.step(h, 2), d = z - y;
    int empty = 0;
    for (int i = 0; i < 10000; i++) {
      V score;
      empty += m.say(1, z, r, score).size() == 1;
    }
    closeTo(empty / 10000., 1. / 3, .02);
    closeTo(10000. / m.cost.candidates, exp(-.5 * dot(d, d).x), .02);
  } else if (m.cfg.gen == "flow") {
    Z sum{}, sq{};
    int n = 0;
    for (int i = 0; i < 30000; i++) {
      Z x = noise(r.internal);
      Model::Flow f(m, h, h, x);
      V score;
      int c = choose(f.p, r.symbols, score);
      Z y = f.apply(x, c, false), back = f.apply(y, c, true);
      for (int k = 0; k < 4; k++)
        closeTo(x[k].x, back[k].x);
      if (c == 0) {
        n++;
        sum = sum + y;
        for (int k = 0; k < 4; k++)
          sq[k] = sq[k] + y[k] * y[k];
      }
    }
    for (int k = 0; k < 4; k++) {
      closeTo(sum[k].x / n, 0, .07);
      closeTo(sq[k].x / n, 1, .09);
    }
    M a = rotation(m.matrix(O));
    Z back = mv(transpose(a), mv(a, z));
    closeTo(dot(back - z, back - z).x, 0);
  } else {
    // Independent importance sampling reference for the posterior mean.
    Z sum{}, ref{};
    double mass = 0;
    for (int i = 0; i < 16000; i++) {
      V score;
      sum = sum + m.listen(1, {0, 2}, r, score);
      Z x = noise(r.actions);
      double p =
          (probs(m.logits(h, x))[0] * probs(m.logits(m.step(h, 0), x))[2]).x;
      ref = ref + p * x;
      mass += p;
    }
    for (int k = 0; k < 4; k++)
      closeTo(sum[k].x / 16000, ref[k].x / mass, .06);
  }
}
void tests() {
  Model::Likelihood extreme;
  extreme.terms.push_back({{-400, -386, 560}, {}, 1});
  closeTo(extreme.eval({}).x, -946);
  closeTo(reward(1, 1, 2), .9801);
  closeTo(reward(2, 1, 0), -1);
  Z a{1, 2, 3, 4}, b{};
  Distances d;
  d.add({{a, a, {0}}, {b, b, {1}}});
  check(d.n == 2 && d.sum == 0);
  closeTo(d.baseline, 7.5);
  d.add({{a, b, {0}}, {b, a, {1}}});
  closeTo(d.sum, d.baseline);
  d.add({{a, b, {0}}, {a, a, {1}}});
  check(d.n == 4);
  for (int n : {2, 3})
    for (int dialogs : {1, 2})
      for (int solo = 0; solo <= 2 - dialogs; solo++) {
        Config c{"rnn", "map", "none", 1, n, dialogs, solo, 7};
        c.validate();
        int pairs[3][3][16]{};
        for (int round : {0, 1}) {
          int counts[3][16][3]{};
          for (auto [i, j, x, g] : schedule(c, round)) {
            int t = x * 4 + g;
            counts[i][t][i == j ? 2 : 0]++;
            if (i != j)
              counts[j][t][1]++;
            pairs[i][j][t]++;
          }
          for (int i = 0; i < n; i++)
            for (auto &v : counts[i])
              check(v[0] == dialogs && v[1] == dialogs && v[2] == solo);
        }
        for (int i = 0; i < n; i++)
          for (int j = 0; j < n; j++)
            if (i != j)
              for (auto v : pairs[i][j])
                check(v == 2 * dialogs / (n - 1));
      }
  for (string gen : {"rnn", "energy", "flow"}) {
    vector<string> readers =
        gen == "rnn" ? vector<string>{"map", "independent", "once", "posterior"}
        : gen == "energy"
            ? vector<string>{"mean", "independent", "sample", "coupled"}
            : vector<string>{"inverse", "independent", "inverse", "inverse"};
    Message first;
    for (int k = 0; k < 4; k++) {
      Config c{gen,
               readers[k],
               gen == "flow" ? (k == 2   ? "fixed"
                                : k == 3 ? "rotate"
                                         : "multi")
                             : "none",
               1,
               2,
               1,
               1,
               7};
      c.validate();
      Simulation s(c), control(c);
      auto msg = s.speak(0, 1, 3, s.common, nullptr);
      if (!k)
        first = msg;
      if (k == 1)
        check(msg == first);
      auto &m = s.agents[0];
      gradients(m);
      if ((gen == "rnn" && k == 3) || (gen != "rnn" && !k))
        distribution(m);
      s.evaluate(2);
      for (int i : {0, 1})
        check(s.stats[0][0][i][1 - i].silent == s.stats[0][1][i][1 - i].silent);
      s.train(0);
      control.train(0);
      for (int i : {0, 1})
        check(s.agents[i].weights == control.agents[i].weights);
      check(s.dialogue.symbols.state == control.dialogue.symbols.state &&
            s.dialogue.actions.state == control.dialogue.actions.state &&
            s.dialogue.internal.state == control.dialogue.internal.state &&
            s.dialogue.decision.state == control.dialogue.decision.state &&
            s.solo.actions.state == control.solo.actions.state);
      c.shared = 0;
      Simulation split(c);
      check(split.speak(0, 1, 3, split.common, nullptr) == msg);
      gradients(split.agents[0]);
      cout << gen << " " << readers[k] << " " << c.transform << " OK" << endl;
    }
  }
}
