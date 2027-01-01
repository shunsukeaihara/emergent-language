#pragma once
#include "partner_tests.hpp"
#include "initiation_tests.hpp"
#include "instruction_tests.hpp"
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
void cutoffTests() {
  for (string gen : {"rnn", "flow", "energy"}) {
    Config c{
        gen, "independent", gen == "flow" ? "multi" : "none", 1, 2, 1, 0, 7, 2,
        3};
    Simulation s(c);
    for (auto &m : s.agents) {
      m.weights.fill(0);
      m.weights[D + 15] = 100;
    }
    s.train(0);
    check(s.total == 64 && s.cuts.message == 32 && !s.cuts.dialogue &&
          !s.wins && s.returns == -32);
    s.evaluate(1, false, false);
    for (int own : {0, 1}) {
      auto &a = s.stats[1][own][0][1];
      check(a.n == 4 && a.cuts.message == 4 && !a.last && !a.first &&
            !a.turns && !a.silent);
    }
  }
  Config c{"rnn", "independent", "none", 1, 2, 1, 0, 7, 0, 2};
  Simulation s(c);
  for (auto &m : s.agents) {
    m.weights.fill(0);
    m.weights[D + 17] = 100;
    m.weights[W + 20] = 100;
  }
  // One symbol, one write (already at goal), then an excess write.
  s.branch({0, 1, 0, 0}, 0, {0, 2}, {}, false);
  auto &a = s.stats[1][0][0][1];
  check(a.cuts.dialogue == 1 && !a.last && !a.first && a.time == 2);
  // Exact boundary: action stop and EOS are legal.
  s.agents[1].weights[W + 24] = 200;
  s.branch({0, 1, 0, 0}, 0, {0, 1, 2}, {}, false);
  check(a.cuts.dialogue == 1 && a.last == 1 && a.fast == 1 && a.time == 4);
  s.agents[0].weights[D + 15] = 200;
  s.agents[1].weights[D + 15] = 200;
  s.train(0);
  check(s.cuts.dialogue == 32 && s.returns == -32 && s.total == 64);
  // An excess selection contributes its log probability to the gradient.
  auto &m = s.agents[0];
  m.weights.fill(0);
  m.start(true);
  V score;
  Random r(7);
  auto msg = m.say(0, {}, r, score, 2);
  Params grad{};
  m.backward(score, grad);
  closeTo(grad[D + 15 + msg[0]], 2. / 3);
}
void tests() {
  partnerTests();
  initiationTests();
  instructionTests();
  cutoffTests();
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
        c.independentPartners = true;
        int pairs[3][3][16]{};
        for (int round : {9998, 9999}) {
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
      check(split.evaluationBank == 0 &&
            split.dialogue.symbols.state == split.key(1) &&
            split.solo.symbols.state == split.key(2) &&
            split.common.symbols.state == split.key(3) &&
            split.other.symbols.state == split.key(4) &&
            split.self.symbols.state == split.key(5));
      check(split.speak(0, 1, 3, split.common, nullptr) == msg);
      gradients(split.agents[0]);
      cout << gen << " " << readers[k] << " " << c.transform << " OK" << endl;
    }
  }
}
