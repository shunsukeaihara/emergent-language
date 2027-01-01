void tests6() {
  Options o{1599, 2, 4, 5, 2, 1, 1, 0, 2, 1, 1, 1};
  Run run(o);
  auto n = run.pop[0];
  check(run.key(0, 599999999L * 48 + 47) < run.key(1, 0) &&
        run.key(1, 599999999L * 48 + 47) < run.key(2, 0));
  for (int gen : {1, 2, 3})
    for (bool rec : {false, true})
      for (int mode : {0, 1, 2}) {
        n.gen = gen;
        string m = "012", a = "134";
        auto objective = [&](Params *d) {
          int t = 0;
          return mode == 0
                     ? n.sequence<true>(6, 0, m, a, t, nullptr, d, .5, rec)
                     : n.sequence<false>(6, 5, m, a, t, nullptr, d, 2, rec,
                                         mode == 2);
        };
        Params d{};
        objective(&d);
        for (int i = 0; i < Size; i++) {
          if ((rec || mode == 2) && i >= B && i < B + 16)
            check(!d[i]);
          double saved = n.w[i];
          n.w[i] = saved + 1e-5;
          double plus = objective(nullptr);
          n.w[i] = saved - 1e-5;
          double minus = objective(nullptr);
          n.w[i] = saved;
          check(abs((plus - minus) / 2e-5 - d[i]) < 1e-7);
        }
      }
  X z{1, 2, 0, 0}, h{3, 4, 0, 0};
  n.w = {};
  n.w[B] = 2;
  n.w[B + 5] = 1;
  for (int k = 1; k <= 4; k++) {
    Params d{};
    n.local(d, k, z, h);
    check(d[B + 1] == array<double, 5>{0, 4, -20, 2, -9}[k]);
    if (k == 1)
      continue;
    auto value = [&]() {
      double v = 0;
      auto a = n.link(h, false), b = n.link(z, true);
      for (int i = 0; i < 4; i++) {
        if (k != 3)
          v -= .5 * pow(z[i] - a[i], 2);
        if (k != 2)
          v -= .5 * pow(h[i] - b[i], 2);
      }
      return k == 4 ? v / 2 : v;
    };
    for (int i = B; i < B + 16; i++) {
      double w = n.w[i];
      n.w[i] = w + 1e-5;
      double p = value();
      n.w[i] = w - 1e-5;
      double q = value();
      n.w[i] = w;
      check(abs((p - q) / 2e-5 - d[i]) < 1e-7);
    }
  }
  for (int k = 1; k <= 6; k++) {
    check(coefficient(k, -1, .25) ==
          array<double, 7>{0, 1, 0, -1, -1, 0, -1.25}[k]);
    check(coefficient(k, .5, .25) ==
          array<double, 7>{0, 1, 1, 1, .5, .5, .25}[k]);
  }
  for (int role : {1, 2, 3}) {
    o.role = role;
    Run r(o);
    for (int t = 0; t < 100; t++) {
      Episode e;
      r.play({0, 1, 6, 5}, Random(t), &e, nullptr);
      check((norm(e.localL) > 0) == (e.pairs && role != 2));
      check((norm(e.localS) > 0) == (e.pairs && role != 1));
    }
  }
  o.pg = 0;
  o.reward = 2;
  o.solo = 1;
  Run a(o), b(o);
  a.evaluate(1, nullptr);
  a.round(0);
  b.round(0);
  for (int i = 0; i < 3; i++)
    check(a.pop[i].w == b.pop[i].w);
  cout << "association gradients, roles, coefficients, isolation OK\n";
}
