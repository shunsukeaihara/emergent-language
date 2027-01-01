// Independent recomputation of a full round of PG0 link updates.
#define main simulator_main
#include "../v2.0/experiment.cpp"
#undef main
int main() {
  using namespace assoc;
  for (int average : {1, 2}) {
    Options o{1599, 0, 1, 1, average, 1, 1, 0, 2, 1, 1, 1};
    Run r(o);
    Params expected[3]{};
    int t = 0;
    set<int> sizes;
    for (auto tr : schedule(o.grid(), 0)) {
      Episode e;
      r.play(tr, Random(r.key(0, t++)), &e, nullptr);
      sizes.insert(e.pairs);
      if (!e.pairs)
        check(norm(e.localL) == 0 && norm(e.motor) == 0 &&
              norm(e.language) == 0);
      else
        for (int k = B; k < B + 16; k++)
          expected[tr.j][k] +=
              e.localL[k] / 9600 / (average == 1 ? 1 : e.pairs);
    }
    for (int n : {0, 1, 2})
      check(sizes.count(n));
    Run updated(o);
    updated.round(0);
    o.solo = 1;
    Run solo(o);
    solo.round(0);
    for (int i = 0; i < 3; i++)
      for (int k = B; k < B + 16; k++) {
        check(abs(updated.pop[i].w[k] - r.pop[i].w[k] - expected[i][k]) <
              1e-14);
        check(solo.pop[i].w[k] == updated.pop[i].w[k]);
      }
    auto &net = r.pop[1];
    Params a{}, b{};
    net.local(a, 1, net.cell(F, coords(6, 0)), net.read("12"));
    net.local(b, 1, net.cell(F, coords(6, 5)), net.read("12"));
    check(a != b);
  }
}
