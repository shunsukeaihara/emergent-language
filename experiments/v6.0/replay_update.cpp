// Diagnostic only. Locate the largest realized update to the motor cell.
// No new tasks, no resampling, and no changes to the model or stored weights.
#include "../v2.0/simulation.hpp"
int number(string s) { return stoi(s); }
#include "../v2.0/association.hpp"
using namespace assoc;
double cellNorm(const Params &p) {
  return sqrt(inner_product(p.begin() + Q, p.begin() + W, p.begin() + Q, 0.));
}
// Cross-check the manual motor BPTT against the old scalar autodiff tape.
void verifyGradient(const Net &net, Config cfg, int x, string log,
                    Params expected) {
  Engine init(0);
  Model model(cfg, init);
  model.weights = net.w;
  Params actual{};
  istringstream in(log);
  string token;
  while (in >> token && token != "|") {
    auto sep = token.find(':');
    if (sep == string::npos)
      break;
    X code = net.link(net.read(token.substr(0, sep)), false);
    string actions =
        token.substr(sep + 1, token.find_first_of(",;", sep + 1) - sep - 1);
    model.start(true);
    Z state = model.env(x), z;
    for (int i = 0; i < 4; i++)
      z[i] = code[i];
    V score;
    for (size_t t = 0; t < actions.size(); t++) {
      int a = actions[t] - '0';
      auto logits = model.preference(state, z);
      score = score + logarithm(probs(logits)[a]);
      if (t + 1 == actions.size())
        break;
      x = cfg.moveCell(x, a);
      state = model.linear<4>(Q, state, Q + 40) +
              model.linear<4>(Q + 16, model.bits(x), -1);
      for (int j = 0; j < 4; j++)
        state[j] = state[j] + model.w[Q + 24 + 4 * j + a];
      state = model.activate(state);
    }
    model.backward(score, actual);
  }
  add(expected, actual, -1);
  check(cellNorm(expected) < 1e-6 * max(1., cellNorm(actual)));
}
int main(int argc, char **argv) {
  check(argc == 3);
  string dir = string("raw/") + argv[1] + "/";
  int end = stoi(argv[2]);
  auto load = [&](int step) {
    ifstream f(dir + to_string(step) + ".bin", ios::binary);
    string h, version;
    getline(f, h);
    Options o;
    int n;
    istringstream s(h);
    s >> version >> o.seed >> o.pg >> o.rule >> o.reward >> o.average >>
        o.role >> o.generator >> o.solo >> o.action >> o.speech >> o.ts >>
        o.ta >> n;
    check(version == "association-v1" && n == step && !o.solo);
    o.validate();
    Run r(o);
    for (auto &net : r.pop)
      f.read((char *)&net.w, sizeof(Params));
    check(f.good());
    return r;
  };
  auto run = load(end - 5000), expected = load(end);
  int peakRound = -1, agent = -1;
  double peak = -1;
  Population saved;
  for (int r = end - 5000; r < end; r++) {
    auto before = run.pop;
    run.round(r);
    for (int j = 0; j < 3; j++) {
      auto diff = run.pop[j].w;
      add(diff, before[j].w, -1);
      if (cellNorm(diff) > peak) {
        peak = cellNorm(diff);
        peakRound = r;
        agent = j;
        saved = before;
      }
    }
  }
  for (int j = 0; j < 3; j++)
    check(run.pop[j].w == expected.pop[j].w);
  run.pop = saved;
  auto tasks = schedule(run.o.grid(), peakRound);
  vector<Episode> batch(48);
  vector<ostringstream> traces(48);
  double total = 0;
  for (int t = 0; t < 48; t++) {
    auto tr = tasks[t];
    run.play(tr, Random(run.key(0, 48L * peakRound + t)), &batch[t],
             &traces[t]);
    if (tr.i == agent || tr.j == agent)
      total += batch[t].reward;
  }
  cout << setprecision(12) << "verified " << end << " round " << peakRound + 1
       << " listener " << agent << " before " << cellNorm(saved[agent].w)
       << " delta " << peak << "\n";
  cout << "trial speaker start goal N R baseline score_norm pg_norm motor_norm "
          "trace\n";
  for (int t = 0; t < 48; t++) {
    auto [i, j, x, g] = tasks[t];
    if (j != agent)
      continue;
    auto &e = batch[t];
    check(run.o.ta == 1);
    verifyGradient(saved[j], run.o.grid(), x, traces[t].str(), e.listener);
    double b = (total - e.reward) / 31;
    cout << t << " " << i << " " << x << " " << g << " " << e.pairs << " "
         << e.reward << " " << b << " " << cellNorm(e.listener) << " "
         << abs(e.reward - b) * cellNorm(e.listener) / 1920 << " "
         << cellNorm(e.motor) / (9600 * max(e.pairs, 1)) << traces[t].str();
  }
}
