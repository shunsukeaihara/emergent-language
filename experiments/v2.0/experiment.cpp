#include "simulation.hpp"
#include "tests.hpp"
int number(string s) {
  size_t n;
  int v = stoi(s, &n);
  check(n == s.size());
  return v;
}
void evaluateDirect(Simulation &frozen) {
  for (int i = 0; i < frozen.c.n; i++) {
    Random rng(frozen.key(7 + i));
    for (int x = 0; x < 4; x++)
      for (int g = 0; g < 4; g++) {
        int success = 0;
        long writes = 0;
        for (int k = 0; k < 160; k++) {
          int w = 0;
          success += frozen.respond(i, x, {}, rng, w, nullptr, nullptr, g) == g;
          writes += w;
        }
        cout << "direct " << i << " " << x << " " << g << " 160 " << success
             << " " << writes << '\n';
      }
  }
}
void curve(Config c, const vector<int> &points, bool trace, bool counts,
           bool direct) {
  Simulation train(c);
  int round = 0;
  for (int target : points) {
    long turns = train.read.events, symbols = train.gen.units,
         writes = train.action.units;
    double returns = train.returns, grad = train.gradSq,
           update = train.updateSq;
    while (round < target)
      train.train(round++);
    // A fresh evaluator resets all branch streams and cannot update the
    // learner.
    Simulation frozen(c);
    double displacement = 0;
    for (int i = 0; i < c.n; i++) {
      auto &w = frozen.agents[i].weights;
      for (int j = 0; j < Size; j++) {
        double diff = train.agents[i].weights[j] - w[j];
        displacement += diff * diff;
      }
      w = train.agents[i].weights;
    }
    frozen.evaluate(160, false, false,
                    trace && target == points.back() ? &cout : nullptr);
    if (direct && target == points.back())
      evaluateDirect(frozen);
    cout << "point " << round << " " << train.trials << " " << train.total
         << " " << train.wins << " " << train.returns << " " << train.gradSq
         << " " << train.updateSq << " " << train.returns - returns << " "
         << train.read.events - turns << " " << train.gen.units - symbols << " "
         << train.action.units - writes << " " << train.gradSq - grad << " "
         << train.updateSq - update << " " << displacement << " " << cpu()
         << '\n';
    if (c.limited())
      cout << "cuts " << train.cuts.message << " " << train.cuts.dialogue
           << '\n';
    for (int matched : {0, 1})
      for (int own : {0, 1})
        for (int i = 0; i < c.n; i++)
          for (int j = 0; j < c.n; j++)
            if (i != j) {
              cout << "eval " << matched << " " << own << " " << i << " " << j
                   << " ";
              const Stats &stats = frozen.stats[matched][own][i][j];
              stats.write(cout);
              if (c.limited())
                cout << " " << stats.cuts.message << " " << stats.cuts.dialogue;
              cout << '\n';
            }
    if (counts) {
      cout << "experience " << train.soloTime;
      for (int i = 0; i < c.n; i++)
        cout << " " << train.observations[i] << " " << train.choices[i];
      cout << '\n';
    }
    cout << flush;
  }
  cout << "end curve " << cpu() << endl;
}
int main(int argc, char **argv) try {
  if (argc == 2 && string(argv[1]) == "test") {
    tests();
    return 0;
  }
  check(argc >= 9);
  Config c{argv[1],         argv[2],         argv[3],         number(argv[4]),
           number(argv[5]), number(argv[6]), number(argv[7]), number(argv[8])};
  int arg = 9;
  bool message = false, time = false, trace = false, counts = false,
       direct = false;
  while (arg < argc && string(argv[arg]) != "--curve") {
    string flag = argv[arg++];
    if (flag == "--direct-final" && !direct) {
      direct = true;
      continue;
    }
    if (flag == "--counts" && !counts) {
      counts = true;
      continue;
    }
    if (flag == "--independent-partners" && !c.independentPartners) {
      c.independentPartners = true;
      continue;
    }
    if (flag == "--trace-final" && !trace) {
      trace = true;
      continue;
    }
    check(arg < argc);
    if (flag == "--max-message" && !message) {
      message = true;
      c.maxMessage = number(argv[arg++]);
    } else if (flag == "--max-time" && !time) {
      time = true;
      c.maxTime = number(argv[arg++]);
    } else
      throw invalid_argument("unknown or repeated limit");
  }
  check(argc == 9 || arg + 1 < argc);
  c.validate();
  cout << setprecision(15) << "config";
  for (int i = 1; i < argc; i++)
    cout << " " << argv[i];
  cout << endl;
  if (argc > 9) {
    vector<int> points;
    for (int i = arg + 1; i < argc; i++) {
      int t = number(argv[i]);
      check(t > (points.empty() ? 0 : points.back()) && t <= 10000);
      points.push_back(t);
    }
    curve(c, points, trace, counts, direct);
    return 0;
  }
  Simulation s(c);
  long budget = 35 * 16 * c.n * (c.dialogs + c.solo) * 14;
  int rounds = 0;
  while (rounds < 35 && s.total <= budget) {
    s.train(rounds++);
    cout << "round " << rounds << " " << s.trials << " " << s.total << " "
         << s.soloTime << " " << s.wins << " " << s.returns << " " << s.gradSq
         << " " << s.updateSq << endl;
  }
  for (int i = 0; i < c.n; i++) {
    auto a = s.agents[i].cost;
    cout << "agent " << i << " " << s.observations[i] << " " << s.choices[i]
         << " " << a.candidates << " " << a.tokens << " " << a.iterations << " "
         << a.proposals << " " << a.posteriors << "\n";
  }
  int index = 0;
  for (auto t : {&s.gen, &s.read, &s.action, &s.update}) {
    cout << "cost " << index << " " << t->ns << " " << t->events << " "
         << t->units << "\n";
    for (auto &[len, v] : t->samples) {
      sort(v.begin(), v.end());
      cout << "length " << index << " " << len << " " << v.size() << " "
           << v[(v.size() - 1) / 2] << " " << v[(v.size() * 95 - 1) / 100]
           << "\n";
    }
    index++;
  }
  bool pass = s.total <= budget && s.evaluate();
  for (int matched : {0, 1})
    for (int own : {0, 1})
      for (int i = 0; i < c.n; i++)
        for (int j = 0; j < c.n; j++)
          if (i != j) {
            cout << "eval " << matched << " " << own << " " << i << " " << j
                 << " ";
            s.stats[matched][own][i][j].write(cout);
            cout << "\n";
          }
  Distances distances;
  for (auto &row : s.records)
    for (auto &group : row)
      distances.add(group);
  cout << "distance " << distances.n << " " << distances.sum << " "
       << distances.baseline << "\n";
  cout << "end "
       << (pass               ? "pass"
           : s.total > budget ? "budget"
                              : "evaluation")
       << " " << s.agents[0].count() << " " << cpu() << endl;
} catch (exception &e) {
  cerr << e.what() << endl;
  return 2;
}
