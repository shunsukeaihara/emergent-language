#include "simulation.hpp"
#include "tests.hpp"
int number(string s) {
  size_t n;
  int v = stoi(s, &n);
  check(n == s.size());
  return v;
}
int main(int argc, char **argv) try {
  if (argc == 2 && string(argv[1]) == "test") {
    tests();
    return 0;
  }
  check(argc == 9);
  Config c{argv[1],         argv[2],         argv[3],         number(argv[4]),
           number(argv[5]), number(argv[6]), number(argv[7]), number(argv[8])};
  c.validate();
  cout << setprecision(15) << "config";
  for (int i = 1; i < argc; i++)
    cout << " " << argv[i];
  cout << endl;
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
