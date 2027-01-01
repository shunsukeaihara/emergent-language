#include "responses.hpp"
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
// Recreate the standard first messages, including matched trials so the
// generation stream stays aligned. Only completed, nonempty words are inputs.
void exchangeFinal(Simulation &s, int draws) {
  Random common(s.key(3)), probe(s.key(10));
  map<pair<int, Message>, int> words;
  long index = 0;
  for (int k = 0; k < 160; k++)
    for (int x = 0; x < 4; x++)
      for (int g = 0; g < 4; g++)
        for (int i = 0; i < s.c.n; i++) {
          if (s.c.trialStreams)
            common = s.fresh(3, index++);
          auto msg = s.speak(i, x, g, common, nullptr);
          if (x == g)
            continue;
          int id = msg.back() != 2 ? -1 : 0;
          if (msg.back() == 2 && msg.size() > 1)
            id = words.emplace(make_pair(x, msg), int(words.size()) + 1).first->second;
          cout << "input " << k << " " << x << " " << g << " " << i << " " << id << '\n';
        }
  for (auto &[key, id] : words) {
    auto &[x, msg] = key;
    for (int j = 0; j < s.c.n; j++) {
      auto &m = s.agents[j];
      array<double, 5> first{};
      array<int, 5> end{};
      m.start(false);
      Z z;
      for (int k = 0; k < draws; k++) {
        V score;
        // Only MAP, mean, independent and once are deterministic readers.
        if (!k || (s.c.reader != "map" && s.c.reader != "mean" &&
                   s.c.reader != "independent" && s.c.reader != "once"))
          z = m.listen(x, msg, probe, score);
        auto p = probs(m.preference(m.env(x), z));
        for (int a = 0; a < 5; a++)
          first[a] += p[a].x;
        int writes = 0;
        int y = m.act(x, z, probe, score, writes, s.c.remaining(msg.size() - 1));
        end[y < 0 ? 4 : y]++;
      }
      cout << "response " << id << " " << x << " " << j << " ";
      for (size_t t = 0; t + 1 < msg.size(); t++)
        cout << char('a' + msg[t]);
      for (auto p : first)
        cout << " " << p / draws;
      for (auto v : end)
        cout << " " << v;
      cout << '\n';
    }
  }
  cout << setprecision(17);
  for (int j = 0; j < s.c.n; j++) {
    cout << "weights " << j;
    for (double w : s.agents[j].weights)
      cout << " " << w;
    cout << '\n';
  }
  cout << setprecision(15);
}
struct Diagnostics {
  bool histogram = false, swapAll = false, swapSame = false;
};
void curve(Config c, const vector<int> &points, bool trace, bool counts,
           bool direct, int exchange, Diagnostics d) {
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
    vector<FirstResponse> rows;
    bool probe = target == points.back() && (d.swapAll || d.swapSame);
    frozen.evaluate(160, false, false,
                    trace && target == points.back() ? &cout : nullptr, {},
                    d.histogram || probe ? &rows : nullptr);
    if (direct && target == points.back())
      evaluateDirect(frozen);
    if (exchange && target == points.back())
      exchangeFinal(frozen, exchange);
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
              if (d.histogram)
                cout << " " << stats.writes << " " << stats.utterances;
              cout << '\n';
            }
    if (counts) {
      cout << "experience " << train.soloTime;
      for (int i = 0; i < c.n; i++)
        cout << " " << train.observations[i] << " " << train.choices[i];
      cout << '\n';
    }
    if (d.histogram)
      distribution(rows, cout);
    if (probe)
      for (bool same : {false, true}) {
        if (!(same ? d.swapSame : d.swapAll))
          continue;
        auto result = swapFirst(frozen, rows, same);
        for (int own : {0, 1}) {
          auto &p = result[own];
          auto &e = p.edits;
          cout << "swap " << same << " " << own << " " << p.n << " " << p.first
               << " " << e.eligible << " " << e.changed << " " << e.noAlternative
               << '\n';
        }
      }
    for (int i = 0; i < c.n; ++i)
      check(frozen.agents[i].weights == train.agents[i].weights);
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
  int arg = 9, exchange = 0;
  Diagnostics d;
  bool trace = false, counts = false, direct = false;
  set<string> flags;
  while (arg < argc && string(argv[arg]) != "--curve") {
    string flag = argv[arg++];
    check(flags.insert(flag).second);
    if (flag == "--histogram") {
      d.histogram = true;
      continue;
    }
    if (flag == "--swap-all" || flag == "--swap-same") {
      (flag == "--swap-all" ? d.swapAll : d.swapSame) = true;
      continue;
    }
    if (flag == "--exchange-final") {
      check(arg < argc);
      exchange = number(argv[arg++]);
      check(exchange > 0);
      continue;
    }
    if (flag == "--direct-final") {
      direct = true;
      continue;
    }
    if (flag == "--counts") {
      counts = true;
      continue;
    }
    if (flag == "--independent-partners") {
      c.independentPartners = true;
      continue;
    }
    if (flag == "--trace-final") {
      trace = true;
      continue;
    }
    check(arg < argc);
    string value = argv[arg++];
    if (flag == "--reinstruct") {
      check(value == "0" || value == "1");
      c.reinstruct = value == "1";
    } else if (flag == "--streams") {
      check(value == "legacy" || value == "trial");
      c.trialStreams = value == "trial";
    } else if (flag == "--max-message")
      c.maxMessage = number(value);
    else if (flag == "--max-time")
      c.maxTime = number(value);
    else
      throw invalid_argument("unknown option");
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
    curve(c, points, trace, counts, direct, exchange, d);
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
