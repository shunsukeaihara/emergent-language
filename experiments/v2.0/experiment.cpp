#include <fstream>
#include "initiation.hpp"
#include "partners.hpp"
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
            common = s.fresh(3, s.trialIndex(k,x,g,i,index++));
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
  bool words = false, directions = false;
  bool peers = false, replayAll = false, replaySame = false;
  bool initial = false, required = false, mass = false, tasks = false;
  int draws = 0;
  int bank = 0;
  string resume, save;
};
void reportEval(const Simulation &frozen, const char *tag, bool histogram) {
  const Config &c = frozen.c;
  for (int matched : {0, 1})
    for (int own : {0, 1})
      for (int i = 0; i < c.n; i++)
        for (int j = 0; j < c.n; j++)
          if (i != j) {
            cout << tag << " " << matched << " " << own << " " << i << " " << j
                 << " ";
            const Stats &stats = frozen.stats[matched][own][i][j];
            stats.write(cout);
            if (c.limited())
              cout << " " << stats.cuts.message << " " << stats.cuts.dialogue;
            if (histogram)
              cout << " " << stats.writes << " " << stats.utterances;
            cout << '\n';
          }
}
// Trial streams and the schedule depend only on the absolute round.
// Gradients have no momentum. Segment counters restart after a resume.
string checkpointHeader(const Config &c) {
  // grid1 was only emitted for the independent reader. Preserve those files.
  return string(c.reader == "independent" ? "grid1 " : "grid2 " + c.reader + " ") +
         to_string(c.seed) + " " + to_string(c.maxTime);
}
int restore(Simulation &s, const string &path) {
  ifstream in(path);
  string header;
  getline(in,header);
  check(header == checkpointHeader(s.c));
  int round;
  check((in >> round) && round >= 0 && round <= 1000000);
  for (auto &agent : s.agents)
    for (double &w : agent.weights)
      check((in >> w) && isfinite(w));
  string extra;
  check(!(in >> extra) && in.eof());
  return round;
}
void saveGrid(const Simulation &s, int round, const string &path) {
  ofstream out(path);
  out << checkpointHeader(s.c) << '\n' << round << '\n'
      << setprecision(numeric_limits<double>::max_digits10);
  for (auto &agent : s.agents)
    for (double w : agent.weights)
      out << w << '\n';
  out.close();
  check(out.good());
}
void curve(Config c, const vector<int> &points, bool trace, bool counts,
           bool direct, int exchange, Diagnostics d) {
  Simulation train(c);
  int round = d.resume.empty() ? 0 : restore(train,d.resume);
  check(round <= points.front());
  if (!d.resume.empty()) cout << "resumed " << round << '\n';
  for (int target : points) {
    long turns = train.read.events, symbols = train.gen.units,
         writes = train.action.units;
    double returns = train.returns, grad = train.gradSq,
           update = train.updateSq;
    TaskCounts tasks;
    while (round < target)
      train.train(round++, d.tasks ? &tasks : nullptr);
    // A fresh evaluator resets all branch streams and cannot update the
    // learner.
    Simulation frozen(c);
    frozen.evaluationBank = uint64_t(d.bank) << 53;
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
    bool partners = target == points.back() && (d.peers || d.replayAll || d.replaySame);
    bool words = target == points.back() && d.words;
    frozen.evaluate(c.side == 4 ? 10 : 160, false, false,
                    trace && target == points.back() ? &cout : nullptr, {},
                    d.histogram || probe || partners || words ? &rows : nullptr);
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
    reportEval(frozen, "eval", d.histogram);
    if (counts) {
      cout << "experience " << train.soloTime;
      for (int i = 0; i < c.n; i++)
        cout << " " << train.observations[i] << " " << train.choices[i];
      cout << '\n';
      if (c.balancedPartners)
        reportContacts(train, cout);
    }
    if (words) {
      map<tuple<int,int,int,string>,int> counts;
      for (auto &r : rows) {
        auto [i,j,x,g] = r.trial;
        if (r.own || x == g) continue;
        string w;
        if (r.msg.back() != 2) w = "!";
        else if (r.msg.size() == 1) w = ".";
        else for (size_t k = 0; k+1 < r.msg.size(); ++k) w += char('a'+r.msg[k]);
        ++counts[{i,x,g,w}];
      }
      for (auto &[key,n] : counts) {
        auto [i,x,g,w] = key;
        cout << "word " << i << " " << x << " " << g << " " << w << " " << n << '\n';
      }
    }
    if (partners) {
      if (d.peers) {
        auto p = compareListeners(frozen, rows);
        cout << "peers " << p.n << " " << p.same << " " << p.sameCorrect
             << " " << p.different << " " << p.differentCorrect << '\n';
      }
      for (bool same : {false,true}) {
        if (!(same ? d.replaySame : d.replayAll))
          continue;
        auto p = replayDialogue(frozen, rows, same);
        if (d.directions)
          for (int i = 0; i < c.n; ++i)
            for (int j = 0; j < c.n; ++j) {
              if (i == j) continue;
              auto &v = p.direction[i][j];
              auto &e = p.edits[i][j];
              cout << "direction " << same << " " << i << " " << j << " "
                   << v.n << " " << v.last << " " << e.eligible << " " << e.changed
                   << " " << e.missing << " " << e.noAlternative << '\n';
            }
        auto &e = p.changes;
        cout << "replay " << same << " " << p.stats.n << " " << p.stats.first
             << " " << p.stats.last << " " << e.eligible << " " << e.changed
             << " " << e.missing << " " << e.noAlternative << '\n';
      }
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
    if (d.tasks)
      reportTasks(tasks, train, cout);
    if (d.required) {
      Simulation required(c);
      for (int i = 0; i < c.n; ++i)
        required.agents[i].weights = train.agents[i].weights;
      vector<FirstResponse> paired;
      required.evaluate(160, false, false, nullptr, {},
                        d.histogram ? &paired : nullptr, true);
      reportEval(required, "required", d.histogram);
      if (d.histogram) {
        check(paired.size() == rows.size());
        for (size_t k = 0; k < rows.size(); ++k)
          if (rows[k].msg.size() > 1)
            check(paired[k].msg == rows[k].msg && paired[k].state == rows[k].state);
        distribution(paired, cout, "required_hist");
      }
      for (int i = 0; i < c.n; ++i)
        check(required.agents[i].weights == train.agents[i].weights);
    }
    if (d.mass)
      reportMass(frozen, cout);
    if (d.draws)
      probeAll(frozen, d.draws, cout);
    for (int i = 0; i < c.n; ++i)
      check(frozen.agents[i].weights == train.agents[i].weights);
    cout << flush;
  }
  if (!d.save.empty()) saveGrid(train,round,d.save);
  cout << "end curve " << cpu() << endl;
}
#include "association.hpp"
#include "stability.hpp"
int main(int argc, char **argv) try {
  if (argc > 1 && string(argv[1]) == "stability") return assoc::main8(argc,argv);
  if (argc > 1 && string(argv[1]) == "association") return assoc::main6(argc,argv);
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
    if (flag == "--words") { d.words = true; continue; }
    if (flag == "--directions") { d.directions = true; continue; }
    if (flag == "--balanced-partners") {
      c.balancedPartners = true;
      continue;
    }
    if (flag == "--peer-probe" || flag == "--replay-all" || flag == "--replay-same") {
      if (flag == "--peer-probe") d.peers = true;
      if (flag == "--replay-all") d.replayAll = true;
      if (flag == "--replay-same") d.replaySame = true;
      continue;
    }
    if (flag == "--eval-initial") {
      d.initial = true;
      continue;
    }
    if (flag == "--eval-required-start") {
      d.required = true;
      continue;
    }
    if (flag == "--message-probabilities") {
      d.mass = true;
      continue;
    }
    if (flag == "--task-counts") {
      d.tasks = true;
      continue;
    }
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
    if (flag == "--grid-save") d.save = value;
    else if (flag == "--grid-resume") d.resume = value;
    else if (flag == "--eval-bank") d.bank = number(value);
    else if (flag == "--side") c.side = number(value);
    else if (flag == "--require-start-rounds") {
      c.requireStartRounds = number(value);
      check(c.requireStartRounds >= 0);
    } else if (flag == "--probe-draws-per-half") {
      d.draws = number(value);
      // The 96 probe groups must stay inside this seed's key range.
      check(d.draws > 0 && 32000000L + 4L*96*d.draws <= (1L << 32));
    } else if (flag == "--reinstruct") {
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
  bool segmented = flags.count("--grid-save") || flags.count("--grid-resume") ||
                   flags.count("--eval-bank");
  if (segmented) {
    check(c.side == 4 && c.gen == "rnn" &&
          (c.reader == "independent" || c.reader == "map") &&
          c.shared && c.reinstruct && c.maxTime > 0 && c.maxMessage == 16 &&
          c.seed < (1<<21) && d.bank >= 0 && d.bank < 2048);
    check(!flags.count("--grid-resume") || !d.resume.empty());
    check(!flags.count("--grid-save") || (!d.save.empty() && !ifstream(d.save)));
  }
  if (c.side == 4) check(!direct && !exchange && !d.histogram && !d.swapAll && !d.swapSame);
  if (d.directions) check(d.replaySame || d.replayAll);
  if (d.peers || d.replayAll || d.replaySame)
    check(c.trialStreams && c.maxTime > 0);
  if (flags.count("--require-start-rounds") || d.required || d.tasks || d.mass || d.draws)
    check(c.gen == "rnn" && c.reader == "map" && c.n == 2 && !c.solo &&
          c.dialogs == 1 && !c.reinstruct && c.trialStreams &&
          c.maxMessage == 2 && c.maxTime >= 2);
  cout << setprecision(15) << "config";
  for (int i = 1; i < argc; i++)
    cout << " " << argv[i];
  cout << endl;
  if (argc > 9) {
    vector<int> points;
    for (int i = arg + 1; i < argc; i++) {
      int t = number(argv[i]);
      check(t > (points.empty() ? 0 : points.back()) && t <= (segmented ? 1000000 : c.side == 4 ? 40000 : 10000));
      points.push_back(t);
    }
    check(c.requireStartRounds <= points.back());
    if (d.initial)
      points.insert(points.begin(), 0);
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
