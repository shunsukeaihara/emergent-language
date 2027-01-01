#include "stopping.hpp"

struct Result {
  Stats stats;
  Changes edits;
};

string record(const Stats &s) {
  ostringstream out;
  s.write(out);
  out << " " << s.cuts.message << " " << s.cuts.dialogue;
  return out.str();
}

void run(const Frozen &f, int seed, string site, bool same) {
  Config c = f.c;
  c.seed = seed;
  Simulation s(c);
  for (int i = 0; i < c.n; i++)
    s.agents[i].weights = f.weights[i];

  Result results[2][2][3][3]{};
  size_t input = 0;
  auto replay = [&](int k, Trial trial, const Message &msg) {
    auto [i,j,x,g] = trial;
    if (x != g && seed == f.c.seed) {
      int id = f.ids.at(input++);
      check(id < 0 ? msg.back() != 2 :
            id == 0 ? msg == Message{2} : msg == f.labels.at(id).second);
    }
    if (site == "normal")
      return;

    // Each trial reserves three independent draws/streams. Both branches
    // receive exactly the same first word, even for stochastic readers.
    uint64_t base = s.key(11) + 3 * (((k * 4 + x) * 4 + g) * c.n + i);
    Message first = msg;
    Changes common;
    if (site == "first" || site == "all") {
      Engine rng(base);
      f.pool[i][x].draw(first, same, rng, common);
    }
    for (int own : {0,1}) {
      auto &result = results[x == g][own][i][j];
      auto &edits = result.edits;
      edits.eligible += common.eligible;
      edits.changed += common.changed;
      edits.missing += common.missing;
      edits.noAlternative += common.noAlternative;
      Random copy = own ? s.self : s.other;
      Engine rng(base + 1 + own);
      Simulation::Replay branch{result.stats, [&](int state, Message &m) {
        if (site == "later" || site == "all")
          f.pool[i][state].draw(m, same, rng, edits);
      }};
      s.branch(trial, own, first, {}, false, nullptr, &copy, &branch);
    }
  };
  s.evaluate(160, false, false, nullptr, replay);
  check(seed != f.c.seed || input == f.ids.size());
  size_t row = 0;
  for (int i = 0; i < c.n; i++)
    check(s.agents[i].weights == f.weights[i]);
  for (int matched : {0,1})
    for (int own : {0,1})
      for (int i = 0; i < c.n; i++)
        for (int j = 0; j < c.n; j++) {
          if (i == j)
            continue;
          auto &base = s.stats[matched][own][i][j];
          ostringstream key;
          key << matched << " " << own << " " << i << " " << j << " ";
          if (seed == f.c.seed)
            check("eval " + key.str() + record(base) == f.expected.at(row++));
          auto &r = results[matched][own][i][j];
          auto &v = site == "normal" ? base : r.stats;
          if (site == "sham")
            check(record(v) == record(base) && v.recovered == base.recovered &&
                  v.utterances == base.utterances);
          if (site == "later")
            check(v.first == base.first);
          auto &e = r.edits;
          cout << "result " << key.str() << record(v) << " " << v.utterances
               << " " << v.recovered << " " << e.eligible << " " << e.changed
               << " " << e.missing << " " << e.noAlternative << '\n';
        }
  cout << "complete " << input << " " << row << " " << cpu() << endl;
}

int main(int argc, char **argv) try {
  if (argc != 9 && argc != 11)
    throw invalid_argument("--weights FILE --site normal|sham|first|later|all "
                           "--same-length 0|1 --eval-seed N or --weights FILE --eval-seed N "
                           "--signal neutral|a|b --stop learned|blind|oracle --observe current|initial");
  map<string,string> args;
  for (int k = 1; k < argc; k += 2)
    check(args.emplace(argv[k], argv[k+1]).second);
  string value = args.at("--eval-seed");
  int seed = stoi(value);
  check(seed >= 0 && to_string(seed) == value);
  Frozen f(args.at("--weights"));
  cout << "config";
  for (int k = 1; k < argc; k++)
    cout << " " << argv[k];
  cout << endl;
  if (argc == 11) {
    stopping(f, seed, args.at("--signal"), args.at("--stop"), args.at("--observe"));
    return 0;
  }
  string site = args.at("--site"), same = args.at("--same-length");
  check(set<string>{"normal","sham","first","later","all"}.count(site) &&
        (same == "0" || (same == "1" && site != "normal" && site != "sham")));
  run(f, seed, site, same == "1");
} catch (const exception &e) {
  cerr << e.what() << endl;
  return 1;
}
