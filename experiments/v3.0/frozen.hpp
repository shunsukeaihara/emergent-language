#pragma once
#include "../v2.0/simulation.hpp"
#include <sstream>

struct Changes {
  long eligible = 0, changed = 0, missing = 0, noAlternative = 0;
};

struct Pool {
  // Index 0 contains the entire multiset. Other indices preserve length.
  vector<Message> words[17];

  void add(const Message &m) {
    words[0].push_back(m);
    words[m.size() - 1].push_back(m);
  }

  void draw(Message &m, bool same, Engine &rng, Changes &count) const {
    if (m.size() == 1 || m.back() != 2)
      return;
    count.eligible++;
    auto &choices = words[same ? m.size() - 1 : 0];
    if (choices.empty()) {
      count.missing++;
      return;
    }
    if (same && all_of(choices.begin(), choices.end(),
                       [&](const Message &v) { return v == m; })) {
      count.noAlternative++;
      return;
    }
    auto &v = choices[uniform_int_distribution<size_t>(0, choices.size()-1)(rng)];
    check(!same || v.size() == m.size());
    count.changed += v != m;
    m = v;
  }
};

struct Frozen {
  Config c{};
  Params weights[3];
  Pool pool[3][4];
  vector<int> ids;
  map<int, pair<int, Message>> labels;
  vector<string> expected;

  explicit Frozen(const string &file) {
    ifstream src(file);
    string line, tag;
    auto next = [&]() {
      if (!getline(src, line))
        throw runtime_error("incomplete exchange file");
      return istringstream(line);
    };
    auto config = next();
    config >> tag >> c.gen >> c.reader >> c.transform >> c.shared >> c.n
           >> c.dialogs >> c.solo >> c.seed;
    string flags;
    getline(config, flags);
    check(tag == "config" && c.shared == 1 &&
          flags == " --max-message 16 --max-time 64 --counts --independent-partners"
                   " --exchange-final 256 --curve 10000");
    c.maxMessage = 16;
    c.maxTime = 64;
    c.independentPartners = true;
    c.validate();

    vector<pair<int,int>> contexts;
    for (int k = 0; k < 160; k++)
      for (int x = 0; x < 4; x++)
        for (int g = 0; g < 4; g++)
          if (x != g)
            for (int i = 0; i < c.n; i++) {
              int a, b, h, j, id;
              auto in = next();
              check((in >> tag >> a >> b >> h >> j >> id) && in.eof() &&
                    tag == "input" && a == k && b == x && h == g &&
                    j == i && id >= -1);
              ids.push_back(id);
              contexts.emplace_back(i, x);
            }
    set<pair<int, int>> readers;
    set<pair<int, Message>> unique;
    next();
    while (line.rfind("response ", 0) == 0) {
      istringstream in(line);
      int id, x, j;
      string word;
      check((in >> tag >> id >> x >> j >> word) && id > 0 && j >= 0 &&
            j < c.n && readers.emplace(id,j).second && word.size() <= 16);
      Message m;
      for (char ch : word) {
        check(ch == 'a' || ch == 'b');
        m.push_back(ch - 'a');
      }
      m.push_back(2);
      auto label = make_pair(x, m);
      check(labels.emplace(id, label).first->second == label);
      unique.insert(label);
      double sum = 0, p;
      int total = 0, n;
      for (int a = 0; a < 5; a++) {
        check((in >> p) && p >= 0);
        sum += p;
      }
      for (int a = 0; a < 5; a++) {
        check((in >> n) && n >= 0 && n <= 256);
        total += n;
      }
      check(in.eof() && abs(sum - 1) < 1e-10 && total == 256);
      next();
    }
    set<int> used;
    for (size_t t = 0; t < ids.size(); t++)
      if (ids[t] > 0) {
        auto [i,x] = contexts[t];
        auto &label = labels.at(ids[t]);
        check(label.first == x);
        pool[i][x].add(label.second);
        used.insert(ids[t]);
      }
    check(used.size() == labels.size() && unique.size() == used.size() &&
          readers.size() == used.size() * c.n);

    for (int i = 0; i < c.n; i++) {
      istringstream in(line);
      int j;
      check((in >> tag >> j) && tag == "weights" && i == j);
      for (double &v : weights[i])
        check((in >> v) && isfinite(v));
      check(in.eof());
      next();
    }
    istringstream point(line);
    int rounds, trials;
    check((point >> tag >> rounds >> trials) && tag == "point" &&
          rounds == 10000 && trials == 160000*c.n*(c.dialogs+c.solo));
    next();
    check(line.rfind("cuts ",0) == 0);
    for (int i = 0; i < 4*c.n*(c.n-1); i++) {
      next();
      check(line.rfind("eval ",0) == 0);
      expected.push_back(line);
    }
    next();
    check(line.rfind("experience ",0) == 0);
    auto end = next();
    long ns;
    check((end >> tag >> flags >> ns) && tag == "end" && flags == "curve" &&
          ns > 0 && end.eof() && !getline(src,line));
  }
};
