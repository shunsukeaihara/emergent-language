#pragma once
#include "simulation.hpp"

struct Changes {
  long eligible = 0, changed = 0, missing = 0, noAlternative = 0;
};

struct Pool {
  // Index 0 contains the entire multiset. Other indices preserve length.
  map<size_t, vector<Message>> words;

  void add(const Message &m) {
    words[0].push_back(m);
    words[m.size() - 1].push_back(m);
  }

  void draw(Message &m, bool same, Engine &rng, Changes &count) const {
    if (m.size() == 1 || m.back() != 2)
      return;
    count.eligible++;
    auto it = words.find(same ? m.size() - 1 : 0);
    if (it == words.end()) {
      count.missing++;
      return;
    }
    auto &choices = it->second;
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
