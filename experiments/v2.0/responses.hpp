#pragma once
#include "pool.hpp"
#include <tuple>

// Normal first messages and post-stop states, including every failed trial.
void distribution(const vector<FirstResponse> &rows, ostream &out,
                  const char *tag = "hist") {
  map<tuple<int, int, int, int, string>, array<int, 5>> counts;
  for (auto &r : rows) {
    auto [i, j, x, g] = r.trial;
    string word;
    for (size_t k = 0; k + 1 < r.msg.size(); ++k)
      word += char('a' + r.msg[k]);
    if (r.msg.back() != 2)
      word += '!';
    else if (word.empty())
      word = ".";
    counts[{i, r.own ? i : j, x, g, word}][r.state + 1]++;
  }
  for (auto &[key, states] : counts) {
    auto &[i, j, x, g, word] = key;
    out << tag << " " << i << " " << j << " " << x << " " << g << " " << word;
    for (int n : states)
      out << " " << n;
    out << '\n';
  }
}

struct Probe {
  long n = 0, first = 0;
  Changes edits;
};

array<Probe, 2> swapFirst(Simulation &s, const vector<FirstResponse> &rows,
                          bool same) {
  // Group by actual listener, including the self branch. Multiplicity matters.
  Pool pools[MaxAgents][MaxAgents][4];
  for (auto &r : rows) {
    auto [i, j, x, g] = r.trial;
    if (x != g && r.msg.size() > 1 && r.msg.back() == 2)
      pools[i][r.own ? i : j][x].add(r.msg);
  }
  array<Probe, 2> results{};
  long index[2]{};
  for (auto &r : rows) {
    auto [i, j, x, g] = r.trial;
    if (x == g)
      continue;
    auto &p = results[r.own];
    p.n++;
    // The two listeners get the same draw when their pools coincide.
    Engine draw(s.key(same ? 13 : 12) + index[r.own]++);
    int listener = r.own ? i : j;
    auto word = r.msg;
    pools[i][listener][x].draw(word, same, draw, p.edits);
    check(!p.edits.missing);
    if (word.size() == 1 || word.back() != 2)
      continue; // Silence and excess are failures on mismatched trials.
    Random copy = r.before;
    int writes = 0;
    int y = s.respond(listener, x, word, copy, writes, nullptr, nullptr, -1,
                      word.size() - 1);
    check(word != r.msg || y == r.state);
    p.first += y == g;
  }
  return results;
}
