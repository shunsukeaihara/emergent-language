#pragma once
#include "responses.hpp"

// Order shared with TrainingTask, plus silence and incomplete prefixes.
struct MessageMass {
  double silent = 0, words[6]{}, unfinished = 0;
  double complete() const {
    return accumulate(begin(words), end(words), 0.);
  }
};

MessageMass messageMass(Model &m, int x, int g, bool required) {
  m.start(false);
  Z z = m.intent(x, g), h = m.env(x);
  auto first = probs(m.logits(h, z));
  if (required) {
    auto p = m.startProbabilities(h, z);
    first = {p[0], p[1], 0};
  }
  MessageMass mass;
  mass.silent = first[2].x;
  for (int a : {0, 1}) {
    Z prefix = m.step(h, a);
    auto second = probs(m.logits(prefix, z));
    mass.words[a] = first[a].x * second[2].x;
    for (int b : {0, 1}) {
      double ab = first[a].x * second[b].x;
      auto third = probs(m.logits(m.step(prefix, b), z));
      mass.words[wordIndex({a,b,2})] = ab * third[2].x;
      mass.unfinished += ab * (third[0].x + third[1].x);
    }
  }
  check(abs(mass.silent + mass.complete() + mass.unfinished - 1) < 1e-12);
  return mass;
}

void reportMass(Simulation &s, ostream &out) {
  for (int required : {0, 1})
    for (int i : {0, 1})
      for (int x = 0; x < 4; ++x)
        for (int g = 0; g < 4; ++g) {
          auto p = messageMass(s.agents[i], x, g, required);
          out << "mass " << required << " " << i << " " << x << " " << g
              << " " << p.silent;
          for (double v : p.words)
            out << " " << v;
          out << " " << p.unfinished << '\n';
        }
}

void probeAll(Simulation &s, int draws, ostream &out) {
  const Message words[] = {{0,2},{1,2},{0,0,2},{0,1,2},{1,0,2},{1,1,2}};
  for (int j : {0, 1}) {
    Model &m = s.agents[j];
    m.start(false);
    for (int x = 0; x < 4; ++x)
      for (const auto &word : words) {
        int k = wordIndex(word);
        // MAP reads deterministically; only the action draws need repeating.
        Random reader(s.key(15));
        V score;
        Z z = m.listen(x, word, reader, score);
        for (int half : {0, 1}) {
          array<int, 5> ends{};
          long group = ((half*2+j)*4+x)*6+k;
          for (int t = 0; t < draws; ++t) {
            Random rng = s.fresh(32, group*draws+t);
            int writes = 0;
            V actionScore;
            int y = m.act(x, z, rng, actionScore, writes,
                          s.c.remaining(word.size()-1));
            ends[y+1]++;
          }
          out << "probe " << j << " " << x << " " << k << " " << half;
          for (int n : ends)
            out << " " << n;
          out << '\n';
        }
      }
  }
}

void reportTasks(const TaskCounts &counts, const Simulation &train, ostream &out) {
  for (int i : {0, 1}) {
    out << "norms " << i << " " << counts.gradSq[i] << " " << counts.updateSq[i]
        << " " << train.choices[i] << '\n';
    for (int x = 0; x < 4; ++x)
      for (int g = 0; g < 4; ++g) {
        const auto &v = counts.tasks[i][x][g];
        out << "task " << i << " " << x << " " << g << " " << v.silent
            << " " << v.unfinished;
        for (auto n : v.words)
          out << " " << n;
        out << " " << v.writes;
        for (auto n : v.ends)
          out << " " << n;
        out << " " << v.payoff << '\n';
      }
  }
}
