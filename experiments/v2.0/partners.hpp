#pragma once
#include "responses.hpp"

void reportContacts(const Simulation &s, ostream &out) {
  for (int i = 0; i < s.c.n; ++i)
    for (int j = 0; j < s.c.n; ++j) {
      if (i == j)
        continue;
      auto &v = s.contacts[i][j];
      auto range = minmax_element(begin(v.tasks), begin(v.tasks) + s.c.states()*s.c.states());
      out << "contact " << i << " " << j << " "
          << accumulate(begin(v.tasks), begin(v.tasks) + s.c.states()*s.c.states(), 0L) << " "
          << *range.first << " " << *range.second << " " << v.received << '\n';
    }
}

// The first response in each trial was sampled in the ordinary evaluation.
// Use fresh action draws for both repeats. A timeout never counts as agreement.
struct Agreement {
  long n = 0, same = 0, sameCorrect = 0, different = 0, differentCorrect = 0;
};

Agreement compareListeners(Simulation &s, const vector<FirstResponse> &rows) {
  Agreement result;
  long index = 0;
  for (auto &r : rows) {
    if (r.own)
      continue;
    auto [i,j,x,g] = r.trial;
    long id = s.evalIndex(index / (s.c.states()*s.c.states()*s.c.n),x,g,i,index);
    index++;
    if (x == g || r.msg.size() == 1 || r.msg.back() != 2)
      continue;
    auto repeat = [&](int listener, int purpose) {
      auto rng = s.fresh(purpose,id);
      int writes = 0;
      return s.respond(listener,x,r.msg,rng,writes,nullptr,nullptr,-1,r.msg.size()-1);
    };
    result.n++;
    int y = repeat(j,40);
    result.same += y >= 0 && y == r.state;
    result.sameCorrect += y == g;
    if (s.c.n > 2) {
      Engine pick(s.key(41)+id);
      int listener = uniform_int_distribution<int>(0,s.c.n-3)(pick);
      if (listener >= min(i,j)) listener++;
      if (listener >= max(i,j)) listener++;
      check(listener < s.c.n && listener != i && listener != j);
      y = repeat(listener,42);
      result.different += y >= 0 && y == r.state;
      result.differentCorrect += y == g;
    }
  }
  return result;
}

struct DialogueProbe {
  Stats stats;
  Changes changes;
  Stats direction[MaxAgents][MaxAgents]{};
  Changes edits[MaxAgents][MaxAgents]{};
};

// Reuse the experiment 3 replay. A speaker has 160 draws per task in every
// population. Pool across listeners so pool sizes do not shrink with N.
DialogueProbe replayDialogue(Simulation &s, const vector<FirstResponse> &rows,
                             bool same, bool sham = false) {
  Pool pools[MaxAgents][16];
  for (auto &r : rows) {
    auto [i,j,x,g] = r.trial;
    if (!r.own && x != g && r.msg.size() > 1 && r.msg.back() == 2)
      pools[i][x].add(r.msg);
  }
  DialogueProbe result;
  long index = 0;
  for (auto &r : rows) {
    if (r.own)
      continue;
    auto [i,j,x,g] = r.trial;
    long id = s.evalIndex(index / (s.c.states()*s.c.states()*s.c.n),x,g,i,index);
    index++;
    if (x == g)
      continue;
    Engine draw(s.key(same ? 44 : 43)+id);
    Simulation::Replay intervention{result.direction[i][j], [&](int state, Message &m) {
      if (!sham)
        pools[i][state].draw(m,same,draw,result.edits[i][j]);
    }};
    Message first = r.msg;
    intervention.later(x,first);
    auto stream = r.before;
    int y = s.branch(r.trial,0,first,{},false,nullptr,&stream,&intervention);
    check(first != r.msg || y == r.state);
  }
  for (int i = 0; i < s.c.n; ++i)
    for (int j = 0; j < s.c.n; ++j) {
      auto &v = result.direction[i][j];
      result.stats.n += v.n;
      result.stats.first += v.first;
      result.stats.last += v.last;
      result.stats.fast += v.fast;
      result.stats.time += v.time;
      auto &e = result.edits[i][j];
      result.changes.eligible += e.eligible;
      result.changes.changed += e.changed;
      result.changes.missing += e.missing;
      result.changes.noAlternative += e.noAlternative;
    }
  return result;
}
