#pragma once
#include "model.hpp"
#include <functional>
using Message = Model::Message;
struct Trial {
  int i, j, x, g;
};
vector<Trial> schedule(Config c, int round) {
  vector<Trial> trials;
  if (c.balancedPartners) {
    // Every task uses a permutation without fixed points. Rotate the
    // permutation over a full cycle, then randomize task allocations again.
    int period = c.n - 1;
    uint64_t seed = uint64_t(c.seed) << 32;
    // Keep the original prefix. At 40k rounds pairing occupies [20000,40000).
    if (round >= 40000) {
      // Start a disjoint schedule block every 40k rounds, on a 32-round boundary.
      seed += 1000000000ULL + 200000ULL*(round/40000);
      round %= 40000;
    }
    Engine order(seed + round + (round >= 10000 ? 100000 : 0));
    Engine pairing(seed + 20000 + round / period);
    array<int,16> tasks, shifts;
    iota(tasks.begin(), tasks.end(), 0);
    for (int t = 0; t < 16; ++t)
      shifts[t] = t % period;
    shuffle(tasks.begin(), tasks.end(), order);
    shuffle(shifts.begin(), shifts.end(), pairing);
    // Two consecutive rounds have opposite partners for each coarse task.
    // Use each fine pair once in 16 rounds and invert its partner in the next 16.
    array<int,16> fine;
    if (c.side == 4) {
      iota(fine.begin(), fine.end(), 0);
      Engine locations(seed + 40000 + round/32);
      shuffle(fine.begin(), fine.end(), locations);
    }
    for (int t : tasks) {
      int step = 1 + (shifts[t] + round) % period;
      int x = t/4, g = t%4;
      if (c.side == 4) {
        int f = fine[2*((round/2)%8) + ((step-1) ^ ((round/16)%2))];
        x = c.expand(x, f/4);
        g = c.expand(g, f%4);
      }
      for (int i = 0; i < c.n; ++i)
        trials.push_back({i, (i + step) % c.n, x, g});
    }
    return trials;
  }
  for (int k = 0; k < c.dialogs + c.solo; k++) {
    int block = round * c.dialogs + k;
    Engine partners((uint64_t(c.seed) << 32) +
                    (c.trialStreams ? 30000 : 1000) + block / 2);
    array<int, 16> tasks;
    iota(tasks.begin(), tasks.end(), 0);
    shuffle(tasks.begin(), tasks.end(), partners);
    // Keep the original trial order, but sample partner directions from a
    // separate seed range even after thousands of rounds.
    array<int, 16> directions{};
    fill_n(directions.begin(), 8, 1);
    if (c.independentPartners && c.n == 3) {
      Engine pairing((uint64_t(c.seed) << 32) + 20000 + block / 2);
      shuffle(directions.begin(), directions.end(), pairing);
    }
    for (int t = 0; t < 16; t++)
      for (int i = 0; i < c.n; i++) {
        int shift = c.n == 2 ? 1 : 1 + (directions[t] ^ (block % 2));
        int j = k == c.dialogs ? i : (i + shift) % c.n;
        trials.push_back({i, j, tasks[t] / 4, tasks[t] % 4});
      }
  }
  Engine order((uint64_t(c.seed) << 32) + round);
  shuffle(trials.begin(), trials.end(), order);
  return trials;
}
double reward(int x, int g, long t) { return x == g ? pow(.99, t) : -1; }
struct Timing {
  long ns = 0, events = 0, units = 0;
  map<int, vector<long>> samples;
  void add(long elapsed, int len) {
    ns += elapsed;
    events++;
    units += len;
    samples[len].push_back(elapsed);
  }
};
long cpu() {
  timespec t;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return t.tv_sec * 1000000000L + t.tv_nsec;
}
struct Cuts {
  long message = 0, dialogue = 0;
  void speech(const Config &c, const Message &msg) {
    if (c.maxMessage && long(msg.size()) - 1 == c.maxMessage)
      message++;
    else
      dialogue++;
  }
};
struct Stats {
  Cuts cuts;
  long n = 0, first = 0, last = 0, fast = 0, time = 0, silent = 0, empty = 0,
       unchanged = 0, repeated = 0, lost = 0, turns = 0;
  long utterances = 0, recovered = 0, writes = 0;
  void write(ostream &o) const {
    o << n << ' ' << first << ' ' << last << ' ' << fast << ' ' << time << ' '
      << silent << ' ' << empty << ' ' << unchanged << ' ' << repeated << ' '
      << lost << ' ' << turns;
  }
};
struct Record {
  Z before, after;
  Message msg;
};
struct Distances {
  long n = 0;
  double sum = 0, baseline = 0;
  void add(const vector<Record> &data) {
    set<Message> unique;
    Z a{}, b{};
    double d = 0, va = 0, vb = 0;
    if (data.empty())
      return;
    for (auto &r : data) {
      unique.insert(r.msg);
      a = a + r.before;
      b = b + r.after;
    }
    a = (1. / data.size()) * a;
    b = (1. / data.size()) * b;
    for (auto &r : data) {
      auto norm = [](Z z) { return dot(z, z).x / 4; };
      d += norm(r.before - r.after);
      va += norm(r.before - a);
      vb += norm(r.after - b);
    }
    if (unique.size() < 2 || va < 1e-25 || vb < 1e-25)
      return;
    n += data.size();
    sum += d;
    baseline += va + vb + data.size() * dot(a - b, a - b).x / 4;
  }
};
struct Experience {
  Params grad{};
  double payoff;
};
// Normal evaluation only. Keep the pre-response streams for paired probes.
struct FirstResponse {
  Trial trial;
  int own;
  Message msg;
  int state; // -1 for an incomplete first message or response
  Random before;
};
// Completed words are indexed a,b,aa,ab,ba,bb (EOS is not a symbol).
int wordIndex(const Message &m) {
  check((m.size() == 2 || m.size() == 3) && m.back() == 2);
  return m.size() == 2 ? m[0] : 2 + 2*m[0] + m[1];
}
struct TrainingTask {
  long silent = 0, unfinished = 0, words[6]{}, writes = 0, ends[5]{};
  double payoff = 0;
};
struct TaskCounts {
  TrainingTask tasks[2][4][4]{};
  double gradSq[2]{}, updateSq[2]{};
};
struct Simulation {
  Config c;
  vector<Model> agents;
  // key() reads the bank when constructing the five streams below.
  uint64_t evaluationBank = 0;
  Random dialogue, solo, common, other, self;
  long total = 0, soloTime = 0, observations[MaxAgents]{}, choices[MaxAgents]{}, wins = 0,
       trials = 0;
  double returns = 0, gradSq = 0, updateSq = 0;
  Timing gen, read, action, update;
  Cuts cuts;
  Stats stats[2][2][MaxAgents][MaxAgents]{};
  vector<Record> records[MaxAgents][16];
  struct Contacts {
    long tasks[256]{}, received = 0;
  };
  Contacts contacts[MaxAgents][MaxAgents]{};
  Simulation(Config c)
      : c(c), dialogue(key(1)), solo(key(2)), common(key(3)), other(key(4)),
        self(key(5)) {
    Engine init(key(6));
    for (int i = 0; i < c.n; i++)
      agents.emplace_back(c, init);
  }
  uint64_t key(int k) const { return evaluationBank + (uint64_t(c.seed) << 32) + k * 1000000; }
  // Reserve four streams per trial. Trial indices are fixed by the schedule,
  // never by the number of symbols, actions or turns in earlier dialogues.
  Random fresh(int purpose, long index) const {
    // Extended training must stay clear of the probe keys at 40-44 million.
    if (purpose == 20 && index >= 10000L * 16 * MaxAgents) purpose = 100;
    return Random(key(purpose) + 4 * index);
  }
  // Fixed stride keeps a speaker's draws paired when other agents are added.
  long trialIndex(int round, int x, int g, int i, long fallback) const {
    return c.balancedPartners ? ((long(round) * 16 + 4*c.coarse(x) + c.coarse(g)) * MaxAgents + i)
                              : fallback;
  }
  long evalIndex(int k, int x, int g, int i, long index) const {
    if (c.side == 4)
      k += 10*(4*c.fine(x) + c.fine(g));
    return trialIndex(k,x,g,i,index);
  }
  void startEvaluation(long index) {
    if (c.trialStreams) {
      common = fresh(3, index);
      other = fresh(4, index);
      self = fresh(5, index);
    }
  }
  Message speak(int i, int x, int g, Random &r, Params *grad,
                Z *before = nullptr, long time = 0, bool requireStart = false) {
    long t = cpu();
    Model &m = agents[i];
    m.start(grad);
    V score;
    Z z = m.intent(x, g);
    if (before)
      *before = z;
    auto msg = m.say(x, z, r, score, time, requireStart);
    if (grad) {
      m.backward(score, *grad);
      gen.add(cpu() - t, msg.size() - 1);
      choices[i] += msg.size();
    }
    return msg;
  }
  int respond(int j, int x, const Message &msg, Random &r, int &writes,
              Params *grad, Z *after = nullptr, int goal = -1, long time = 0,
              ostream *trace = nullptr) {
    long t = cpu();
    Model &m = agents[j];
    m.start(grad);
    V score;
    Z z = goal < 0 ? m.listen(x, msg, r, score) : m.intent(x, goal);
    if (after)
      *after = z;
    if (grad && goal < 0) {
      read.add(cpu() - t, msg.size() - 1);
      t = cpu();
    }
    x = m.act(x, z, r, score, writes,
              goal < 0 ? c.remaining(time) : numeric_limits<long>::max(),
              trace);
    if (grad) {
      m.backward(score, *grad);
      action.add(cpu() - t, writes);
      choices[j] += writes + 1;
    }
    return x;
  }
  void train(int round, TaskCounts *counts = nullptr) {
    vector<Experience> batch[MaxAgents];
    for (auto [i, j, x, g] : schedule(c, round)) {
      Experience a{}, b{};
      TrainingTask *task = counts ? &counts->tasks[i][x][g] : nullptr;
      if (c.balancedPartners)
        contacts[i][j].tasks[c.states()*x+g]++;
      if (c.trialStreams)
        (i == j ? solo : dialogue) = fresh(i == j ? 24 : 20,
                                          trialIndex(round,x,g,i,trials));
      long time = 0;
      if (i == j) {
        int w = 0;
        x = respond(i, x, {}, solo, w, &a.grad, nullptr, g);
        time = w;
        soloTime += time;
      } else
        while (true) {
          auto msg = speak(i, x, g, dialogue, &a.grad, nullptr, time,
                           round < c.requireStartRounds);
          if (task) {
            if (msg.back() != 2)
              task->unfinished++;
            else if (msg.size() == 1)
              task->silent++;
            else
              task->words[wordIndex(msg)]++;
          }
          time += msg.size() - 1;
          if (msg.back() != 2) {
            cuts.speech(c, msg);
            x = -1;
            break;
          }
          if (msg.size() == 1)
            break;
          if (c.balancedPartners && time == long(msg.size())-1)
            contacts[i][j].received++;
          int w = 0;
          x = respond(j, x, msg, dialogue, w, &b.grad, nullptr, -1, time);
          time += w;
          if (task) {
            task->writes += w;
            task->ends[x+1]++; // -1 denotes an action overrun
          }
          if (x < 0) {
            cuts.dialogue++;
            break;
          }
          if (!c.reinstruct)
            break;
        }
      total += time;
      wins += x == g;
      trials++;
      a.payoff = b.payoff = reward(x, g, time);
      if (task)
        task->payoff += a.payoff;
      returns += a.payoff;
      batch[i].push_back(a);
      if (i != j)
        batch[j].push_back(b);
    }
    long t = cpu();
    for (int i = 0; i < c.n; i++) {
      double n = batch[i].size(), sum = 0;
      observations[i] += n;
      for (auto &e : batch[i])
        sum += e.payoff;
      Params gradient{};
      for (auto &e : batch[i]) {
        double factor = (e.payoff - (sum - e.payoff) / (n - 1)) / n;
        for (int k = 0; k < Size; k++)
          gradient[k] += factor * e.grad[k];
      }
      for (int k = 0; k < Size; k++) {
        double &v = agents[i].weights[k];
        double old = v;
        v += gradient[k] / 60;
        check(isfinite(v));
        gradSq += gradient[k] * gradient[k];
        updateSq += (v - old) * (v - old);
        if (counts) {
          counts->gradSq[i] += gradient[k] * gradient[k];
          counts->updateSq[i] += (v - old) * (v - old);
        }
      }
    }
    update.add(cpu() - t, c.n);
  }
  // Replay a branch on a copied stream, keeping its counters separate.
  struct Replay {
    Stats &stats;
    function<void(int, Message &)> later;
  };
  int branch(Trial trial, int own, Message msg, Z before, bool log,
              ostream *trace = nullptr, Random *paired = nullptr,
              Replay *replay = nullptr) {
    auto [i, j, x, g] = trial;
    Random &r = paired ? *paired : (own ? self : other);
    Stats scratch;
    Stats &s = replay ? replay->stats : (paired ? scratch : stats[x == g][own][i][j]);
    int firstState = -1;
    s.n++;
    s.silent += msg.size() == 1 && msg.back() == 2;
    long time = 0;
    Message prev;
    while (true) {
      if (trace) {
        *trace << " ";
        for (size_t k = 0; k + 1 < msg.size(); k++)
          *trace << char('a' + msg[k]);
        if (msg.back() != 2)
          *trace << "!" << char('a' + msg.back());
        else
          *trace << (msg.size() == 1 ? "." : ":");
      }
      // An injected word may exceed the budget even if generation finished.
      if (long(msg.size()) - 1 > c.remaining(time)) {
        s.cuts.dialogue++;
        s.time += c.maxTime;
        return firstState;
      }
      time += msg.size() - 1;
      if (msg.back() != 2) {
        s.cuts.speech(c, msg);
        s.time += time;
        return firstState;
      }
      if (msg.size() == 1)
        break;
      s.utterances++;
      int w = 0;
      Z after;
      int y =
          respond(own ? i : j, x, msg, r, w, nullptr, &after, -1, time, trace);
      time += w;
      s.writes += w;
      if (y < 0) {
        s.cuts.dialogue++;
        s.time += time;
        return firstState;
      }
      if (prev.empty()) {
        firstState = y;
        s.first += y == g;
        if (own && log && x != g)
          records[i][x].push_back({before, after, msg});
      }
      s.turns++;
      s.empty += !w;
      s.unchanged += x == y;
      s.repeated += msg == prev;
      s.lost += x == g && y != g;
      x = y;
      prev = move(msg);
      if (!c.reinstruct)
        break;
      msg = speak(i, x, g, r, nullptr, nullptr, time);
      if (replay && msg.size() > 1 && msg.back() == 2)
        replay->later(x, msg);
    }
    if (prev.empty()) {
      firstState = x;
      s.first += x == g;
    }
    s.time += time;
    s.last += x == g;
    s.recovered += x == g && firstState != g;
    s.fast += x == g && time <= 6;
    return firstState;
  }
  Stats aggregate(int own) const {
    Stats a;
    for (auto &row : stats[0][own])
      for (auto &s : row) {
        a.n += s.n;
        a.first += s.first;
        a.last += s.last;
        a.fast += s.fast;
        a.time += s.time;
      }
    return a;
  }
  bool evaluate(int repeats = 160, bool log = true, bool early = true,
                ostream *trace = nullptr,
                function<void(int, Trial, const Message &)> beforeTrial = {},
                vector<FirstResponse> *responses = nullptr,
                bool requireStart = false) {
    long index = 0;
    for (int k = 0; k < repeats; k++) {
      for (int x = 0; x < c.states(); x++)
        for (int g = 0; g < c.states(); g++)
          for (int i = 0; i < c.n; i++) {
            int j = (i + 1 + k % (c.n - 1)) % c.n;
            long trial = evalIndex(k,x,g,i,index++);
            startEvaluation(trial);
            Z before;
            auto msg = speak(i, x, g, common, nullptr, &before);
            // Couple the two evaluations exactly on all non-silent paths.
            // On silence a separate stream samples the conditional policy.
            if (requireStart && msg == Message{2}) {
              Random extra = fresh(14, trial);
              msg = speak(i, x, g, extra, nullptr, &before, 0, true);
            }
            if (beforeTrial)
              beforeTrial(k, {i, j, x, g}, msg);
            // Replay self using the other branch's pre-trial streams. Its
            // draws and statistics never enter the original evaluation.
            Random paired = other;
            for (int mode = 0; mode < (trace ? 3 : 2); mode++) {
              if (trace)
                *trace << "trace " << k << " " << x << " " << g << " " << i
                       << " " << j << " " << mode;
              Random pre = mode ? self : other;
              int y = branch({i, j, x, g}, mode != 0, msg, before, log && mode != 2,
                             trace, mode == 2 ? &paired : nullptr);
              if (responses && mode < 2)
                responses->push_back({{i, j, x, g}, mode, msg, y, pre});
              if (trace)
                *trace << '\n';
            }
          }
      for (int own : {0, 1}) {
        auto s = aggregate(own);
        if (early && s.n - s.fast > 12 * c.n * repeats / 10)
          return false;
      }
    }
    for (int own : {0, 1}) {
      auto s = aggregate(own);
      if (!s.last || s.time > 4 * s.last)
        return false;
    }
    return true;
  }
};
