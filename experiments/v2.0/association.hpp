#pragma once
#include "simulation.hpp"
#include <sstream>
namespace assoc {
using X = Vec<4>;
struct Options {
  int seed, pg, rule, reward, average, role, generator, solo, action, speech;
  double ts, ta;
  Config grid() const {
    Config c{"rnn", "independent", "none", 1, 3, 1, 0, seed, 16, 128};
    c.side = 4;
    c.trialStreams = c.balancedPartners = true;
    return c;
  }
  void validate() const {
    grid().validate();
    check(seed < 65536 && pg >= 0 && pg <= 2 && generator >= 1 &&
          generator <= 3 && role >= 1 && role <= 3);
    if (pg == 1)
      check(!rule && !reward && !average && role == 1);
    else
      check(rule >= 1 && rule <= 4 && reward >= 1 && reward <= 6 &&
            (average == 1 || average == 2));
    check((solo == 0 || solo == 1) && (speech == 0 || speech == 1) &&
          action >= 0 && action <= 3 && (solo || action == 0 || action == 2));
    for (double t : {ts, ta})
      check(t == .5 || t == 1 || t == 2);
  }
};
X coords(int x, int y = 0) {
  return {(2 * (x / 4) - 3) / 3., (2 * (x % 4) - 3) / 3.,
          (2 * (y / 4) - 3) / 3., (2 * (y % 4) - 3) / 3.};
}
template <size_t N> void centerScores(array<double, N> &v) {
  double a = accumulate(v.begin(), v.end(), 0.) / N;
  for (double &u : v)
    u -= a;
}
struct Stats6 {
  long n = 0, stop = 0, saturated = 0;
  double peak = 0, confidence = 0;
};
struct Step {
  X state, next[3];
  Vec<5> scores, delta;
  int pos;
};
struct Net {
  Params w;
  int gen;
  // B is the unused 4x4 energy matrix. W is still the five-action readout.
  X link(X a, bool transpose) const {
    X b{};
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++)
        b[transpose ? j : i] += w[B + i * 4 + j] * a[transpose ? i : j];
    return b;
  }
  // F, E and the three recurrent cells use the existing Glorot layout.
  X cell(int k, X v, int s = 0, int x = 0) const {
    X out;
    auto p = coords(x);
    for (int i = 0; i < 4; i++) {
      double t = w[k + (k == H ? 8 : k == F ? 16 : k == Q ? 40 : 28) + i];
      int n = k == H ? 2 : 4;
      for (int j = 0; j < n; j++)
        t += v[j] * w[k + i * n + j];
      if (k == Q)
        t += p[0] * w[k + 16 + i * 2] + p[1] * w[k + 17 + i * 2] +
             w[k + 24 + 4 * i + s];
      if (k == R || k == LR)
        t += w[k + 16 + 3 * i + s];
      out[i] = tanh(t);
    }
    return out;
  }
  X back(Params &d, int k, X v, X out, X grad, int s = 0, int x = 0) const {
    X dv{};
    auto p = coords(x);
    for (int i = 0; i < 4; i++) {
      double t = grad[i] * (1 - out[i] * out[i]);
      d[k + (k == H ? 8 : k == F ? 16 : k == Q ? 40 : 28) + i] += t;
      int n = k == H ? 2 : 4;
      for (int j = 0; j < n; j++) {
        d[k + i * n + j] += t * v[j];
        dv[j] += t * w[k + i * n + j];
      }
      if (k == Q) {
        for (int j = 0; j < 2; j++)
          d[k + 16 + i * 2 + j] += t * p[j];
        d[k + 24 + i * 4 + s] += t;
      }
      if (k == R || k == LR)
        d[k + 16 + i * 3 + s] += t;
    }
    return dv;
  }
  X read(const string &m, X *states = nullptr) const {
    X h{};
    int i = 0;
    for (char ch : m) {
      if (states)
        states[i++] = h;
      h = cell(LR, h, ch - '0');
    }
    return h;
  }
  // Each call models one decision sequence. A null RNG replays the fixed
  // choices.
  template <bool speak>
  double sequence(int start, int goal, string &m, string &a, int &time,
                  Stream *rng, Params *d, double tau, bool reconstruct = false,
                  bool solo = false, Stats6 *stats = nullptr) const {
    constexpr int end = speak ? 2 : 4;
    string &seq = speak ? m : a;
    X history[17];
    X latent = (solo || speak != reconstruct) ? cell(F, coords(start, goal))
                                              : read(m, history);
    X code = solo || reconstruct ? latent : link(latent, speak);
    bool candidate = speak && gen == 3;
    int k = speak ? (gen == 1 ? R : LR) : Q;
    X h = cell(H, coords(start)), prefix{};
    Step steps[speak ? 17 : 129];
    double logp = 0;
    int x = start, n = 0;
    while (true) {
      Step &t = steps[n];
      t.pos = x;
      t.state = h;
      for (int i = 0; i < 5; i++) {
        double u = w[W + 20 + i];
        for (int j = 0; j < 4; j++)
          u += w[W + i * 4 + j] * h[j] * (candidate ? 1 : 1 + code[j]);
        t.scores[i] = u;
      }
      if (speak)
        centerScores(t.scores);
      array<double, end + 1> p;
      for (int i = 0; i <= end; i++) {
        double u = t.scores[i];
        if (speak) {
          u = w[D + 15 + i];
          for (int j = 0; j < 5; j++)
            u += w[D + 5 * i + j] * t.scores[j];
          if (candidate) {
            t.next[i] = cell(LR, prefix, i);
            for (int j = 0; j < 4; j++)
              u += code[j] * t.next[i][j];
          }
        }
        p[i] = u / tau;
      }
      double top = *max_element(p.begin(), p.end()), sum = 0;
      int chosen = rng ? 0 : seq.at(n) - '0';
      double raw = p[chosen];
      for (double &v : p)
        sum += (v = exp(v - top));
      for (double &v : p)
        v /= sum;
      if (rng) {
        chosen = sample(p, *rng);
        seq += char('0' + chosen);
      } else
        logp += raw - top - log(sum);
      if (stats) {
        stats->n++;
        stats->stop += chosen == end;
        stats->saturated += 1 / sum > .999;
        stats->confidence += 1 / sum;
        stats->peak = max(stats->peak, abs(top * tau));
      }
      if (d)
        for (int i = 0; i <= end; i++)
          t.delta[i] = ((chosen == i) - p[i]) / tau;
      n++;
      if (chosen == end || time == 128 || (speak && n > 16))
        break;
      time++;
      if (!rng && n == int(seq.size()))
        break;
      if (!speak)
        x = ConfigMove(x, chosen);
      if (candidate)
        prefix = t.next[chosen];
      h = cell(k, h, chosen, x);
    }
    if (!d)
      return logp;
    X dh{}, dc{}, dp{};
    for (int l = n - 1; l >= 0; l--) {
      Step &t = steps[l];
      Vec<5> dq{};
      if (speak) {
        X prev{};
        for (int i = 0; i < 3; i++) {
          double v = t.delta[i];
          (*d)[D + 15 + i] += v;
          for (int j = 0; j < 5; j++) {
            (*d)[D + 5 * i + j] += v * t.scores[j];
            dq[j] += v * w[D + 5 * i + j];
          }
          if (candidate) {
            X derivative{};
            for (int j = 0; j < 4; j++) {
              dc[j] += v * t.next[i][j];
              derivative[j] = v * code[j] + (i == seq[l] - '0' ? dp[j] : 0);
            }
            X b = back(*d, LR, l ? steps[l - 1].next[seq[l - 1] - '0'] : X{},
                       t.next[i], derivative, i);
            for (int j = 0; j < 4; j++)
              prev[j] += b[j];
          }
        }
        dp = prev;
        centerScores(dq);
      } else
        dq = t.delta;
      for (int i = 0; i < 5; i++) {
        (*d)[W + 20 + i] += dq[i];
        for (int j = 0; j < 4; j++) {
          double scale = candidate ? 1 : 1 + code[j];
          (*d)[W + 4 * i + j] += dq[i] * t.state[j] * scale;
          dh[j] += dq[i] * w[W + i * 4 + j] * scale;
          if (!candidate)
            dc[j] += dq[i] * w[W + i * 4 + j] * t.state[j];
        }
      }
      if (l)
        dh = back(*d, k, steps[l - 1].state, t.state, dh, seq[l - 1] - '0',
                  t.pos);
    }
    back(*d, H, coords(start), steps[0].state, dh);
    if (!solo && !reconstruct) {
      for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
          (*d)[B + 4 * i + j] += speak ? latent[i] * dc[j] : dc[i] * latent[j];
      dc = link(dc, !speak);
    }
    if (solo || speak != reconstruct)
      back(*d, F, coords(start, goal), latent, dc);
    else
      for (int i = int(m.size()) - 1; i >= 0; i--) {
        dc = back(*d, LR, history[i], latent, dc, m[i] - '0');
        latent = history[i];
      }
    return logp;
  }
  static int ConfigMove(int x, int a) {
    Config c{};
    c.side = 4;
    return c.moveCell(x, a);
  }
  void local(Params &d, int rule, X z, X h) const {
    X a = link(h, false), b = link(z, true);
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++) {
        double l = (z[i] - a[i]) * h[j], r = z[i] * (h[j] - b[j]);
        d[B + 4 * i + j] += rule == 1   ? z[i] * h[j]
                            : rule == 2 ? l
                            : rule == 3 ? r
                                        : (l + r) / 2;
      }
  }
};
double coefficient(int k, double r, double baseline) {
  double s = r > 0;
  return array<double, 7>{0, 1, s, 2 * s - 1, r, s * r, r - baseline}[k];
}
double norm(const Params &d) {
  return sqrt(inner_product(d.begin(), d.end(), d.begin(), 0.));
}
void add(Params &dest, const Params &src, double scale, bool block = false) {
  for (int i = 0; i < Size; i++)
    if (!block || i < B || i >= B + 16)
      dest[i] += scale * src[i];
}
struct Episode {
  Params speaker{}, listener{}, localS{}, localL{}, motor{}, language{};
  int pairs = 0;
  double reward;
};
using Population = array<Net, 3>;
struct Run {
  Options o;
  Population pop;
  map<tuple<int, int, string, int>, long> heard;
  Stats6 stats[2]{};
  long successes = 0, completed = 0;
  double updates[6]{};
  Run(Options options) : o(options) {
    Simulation sim(o.grid());
    for (int i = 0; i < 3; i++)
      pop[i] = {sim.agents[i].weights, o.generator};
  }
  // High 16 bits select population, next two bits select purpose.
  uint64_t key(int purpose, long index) const {
    check(index >= 0 && index < (1LL << 44));
    return (uint64_t(o.seed) << 48) | (uint64_t(purpose) << 46) |
           (uint64_t(index) << 2);
  }
  int play(Trial trial, Random rng, Episode *e, ostream *out,
           bool solo = false) {
    auto [i, j, x, g] = trial;
    Net &s = pop[i], &l = pop[solo ? i : j];
    int time = 0, reason = 0;
    if (solo)
      check(e);
    while (true) {
      string m, a;
      if (!solo) {
        s.sequence<true>(x, g, m, a, time, &rng.symbols,
                         e ? &e->speaker : nullptr, e ? o.ts : 1, false, false,
                         e ? stats : nullptr);
        if (out)
          *out << " " << m;
        if (m == "2")
          break;
        if (m.back() != '2') {
          reason = m.size() == 17 ? 1 : 2;
          break;
        }
      }
      l.sequence<false>(x, solo ? g : 0, m, a, time, &rng.actions,
                        e ? &e->listener : nullptr, e ? o.ta : 1, false, solo,
                        e ? stats + 1 : nullptr);
      if (out)
        *out << ":" << a;
      int start = x;
      for (size_t k = 0; k + 1 < a.size(); k++) {
        x = Net::ConfigMove(x, a[k] - '0');
        if (out)
          *out << "," << x;
      }
      if (a.back() != '4') {
        reason = 3;
        break;
      }
      if (out)
        *out << ";" << x << "," << time;
      if (e) {
        e->pairs++;
        int dummy = 0;
        if (solo ? o.action % 2 : o.action >= 2)
          l.sequence<false>(start, x, m, a, dummy, nullptr, &e->motor, o.ta,
                            true, solo);
        if (!solo) {
          completed++;
          heard[{j, start, m, x}]++;
          if (o.rule && o.role != 2)
            l.local(e->localL, o.rule, l.cell(F, coords(start, x)), l.read(m));
          if (o.rule && o.role != 1)
            s.local(e->localS, o.rule, s.cell(F, coords(start, x)), s.read(m));
          dummy = 0;
          if (o.speech)
            l.sequence<true>(start, x, m, a, dummy, nullptr, &e->language, o.ts,
                             true);
        }
      }
      if (solo)
        break;
    }
    bool ok = !reason && x == g;
    double r = ok ? pow(.99, time) : -1;
    if (e) {
      e->reward = r;
      successes += ok && !solo;
    }
    if (out)
      *out << " | " << time << " " << reason << " " << ok << " " << r << "\n";
    return reason * 2 + ok;
  }
  void round(int round) {
    auto tasks = schedule(o.grid(), round);
    array<array<Params, 3>, 6> delta{};
    for (int solo = 0; solo <= o.solo; solo++) {
      vector<Episode> batch(48);
      double total[3]{};
      for (int t = 0; t < 48; t++) {
        auto tr = tasks[t];
        auto &e = batch[t];
        play(tr, Random(key(solo, long(round) * 48 + t)), &e, nullptr, solo);
        total[tr.i] += e.reward;
        if (!solo)
          total[tr.j] += e.reward;
      }
      for (int t = 0; t < 48; t++) {
        auto [i, j, x, g] = tasks[t];
        auto &e = batch[t];
        for (int id : {i, j}) {
          if (solo && id != i)
            continue;
          int count = solo ? 16 : 32;
          double b = (total[id] - e.reward) / (count - 1);
          bool listener = solo || id == j;
          add(delta[solo ? 4 : 0][id], listener ? e.listener : e.speaker,
              (e.reward - b) / (60 * count), o.pg == 0);
          if (!e.pairs)
            continue;
          if (!solo && o.rule && (o.role == 3 || o.role == (listener ? 1 : 2)))
            add(delta[1][id], listener ? e.localL : e.localS,
                coefficient(o.reward, e.reward, b) /
                    (600 * (o.role == 3 ? 32 : 16) *
                     (o.average == 2 ? e.pairs : 1)));
          if (listener) {
            double factor = 1. / (600 * 16 * e.pairs);
            if (o.action)
              add(delta[solo ? 5 : 2][id], e.motor,
                  factor / (o.action == 3 ? 2 : 1));
            if (o.speech && !solo)
              add(delta[3][id], e.language, factor);
          }
        }
      }
    }
    for (int id = 0; id < 3; id++) {
      for (int k = 0; k < 6; k++) {
        double size = norm(delta[k][id]);
        check(isfinite(size));
        updates[k] += size;
        add(pop[id].w, delta[k][id], 1);
      }
      check(isfinite(norm(pop[id].w)));
    }
  }
  void evaluate(long bank, ostream *out) {
    check(bank > 0 && bank < (1L << 30));
    long counts[3][3][2][8]{};
    for (int k = 0; k < 10; k++)
      for (int x = 0; x < 16; x++)
        for (int g = 0; g < 16; g++)
          for (int i = 0; i < 3; i++) {
            int j = (i + 1 + k % 2) % 3;
            if (out)
              *out << i << " " << j << " " << x << " " << g << " " << k;
            int code = play(
                {i, j, x, g},
                Random(key(2, bank * 8192 + ((k * 16 + x) * 16 + g) * 3 + i)),
                nullptr, out);
            counts[i][j][x == g][code]++;
          }
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        if (i != j)
          for (int a : {0, 1}) {
            cout << "eval " << i << " " << j << " " << a;
            for (long n : counts[i][j][a])
              cout << " " << n;
            cout << "\n";
          }
  }
};
#include "association_tests.hpp"
int main6(int argc, char **argv) {
  if (argc == 3 && string(argv[2]) == "test") {
    tests6();
    return 0;
  }
  map<string, string> args;
  for (int i = 2; i < argc; i += 2) {
    check(i + 1 < argc && args.emplace(argv[i], argv[i + 1]).second);
  }
  auto get = [&](string name) {
    auto v = args.at("--" + name);
    args.erase("--" + name);
    return v;
  };
  auto integer = [&](string name) { return number(get(name)); };
  auto temp = [&](string name) {
    string v = get(name);
    check(v == "0.5" || v == "1" || v == "2");
    return stod(v);
  };
  Options o{integer("seed"),      integer("pg"),        integer("rule"),
            integer("reward"),    integer("aggregate"), integer("role"),
            integer("generator"), integer("solo"),      integer("motor"),
            integer("speech"),    temp("ts"),           temp("ta")};
  o.validate();
  int start = integer("start"), end = integer("end"), bank = integer("bank");
  string prefix = get("output"), resume = get("resume");
  int trace = integer("trace");
  check(args.empty() && start >= 0 && start <= end && end < 600000000 &&
        bank >= 0 && (trace == 0 || trace == 1) && (!trace || bank));
  ostringstream config;
  config << "association-v1 " << o.seed << " " << o.pg << " " << o.rule << " "
         << o.reward << " " << o.average << " " << o.role << " " << o.generator
         << " " << o.solo << " " << o.action << " " << o.speech << " " << o.ts
         << " " << o.ta;
  auto header = [&](int r) { return config.str() + " " + to_string(r); };
  Run run(o);
  if (start) {
    ifstream input(resume, ios::binary);
    string h;
    getline(input, h);
    check(h == header(start));
    for (auto &n : run.pop) {
      input.read((char *)&n.w, sizeof(Params));
      check(input.good() && isfinite(norm(n.w)));
    }
    check(input.peek() == EOF);
  } else
    check(resume == "-");
  cout << setprecision(17) << header(end) << " " << bank << "\n";
  for (int r = start; r < end; r++)
    run.round(r);
  if (end > start) {
    ofstream save(prefix + ".bin", ios::binary);
    save << header(end) << "\n";
    for (auto &n : run.pop)
      save.write((char *)&n.w, sizeof(Params));
    save.close();
    check(save.good());
    ofstream file(prefix + ".heard");
    long total = 0;
    for (auto &[key, n] : run.heard) {
      auto [j, x, m, y] = key;
      file << j << " " << x << " " << m << " " << y << " " << n << "\n";
      total += n;
    }
    file.close();
    check(file.good() && total == run.completed);
    cout << "train " << run.successes << " " << total;
    for (double v : run.updates)
      cout << " " << v / (3 * (end - start));
    cout << "\n";
    for (auto s : run.stats)
      cout << "choices " << s.n << " " << s.stop << " " << s.saturated << " "
           << s.peak << " " << s.confidence / max(1L, s.n) << "\n";
    for (auto &n : run.pop)
      cout << "norm " << norm(n.w) << " "
           << sqrt(inner_product(n.w.begin() + B, n.w.begin() + B + 16,
                                 n.w.begin() + B, 0.))
           << "\n";
  }
  ofstream file;
  if (trace) {
    file.open(prefix + ".trace");
    file << setprecision(17) << header(end) << " " << bank << "\n";
  }
  if (bank)
    run.evaluate(bank, trace ? &file : nullptr);
  if (trace) {
    file.close();
    check(file.good());
  }
  cout << "done " << double(clock()) / CLOCKS_PER_SEC << "\n";
  return 0;
}
} // namespace assoc
