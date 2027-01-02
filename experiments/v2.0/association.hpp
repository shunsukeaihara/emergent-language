#pragma once
#include "simulation.hpp"
#include <sstream>
namespace assoc {
using X = Vec<4>;
struct Options {
  int seed, pg, rule, reward, average, role, generator, solo, action, speech;
  double ts, ta;
  int stage=0, aux=0, separate=0;
  Config grid() const {
    Config c{"rnn", "independent", "none", 1, 3, 1, 0, seed, 16, 128};
    c.side = 4;
    c.trialStreams = c.balancedPartners = true;
    return c;
  }
  void validate() const {
    grid().validate();
    check(stage>=0 && stage<=3 && aux>=0 && aux<=2 && (!aux || solo)
          && (stage!=3 || aux==1) && (separate==0 || separate==1));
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
using Feature = Vec<9>;
struct DecisionLog {
  vector<Feature> features;
  vector<double> weights;
  size_t cursor = 0;
  double entropy = 0;
  long initial = 0, words = 0;
};
struct Turn {
  int start;
  string message, response;
};
struct Transcript {
  vector<Turn> turns;
  DecisionLog decisions[2];
  Stats6 stats[2]{};
  double temperature[2]{1,1};
  bool critic = false;
};
struct Step {
  X state, next[3];
  Vec<5> scores, delta;
  int pos;
};
struct Net {
  Params w;
  int gen;
  int stage = 0;
  // Predictor uses disjoint slots unused by the association network.
  static int pred(int k) {
    return k < 24 ? WH + k : k < 32 ? LH + k - 24 : O + k - 32;
  }
  X motorInput(int x, int g) const {
    X b = cell(H, coords(x)), f = cell(F, coords(x,g));
    for (int j=0;j<4;j++) b[j] *= 1+f[j];
    return b;
  }
  Vec<5> scores(X b) const {
    Vec<5> a{};
    for(int i=0;i<5;i++) {
      a[i]=w[W+20+i];
      for(int j=0;j<4;j++) a[i]+=w[W+4*i+j]*b[j];
    }
    return a;
  }
  template<size_t N> static array<double,N> probabilities(array<double,N> p) {
    double m=*max_element(p.begin(),p.end()), s=0;
    for(double &v:p) s+=(v=exp(v-m));
    for(double &v:p) v/=s;
    return p;
  }
  Vec<16> logits(X b) const {
    Vec<16> p{};
    for(int i=0;i<16;i++){
      p[i]=w[pred(64+i)];
      for(int j=0;j<4;j++) p[i]+=w[pred(4*i+j)]*b[j];
    }
    return p;
  }
  static double helmert(int i,int j) {
    return (i<=j ? 1 : i==j+1 ? -j-1 : 0)/sqrt((j+1.)*(j+2));
  }
  X encode(int x,int g) const {
    if(!stage) return cell(F,coords(x,g));
    X b=motorInput(x,g), z{};
    if(stage==1) return b;
    if(stage==2){
      auto a=scores(b);
      for(int j=0;j<4;j++)
        for(int i=0;i<5;i++) z[j]+=helmert(i,j)*a[i];
    } else {
      auto p=probabilities(logits(b));
      for(int i=0;i<16;i++){
        auto f=cell(F,coords(x,i));
        for(int j=0;j<4;j++) z[j]+=p[i]*f[j];
      }
    }
    return z;
  }
  void motorBack(Params &d,int x,int g,X db) const {
    X e=cell(H,coords(x)),f=cell(F,coords(x,g)),de{},df{};
    for(int j=0;j<4;j++){
      de[j]=db[j]*(1+f[j]);
      df[j]=db[j]*e[j];
    }
    back(d,H,coords(x),e,de);
    back(d,F,coords(x,g),f,df);
  }
  void predictBack(Params &d,int x,int g,X b,Vec<16> dl) const {
    X db{};
    for(int i=0;i<16;i++){
      d[pred(64+i)]+=dl[i];
      for(int j=0;j<4;j++){
        d[pred(4*i+j)]+=dl[i]*b[j];
        db[j]+=w[pred(4*i+j)]*dl[i];
      }
    }
    motorBack(d,x,g,db);
  }
  void encodeBack(Params &d,int x,int g,X z,X dz) const {
    if(!stage){back(d,F,coords(x,g),z,dz);return;}
    X b=motorInput(x,g),db{};
    if(stage==3){
      auto p=probabilities(logits(b));
      Vec<16> dl{};
      for(int i=0;i<16;i++){
        auto f=cell(F,coords(x,i));
        X df{};
        for(int j=0;j<4;j++){
          df[j]=p[i]*dz[j];
          dl[i]+=df[j]*(f[j]-z[j]);
        }
        back(d,F,coords(x,i),f,df);
      }
      predictBack(d,x,g,b,dl);
      return;
    }
    if(stage==1) db=dz;
    else for(int i=0;i<5;i++){
      double da=0;
      for(int j=0;j<4;j++) da+=helmert(i,j)*dz[j];
      d[W+20+i]+=da;
      for(int j=0;j<4;j++){
        d[W+4*i+j]+=da*b[j];
        db[j]+=w[W+4*i+j]*da;
      }
    }
    motorBack(d,x,g,db);
  }
  double auxiliary(Params &d,int mode,int x,int g,int y,X target) const {
    double loss=0;
    if(mode==1){
      auto b=motorInput(x,g);
      auto l=logits(b),p=probabilities(l);
      double top=*max_element(l.begin(),l.end()),sum=0;
      for(int i=0;i<16;i++){
        sum+=exp(l[i]-top);
        p[i]=(i==y)-p[i];
      }
      loss=top-l[y]+log(sum);
      predictBack(d,x,g,b,p);
    } else if(mode==2){
      auto f=cell(F,coords(x,g));
      for(int j=0;j<4;j++){
        target[j]-=f[j];
        loss+=.5*target[j]*target[j];
      }
      back(d,F,coords(x,g),f,target);
    }
    return loss;
  }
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
                  bool solo = false, Stats6 *stats = nullptr,
                  DecisionLog *logbook = nullptr) const {
    constexpr int end = speak ? 2 : 4;
    string &seq = speak ? m : a;
    X history[17];
    X latent = solo ? cell(F,coords(start,goal)) : speak != reconstruct ? encode(start,goal)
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
      }
      double factor = 1;
      if (logbook) {
        if (rng) {
          logbook->features.push_back({h[0], h[1], h[2], h[3],
                                       code[0], code[1], code[2], code[3], 1});
          for (double v : p)
            if (v > 0) logbook->entropy -= v * log(v);
          logbook->initial += speak && !n && chosen == end;
          logbook->words += speak && n && chosen == end;
        } else {
          factor = logbook->weights.at(logbook->cursor++);
        }
      }
      if (!rng) logp += factor * (raw - top - log(sum));
      if (stats) {
        stats->n++;
        stats->stop += chosen == end;
        stats->saturated += 1 / sum > .999;
        stats->confidence += 1 / sum;
        stats->peak = max(stats->peak, abs(top * tau));
      }
      if (d)
        for (int i = 0; i <= end; i++)
          t.delta[i] = ((chosen == i) - p[i]) / tau * factor;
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
    if (solo)
      back(*d, F, coords(start, goal), latent, dc);
    else if(speak != reconstruct)
      encodeBack(*d,start,goal,latent,dc);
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
  Params aux{};
  double loss=0, motorLoss=0;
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
  double groups[3][8]{}, extra=0;
  Run(Options options) : o(options) {
    Simulation sim(o.grid());
    for (int i = 0; i < 3; i++)
      pop[i] = {sim.agents[i].weights, o.generator,o.stage};
    if(o.aux==1) for(int i=0;i<3;i++){
      Stream rng{key(3,(1L<<44)-1-i)};
      for(int k=0;k<80;k++)
        pop[i].w[Net::pred(k)]=k<64 ? (2*rng.uniform()-1)*sqrt(.3) : 0;
    }
  }
  // High 16 bits select population, next two bits select purpose.
  uint64_t key(int purpose, long index) const {
    check(index >= 0 && index < (1LL << 44));
    return (uint64_t(o.seed) << 48) | (uint64_t(purpose) << 46) |
           (uint64_t(index) << 2);
  }
  int play(Trial trial, Random rng, Episode *e, ostream *out,
           bool solo = false, Transcript *record = nullptr,
           Net *agents = nullptr) {
    auto [i, j, x, g] = trial;
    if (!agents) agents = pop.data();
    Net &s = agents[i], &l = agents[solo ? i : j];
    bool backward = e && !(record && record->critic);
    int time = 0, reason = 0;
    if (solo)
      check(e);
    while (true) {
      string m, a;
      if (record) record->turns.push_back({x, {}, {}});
      if (!solo) {
        s.sequence<true>(x, g, m, a, time, &rng.symbols,
                         backward ? &e->speaker : nullptr,
                         record ? record->temperature[0] : e ? o.ts : 1, false, false,
                         record ? record->stats + 0 : e ? stats : nullptr,
                         record ? record->decisions + 0 : nullptr);
        if (record) record->turns.back().message = m;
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
                        backward ? &e->listener : nullptr,
                         record ? record->temperature[1] : e ? o.ta : 1, false, solo,
                         record ? record->stats + 1 : e ? stats + 1 : nullptr,
                         record ? record->decisions + 1 : nullptr);
        if (record) record->turns.back().response = a;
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
          e->motorLoss -= l.sequence<false>(start, x, m, a, dummy, nullptr, &e->motor, o.ta,
                            true, solo);
        if(solo && o.aux)
          e->loss=l.auxiliary(e->aux,o.aux,start,g,x,l.cell(F,coords(start,x)));
        if (!solo) {
          completed++;
          if (!record) heard[{j, start, m, x}]++;
          if (o.rule && o.role != 2)
            l.local(e->localL, o.rule, l.encode(start,x), l.read(m));
          if (o.rule && o.role != 1)
            s.local(e->localS, o.rule, s.encode(start,x), s.read(m));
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
    array<array<Params, 3>, 7> delta{};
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
          if(solo){
            auto &u=groups[!e.pairs?2:e.reward>0?0:1];
            u[0]++;u[1]+=e.loss;u[2]+=e.loss>0;u[3]+=norm(e.aux)/9600;
            u[4]+=e.motorLoss;u[5]+=norm(e.motor)/(o.action==3&&!o.separate?19200:9600);
            u[6]+=norm(e.listener)*abs(e.reward-b)/960;u[7]+=e.reward;
            add(delta[6][id],e.aux,1./9600);
          }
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
                  factor / (o.action == 3 && !o.separate ? 2 : 1));
            if (o.speech && !solo)
              add(delta[3][id], e.language, factor);
          }
        }
      }
    }
    for (int id = 0; id < 3; id++) {
      if(o.aux){
        extra+=norm(delta[6][id]);
        add(pop[id].w,delta[6][id],1);
      }
      for (int k = 0; k < 6; k++) {
        double size = norm(delta[k][id]);
        check(isfinite(size));
        updates[k] += size;
        add(pop[id].w, delta[k][id], 1);
      }
      check(isfinite(norm(pop[id].w)));
    }
  }
  void selfEval(long bank,ostream &out) {
    for(int i=0;i<3;i++) for(int x=0;x<16;x++) for(int g=0;g<16;g++){
      auto &net=pop[i];
      auto b=net.motorInput(x,g);
      out<<i<<" "<<x<<" "<<g;
      for(double v:Net::probabilities(net.scores(b))) out<<" "<<v;
      if(o.aux==1) for(double v:Net::probabilities(net.logits(b))) out<<" "<<v;
      for(int k=0;k<10;k++){
        Random rng(key(3,bank*8192+((k*16+x)*16+g)*3+i));
        string m,a;
        int t=0;
        net.sequence<false>(x,g,m,a,t,&rng.actions,nullptr,1,false,true);
        out<<" "<<a;
      }
      out<<"\n";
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
  bool extended=args.count("--stage");
  if(extended){
    o.stage=integer("stage");o.aux=integer("aux");o.separate=integer("separate");
  }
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
  if(extended) config<<" "<<o.stage<<" "<<o.aux<<" "<<o.separate;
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
    if(extended){
      cout<<"aux "<<run.extra/(3*(end-start))<<"\n";
      for(auto &u:run.groups){
        cout<<"self";
        for(double v:u) cout<<" "<<v;
        cout<<"\n";
      }
    }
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
    if(extended){
      ofstream solo(prefix+".self");
      solo<<setprecision(17)<<header(end)<<" "<<bank<<"\n";
      run.selfEval(bank,solo);
      solo.close();check(solo.good());
    }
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
