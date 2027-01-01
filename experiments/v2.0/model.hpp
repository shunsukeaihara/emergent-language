#pragma once
#include "math.hpp"
constexpr int MaxAgents = 9;
struct Config {
  string gen, reader, transform;
  int shared, n, dialogs, solo, seed;
  int maxMessage = 0, maxTime = 0;
  bool independentPartners = false;
  bool reinstruct = true, trialStreams = false;
  int requireStartRounds = 0;
  bool balancedPartners = false;
  int side = 2;
  int states() const { return side * side; }
  int coarse(int x) const { return side == 2 ? x : 2*(x/8) + (x%4)/2; }
  int fine(int x) const { return 2*((x/4)%2) + x%2; }
  int expand(int x, int f) const { return 8*(x/2) + 2*(x%2) + 4*(f/2) + f%2; }
  int moveCell(int x, int a) const {
    int stride = a < 2 ? side : 1;
    int v = x / stride % side;
    return x + stride * (clamp(v + (a%2 ? 1 : -1), 0, side-1) - v);
  }
  bool limited() const { return maxMessage || maxTime; }
  long remaining(long time) const {
    return maxTime ? maxTime - time : numeric_limits<long>::max();
  }
  void validate() const {
    check(side == 2 || (side == 4 && balancedPartners && n == 3));
    check(maxMessage >= 0 && maxTime >= 0);
    bool independent = reader == "independent";
    if (balancedPartners)
      check(n >= 2 && n <= MaxAgents && 16 % (n - 1) == 0 &&
            dialogs == 1 && !solo && trialStreams && !independentPartners);
    else
      check(n == 2 || n == 3);
    check((shared == 0 || shared == 1) &&
          (dialogs == 1 || dialogs == 2) &&
          (solo == 0 || (solo == 1 && dialogs == 1)) && seed >= 0);
    if (gen == "flow")
      check((reader == "inverse" || independent) &&
            (transform == "fixed" || transform == "multi" ||
             transform == "rotate"));
    else
      check(transform == "none" &&
            ((gen == "rnn" && (independent || reader == "map" ||
                               reader == "once" || reader == "posterior")) ||
             (gen == "energy" && (independent || reader == "mean" ||
                                  reader == "sample" || reader == "coupled"))));
  }
};
struct Random {
  Stream symbols, actions, internal, decision;
  Random(uint64_t seed)
      : symbols{seed}, actions{seed + 1}, internal{seed + 2},
        decision{seed + 3} {}
};
struct Cost {
  long candidates = 0, tokens = 0, iterations = 0, proposals = 0,
       posteriors = 0;
};
enum Offset {
  F = 0,
  H = 20,
  R = 32,
  Q = 64,
  W = 108,
  D = 133,
  WH = 151,
  B = 176,
  LH = 192,
  LR = 204,
  O = 236,
  Size = 284
};
using Params = array<double, Size>;
struct Model {
  Arr<2> bits(int x) const {
    auto coord = [&](int v) { return (2.0*v - (cfg.side-1))/(cfg.side-1); };
    return {coord(x/cfg.side), coord(x%cfg.side)};
  }
  Config cfg;
  Params weights{};
  Arr<Size> w;
  Cost cost;
  int count() const {
    return WH + 25 * !cfg.shared + 16 * (cfg.reader == "coupled") +
           44 * (cfg.reader == "independent") +
           48 * (cfg.transform == "rotate");
  }
  Model(Config c, Engine &r) : cfg(c) {
    auto init = [&](int off, int rows, int cols) {
      double lim = sqrt(6. / (rows + cols));
      uniform_real_distribution<double> u(-lim, lim);
      for (int i = 0; i < rows * cols; i++)
        weights[off + i] = u(r);
    };
    init(F, 4, 4);
    init(H, 4, 2);
    for (int k : {R, LR}) {
      init(k, 4, 4);
      init(k + 16, 4, 3);
    }
    init(Q, 4, 4);
    init(Q + 16, 4, 2);
    init(Q + 24, 4, 4);
    init(W, 5, 4);
    init(D, 3, 5);
    copy_n(weights.begin() + W, 25, weights.begin() + WH);
    init(B, 4, 4);
    init(LH, 4, 2);
    for (int i = 0; i < 3; i++)
      init(O + 16 * i, 4, 4);
  }
  void start(bool train) {
    recording = train;
    tape.clear();
    if (train)
      tape.push_back({});
    for (int i = 0; i < Size; i++)
      w[i] = node(weights[i]);
  }
  void backward(V score, Params &grad) {
    if (!recording)
      return;
    tape[score.id].grad = 1;
    for (int i = int(tape.size()) - 1; i > Size; i--) {
      auto &n = tape[i];
      tape[n.a].grad += n.grad * n.da;
      tape[n.b].grad += n.grad * n.db;
    }
    for (int i = 0; i < Size; i++)
      grad[i] += tape[i + 1].grad;
    recording = false;
  }
  M matrix(int k) {
    M a;
    for (auto &row : a)
      for (auto &v : row)
        v = w[k++];
    return a;
  }
  template <size_t N, size_t K> Arr<N> linear(int off, Arr<K> x, int bias) {
    Arr<N> y;
    for (size_t i = 0; i < N; i++) {
      y[i] = bias < 0 ? V() : w[bias + i];
      for (auto v : x)
        y[i] = y[i] + w[off++] * v;
    }
    return y;
  }
  Z activate(Z a) {
    return {squash(a[0]), squash(a[1]), squash(a[2]), squash(a[3])};
  }
  Z intent(int x, int g) {
    return activate(linear<4>(
        F, Z{bits(x)[0], bits(x)[1], bits(g)[0], bits(g)[1]}, F + 16));
  }
  Z env(int x, int k = H) { return activate(linear<4>(k, bits(x), k + 8)); }
  Z step(Z h, int c, int k = R) {
    Z y = linear<4>(k, h, k + 28);
    for (int i = 0; i < 4; i++)
      y[i] = y[i] + w[k + 16 + 3 * i + c];
    return activate(y);
  }
  Arr<5> preference(Z h, Z z, bool speech = false) {
    for (int i = 0; i < 4; i++)
      h[i] = h[i] * (1 + z[i]);
    int k = speech && !cfg.shared ? WH : W;
    return linear<5>(k, h, k + 20);
  }
  Arr<3> logits(Z h, Z z) {
    auto a = preference(h, z, true);
    V avg;
    for (auto v : a)
      avg = avg + v / 5;
    for (auto &v : a)
      v = v - avg;
    return linear<3>(D, a, D + 15);
  }
  int act(int x, Z z, Random &r, V &score, int &writes,
          long remaining = numeric_limits<long>::max(),
          ostream *trace = nullptr, int fixedObservation = -1) {
    Z h = env(fixedObservation < 0 ? x : fixedObservation);
    while (true) {
      int a = choose(probs(preference(h, z)), r.actions, score);
      if (a == 4)
        return x;
      if (trace)
        *trace << a;
      if (writes == remaining)
        return -1; // Chosen but never executed.
      x = cfg.moveCell(x, a);
      writes++;
      h = linear<4>(Q, h, Q + 40) + linear<4>(Q + 16, bits(fixedObservation < 0 ? x : fixedObservation), -1);
      for (int i = 0; i < 4; i++)
        h[i] = h[i] + w[Q + 24 + 4 * i + a];
      h = activate(h);
    }
  }
  struct Flow {
    Z v;
    Arr<3> a, b, p;
    Flow(Model &m, Z h, Z direction, Z z) {
      V norm = dot(direction, direction);
      if (norm.x > 0)
        v = (1 / root(norm)) * direction;
      a = probs(m.logits(h, (-1) * v));
      b = probs(m.logits(h, v));
      V t = dot(v, z);
      for (int i = 0; i < 3; i++)
        p[i] = cdf(0 - t) * a[i] + cdf(t) * b[i];
    }
    Z apply(Z z, int c, bool inverse) {
      // Work in the smaller normal tail to avoid subtracting from one.
      V t = dot(v, z);
      double sign = t.x > 0 ? -1 : 1;
      V u = cdf(sign * t), l = sign > 0 ? a[c] : b[c],
        r = sign > 0 ? b[c] : a[c];
      V y = inverse ? (l + r) * u / (l + root((1 - u) * l * l + u * r * r))
                    : u * (2 * l + (r - l) * u) / (l + r);
      return z + (sign * quantile(y) - t) * v;
    }
  };
  using Message = vector<int>;
  // Mask only the initial EOS in the speaker. The MAP likelihood stays ternary.
  Arr<2> startProbabilities(Z h, Z z) {
    auto a = logits(h, z);
    return probs(Arr<2>{a[0], a[1]});
  }
  Message say(int x, Z z, Random &r, V &score, long time = 0,
              bool requireStart = false) {
    long limit = cfg.remaining(time);
    if (cfg.maxMessage)
      limit = min(limit, long(cfg.maxMessage));
    Z initial = env(x);
    while (true) {
      cost.candidates++;
      Message msg;
      Z h = initial, state = z;
      while (true) {
        cost.tokens++;
        int c;
        if (requireStart && msg.empty()) {
          c = choose(startProbabilities(h, z), r.symbols, score);
        } else if (cfg.gen == "flow") {
          Flow f(*this, h, cfg.transform == "fixed" ? initial : h, state);
          c = choose(f.p, r.symbols, score);
          state = f.apply(state, c, false);
          if (cfg.transform == "rotate")
            state = mv(rotation(matrix(O + 16 * c)), state);
        } else
          c = choose(probs(logits(h, cfg.gen == "energy" ? Z{} : z)), r.symbols,
                     score);
        msg.push_back(c);
        // Without EOS the final entry is the excess choice, not a sent token.
        if (c != 2 && long(msg.size()) > limit)
          return msg;
        h = step(h, c);
        if (c == 2)
          break;
      }
      if (cfg.gen != "energy")
        return msg;
      Z d = (cfg.reader == "coupled" ? mv(matrix(B), z) : z) - h;
      if (accept(-.5 * dot(d, d), r.decision, score))
        return msg;
    }
  }
  // Affine logits at each prefix, including the EOS choice.
  struct Term {
    Arr<3> base;
    array<Z, 3> slope;
    int c;
  };
  struct Likelihood {
    vector<Term> terms;
    V eval(Z z, Z *grad = nullptr, M *precision = nullptr) {
      V ll;
      if (grad)
        *grad = {};
      if (precision)
        *precision = identity();
      for (auto &t : terms) {
        auto a = t.base;
        for (int i = 0; i < 3; i++)
          a[i] = a[i] + dot(t.slope[i], z);
        auto p = probs(a);
        if (p[t.c].x == 0) {
          // Relative to the mode, log p(c) = log p(k) + score(c) - score(k).
          // A full Newton trial step can underflow even when the MAP is finite.
          int k = 0;
          for (int j = 1; j < 3; ++j)
            if (a[j].x > a[k].x)
              k = j;
          ll = ll + logarithm(p[k]) + (a[t.c] - a[k]);
        } else {
          ll = ll + logarithm(p[t.c]);
        }
        if (!grad)
          continue;
        Z mean{};
        for (int i = 0; i < 3; i++)
          mean = mean + p[i] * t.slope[i];
        *grad = *grad + (t.slope[t.c] - mean);
        if (precision)
          for (int i = 0; i < 3; i++) {
            Z d = t.slope[i] - mean;
            for (int j = 0; j < 4; j++)
              (*precision)[j] = (*precision)[j] + (p[i] * d[j]) * d;
          }
      }
      return ll;
    }
    Z mode(Cost &cost) {
      bool train = recording;
      recording = false;
      Z u{}, b;
      M a;
      for (int i = 0;; i++) {
        check(i < 80);
        cost.iterations++;
        V energy = .5 * dot(u, u) - eval(u, &b, &a);
        Z residual = b - u;
        if (dot(residual, residual).x < 1e-18)
          break;
        Z delta = solve(a, residual);
        double scale = 1;
        while (true) {
          Z v = u + scale * delta;
          if ((.5 * dot(v, v) - eval(v)).x <=
              energy.x - 1e-4 * scale * dot(residual, delta).x + 1e-13) {
            u = v;
            break;
          }
          scale *= .5;
          check(scale > 1e-14);
        }
      }
      recording = train;
      if (!train)
        return u;
      // Implicit derivative: hold the precision fixed at the root.
      eval(u, &b);
      Z correction = solve(a, b - u);
      for (auto &v : correction)
        v.x = 0;
      return u + correction;
    }
  };
  Z listen(int x, const Message &msg, Random &r, V &score) {
    bool independent = cfg.reader == "independent";
    Z h = env(x, independent ? LH : H), initial = h;
    vector<Z> contexts;
    Likelihood ll;
    for (int c : msg) {
      if (!independent && cfg.gen == "rnn") {
        Term t{logits(h, {}), {}, c};
        for (int j = 0; j < 4; j++) {
          Z e{};
          e[j] = 1;
          auto s = logits(h, e);
          for (int i = 0; i < 3; i++)
            t.slope[i][j] = s[i] - t.base[i];
        }
        ll.terms.push_back(t);
      }
      if (!independent && cfg.gen == "flow")
        contexts.push_back(h);
      h = step(h, c, independent ? LR : R);
    }
    if (independent || cfg.reader == "mean")
      return h;
    if (cfg.reader == "sample")
      return h + noise(r.internal);
    if (cfg.reader == "coupled") {
      M b = matrix(B), a = product(transpose(b), b);
      for (int i = 0; i < 4; i++)
        a[i][i] = a[i][i] + 1;
      Z rhs = mv(transpose(b), h), z = solve(a, rhs), d = mv(a, z) - rhs;
      check(dot(d, d).x < 1e-18);
      return z;
    }
    if (cfg.gen == "flow") {
      Z z = noise(r.internal);
      for (int i = int(msg.size()) - 1; i >= 0; i--) {
        int c = msg[i];
        if (cfg.transform == "rotate")
          z = mv(transpose(rotation(matrix(O + 16 * c))), z);
        h = contexts[i];
        z = Flow(*this, h, cfg.transform == "fixed" ? initial : h, z)
                .apply(z, c, true);
      }
      return z;
    }
    Z b;
    if (cfg.reader == "once") {
      ll.eval({}, &b);
      return b;
    }
    Z u = ll.mode(cost);
    if (cfg.reader == "map")
      return u;
    V base = ll.eval(u, &b);
    cost.posteriors++;
    while (true) {
      cost.proposals++;
      Z z = b + noise(r.internal);
      if (accept(ll.eval(z) - base - dot(b, z - u), r.decision, score))
        return z;
    }
  }
};
