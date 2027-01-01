#pragma once
#include "../v1.0/model.hpp"
#include <cassert>
#include <ctime>
#include <map>
#include <set>
using namespace std;
void check(bool ok) {
  if (!ok)
    throw runtime_error("invalid setting or numerical check failed");
}

// A short reverse-mode tape per utterance or response. Index zero is constant.
struct Node {
  int a, b;
  double da, db, grad;
};
vector<Node> tape;
bool recording = false;
struct V {
  double x;
  int id;
  V(double x = 0, int id = 0) : x(x), id(id) {}
};
V node(double x, int a = 0, double da = 0, int b = 0, double db = 0) {
  if (!recording)
    return x;
  tape.push_back({a, b, da, db, 0});
  return {x, int(tape.size() - 1)};
}
V operator+(V a, V b) { return node(a.x + b.x, a.id, 1, b.id, 1); }
V operator-(V a, V b) { return node(a.x - b.x, a.id, 1, b.id, -1); }
V operator*(V a, V b) { return node(a.x * b.x, a.id, b.x, b.id, a.x); }
V operator/(V a, V b) {
  return node(a.x / b.x, a.id, 1 / b.x, b.id, -a.x / (b.x * b.x));
}
V exponent(V a) {
  double p = exp(a.x);
  return node(p, a.id, p);
}
V logarithm(V a) {
  check(a.x > 0);
  return node(log(a.x), a.id, 1 / a.x);
}
V root(V a) {
  double p = sqrt(a.x);
  return node(p, a.id, .5 / p);
}
V squash(V a) {
  double p = tanh(a.x);
  return node(p, a.id, 1 - p * p);
}
double density(double x) { return exp(-.5 * x * x) / sqrt(2 * M_PI); }
V cdf(V a) { return node(.5 * erfc(-a.x / M_SQRT2), a.id, density(a.x)); }
V quantile(V a) {
  check(a.x > 0 && a.x < 1);
  double x = -sqrt(-2 * log(a.x));
  for (int i = 0; i < 30; i++) {
    double d = (cdf(x).x - a.x) / density(x);
    x -= d / (1 + .5 * x * d);
    if (abs(d) < 1e-13)
      return node(x, a.id, 1 / density(x));
  }
  throw runtime_error("normal inverse");
}
template <size_t N> using Arr = array<V, N>;
using Z = Arr<4>;
using M = array<Z, 4>;
template <size_t N> Arr<N> operator+(Arr<N> a, const Arr<N> &b) {
  for (size_t i = 0; i < N; i++)
    a[i] = a[i] + b[i];
  return a;
}
Z operator-(Z a, Z b) {
  for (int i = 0; i < 4; i++)
    a[i] = a[i] - b[i];
  return a;
}
Z operator*(V a, Z b) {
  for (size_t i = 0; i < b.size(); ++i)
    b[i] = a * b[i];
  return b;
}
V dot(Z a, Z b) {
  V r;
  for (int i = 0; i < 4; i++)
    r = r + a[i] * b[i];
  return r;
}
Z mv(M a, Z b) {
  Z r;
  for (int i = 0; i < 4; i++)
    r[i] = dot(a[i], b);
  return r;
}
M transpose(M a) {
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < i; j++)
      swap(a[i][j], a[j][i]);
  return a;
}
M identity() {
  M a{};
  for (int i = 0; i < 4; i++)
    a[i][i] = 1;
  return a;
}
M product(M a, M b) {
  for (auto &row : a)
    row = mv(transpose(b), row);
  return a;
}
M rotation(M a) {
  // exp(A-A^T), Taylor series with scaling and squaring.
  M t = transpose(a), p = identity(), r = p;
  for (int i = 0; i < 4; i++)
    a[i] = .125 * (a[i] - t[i]);
  for (int k = 1; k <= 16; k++) {
    p = product(p, a);
    for (int i = 0; i < 4; i++) {
      p[i] = (1. / k) * p[i];
      r[i] = r[i] + p[i];
    }
  }
  for (int k = 0; k < 3; k++)
    r = product(r, r);
  return r;
}
// Both systems are positive definite.
Z solve(M a, Z b) {
  for (int i = 0; i < 4; i++) {
    check(a[i][i].x > 0);
    for (int j = i + 1; j < 4; j++) {
      V f = a[j][i] / a[i][i];
      a[j] = a[j] - f * a[i];
      b[j] = b[j] - f * b[i];
    }
  }
  Z x{};
  for (int i = 3; i >= 0; i--)
    x[i] = (b[i] - dot(a[i], x)) / a[i][i];
  return x;
}
template <size_t N> Arr<N> probs(Arr<N> a) {
  double top = a[0].x;
  for (auto v : a)
    top = max(top, v.x);
  V s;
  for (auto &v : a) {
    v = exponent(v - top);
    s = s + v;
  }
  for (size_t i = 0; i < N; ++i)
    a[i] = a[i] / s;
  return a;
}
template <size_t N> int choose(Arr<N> p, Stream &r, V &score) {
  array<double, N> ps;
  for (size_t i = 0; i < N; i++)
    ps[i] = p[i].x;
  int k = sample(ps, r);
  score = score + logarithm(p[k]);
  return k;
}
Z noise(Stream &r) {
  Z z;
  for (int i : {0, 2}) {
    double a = sqrt(-2 * log(1 - r.uniform())), b = 2 * M_PI * r.uniform();
    z[i] = a * cos(b);
    z[i + 1] = a * sin(b);
  }
  return z;
}
bool accept(V logp, Stream &r, V &score) {
  check(logp.x <= 1e-9);
  if (log(1 - r.uniform()) <= logp.x) {
    score = score + logp;
    return true;
  }
  double q = -expm1(logp.x);
  score = score + node(log(q), logp.id, -exp(logp.x) / q);
  return false;
}
