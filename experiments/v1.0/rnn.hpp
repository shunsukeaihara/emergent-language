#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

using Engine = std::mt19937_64;
template<int N> using Vec = std::array<double, N>;

// One independent stream per trial, role and round. Restarting from the key
// pairs each output with the same uniform variate in counterfactual runs.
struct Stream {
    uint64_t state;
    double uniform() {
        uint64_t z = (state += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return ((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
    }
};

template<size_t N>
int sample(const std::array<double, N>& p, Stream& rng, int count = N) {
    double u = rng.uniform();
    for (int i = 0; i < count - 1; ++i) {
        u -= p[i];
        if (u < 0) return i;
    }
    return count - 1;
}

// Flat arrays keep the same layout for parameters, gradients and Adam moments.
template<int I, int O>
struct Network {
    static constexpr int H = 4;
    static constexpr int W = 0, U = H*H, B = U+H*I, V = B+H, C = V+O*H;
    using Params = Vec<C+O>;
    Params w{}, grad{}, m{}, v{};

    void init(Engine& rng) {
        auto glorot = [&](int offset, int rows, int cols) {
            double limit = std::sqrt(6.0 / (rows + cols));
            std::uniform_real_distribution<double> dist(-limit, limit);
            for (int i = 0; i < rows*cols; ++i) w[offset+i] = dist(rng);
        };
        glorot(W, H, H);
        glorot(U, H, I);
        glorot(V, O, H);
    }

    void update(int t, double lr) {
        const double m_scale = 1 - std::pow(0.9, t);
        const double v_scale = 1 - std::pow(0.999, t);
        for (size_t i = 0; i < w.size(); ++i) {
            m[i] = 0.9*m[i] + 0.1*grad[i];
            v[i] = 0.999*v[i] + 0.001*grad[i]*grad[i];
            w[i] -= lr * (m[i]/m_scale) / (std::sqrt(v[i]/v_scale) + 1e-8);
            if (!std::isfinite(w[i])) throw std::runtime_error("nonfinite Adam update");
        }
        grad.fill(0);
    }

    struct Step {
        Vec<I> input;
        Vec<H> h;
        Vec<H> extra{};
        Vec<O> score{}; // derivative of log P(choice) w.r.t. logits
    };

    struct Run {
        Network& net;
        Vec<H> h{};
        std::vector<Step> tape;
        bool training;
        double logp = 0;

        Run(Network& n, bool train) : net(n), training(train) {}

        void push(Vec<I> input) {
            const auto& w = net.w;
            Vec<H> next;
            for (int i = 0; i < H; ++i) {
                double z = w[B+i];
                for (int j = 0; j < H; ++j) z += w[W+i*H+j]*h[j];
                for (int j = 0; j < I; ++j) z += w[U+i*I+j]*input[j];
                next[i] = std::tanh(z);
            }
            h = next;
            if (training) tape.push_back({input, h});
        }

        // The selected head is packed at the start of p. No other logits
        // enter its normalization or score.
        Vec<O> probabilities(int count = O, int offset = 0) const {
            if (offset < 0 || count <= 0 || count > O - offset)
                throw std::invalid_argument("invalid output head");
            Vec<O> p{};
            const auto& w = net.w;
            for (int i = 0; i < count; ++i) {
                p[i] = w[C+offset+i];
                for (int j = 0; j < H; ++j) p[i] += w[V+(offset+i)*H+j]*h[j];
            }
            double top = *std::max_element(p.begin(), p.begin()+count);
            double sum = 0;
            for (int i = 0; i < count; ++i) sum += (p[i] = std::exp(p[i]-top));
            if (!std::isfinite(sum)) throw std::runtime_error("nonfinite softmax");
            for (double& x : p) x /= sum;
            return p;
        }

        int choose(const Vec<O>& p, int index, int offset = 0) {
            logp += std::log(p[index]);
            if (training) {
                for (int i = 0; i < O-offset; ++i) tape.back().score[offset+i] = (i == index) - p[i];
            }
            return index;
        }

        // Differentiate only this individual's log probabilities. Unroll across
        // rounds, including inputs with no emitted choice.
        void backward(double factor) const {
            Vec<H> dh{};
            auto& g = net.grad;
            for (size_t k = tape.size(); k-- > 0;) {
                const Step& s = tape[k];
                for (int i = 0; i < O; ++i) {
                    double d = factor*s.score[i];
                    g[C+i] += d;
                    for (int j = 0; j < H; ++j) {
                        g[V+i*H+j] += d*s.h[j];
                        dh[j] += d*net.w[V+i*H+j];
                    }
                }
                Vec<H> prev{};
                for (int i = 0; i < H; ++i) {
                    double dz = (dh[i]+s.extra[i])*(1-s.h[i]*s.h[i]);
                    g[B+i] += dz;
                    for (int j = 0; j < I; ++j) g[U+i*I+j] += dz*s.input[j];
                    for (int j = 0; j < H; ++j) {
                        if (k) g[W+i*H+j] += dz*tape[k-1].h[j];
                        prev[j] += dz*net.w[W+i*H+j];
                    }
                }
                dh = prev;
            }
        }
    };
};
