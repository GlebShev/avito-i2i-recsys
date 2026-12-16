#pragma once
#include "history.h"
#include <random>

// Skip-gram within a category and region. One context sample per event per
// pass keeps the cost linear even for the longest buyer histories.
struct Item2Vec {
    using Vec = array<float, 24>;
    vector<Vec> input, output;
    vector<int> noise;
    mt19937 rng{42};

    static float dot(const Vec& a, const Vec& b) {
        float s = 0;
        for (size_t j = 0; j < a.size(); ++j) s += a[j]*b[j];
        return s;
    }

    void update(int item, int context, float rate) {
        auto& x = input[item];
        Vec grad{};
        for (int k = 0; k < 4; ++k) {
            int id = k ? noise[rng() % noise.size()] : context;
            if (k && (id == context || id == item)) continue;
            auto& y = output[id];
            float score = dot(x, y);
            float g = rate * (float(k == 0) - 1.f/(1.f+expf(-score)));
            for (size_t j = 0; j < x.size(); ++j) {
                grad[j] += g*y[j];
                y[j] += g*x[j];
            }
        }
        for (size_t j = 0; j < x.size(); ++j) x[j] += grad[j];
    }

    void fit(const Group& d) {
        input.resize(d.items.size());
        output.resize(d.items.size());
        vector<int> count(d.items.size());
        vector<int> active;
        for (auto h : d.histories)
            for (int j = h.start; j < h.end; ++j)
                if (++count[d.events[j].item] == 3) active.push_back(d.events[j].item);
        for (int i : active) {
            for (auto& f : input[i]) f = (int(rng() % 1001)-500)*.0004f;
            int n = int(powf(float(count[i]), .75f));
            noise.insert(noise.end(), n, i);
        }
        if (noise.empty()) return;
        for (int pass = 0; pass < 3; ++pass) {
            for (auto h : d.histories) {
                if (h.size() < 2) continue;
                for (int j = h.start; j < h.end; ++j) {
                    const auto& a = d.events[j];
                    if (count[a.item] < 3) continue;
                    int l = max(h.start, j-5), end = min(j+6, h.end);
                    int pos = l + rng() % (end-l-1);
                    const auto& b = d.events[pos + (pos >= j)];
                    if (count[b.item] < 3 || a.item == b.item || abs(a.time()-b.time()) > DAY) continue;
                    update(a.item, b.item, b.type() == VIEW ? .075f : .12f);
                }
            }
        }
        for (int i : active) {
            auto& v = input[i];
            float length = sqrtf(dot(v,v));
            for (auto& f : v) f /= length;
        }
    }

    array<float, 3> similarities(int item, int anchor, const vector<int>& recent) const {
        float best = -1, sum = 0, n = 0;
        for (int j = 0; j < min(8, int(recent.size())); ++j) {
            int other = recent[j];
            if (item == other) continue;
            float s = dot(input[item], input[other]);
            best = max(best, s);
            sum += s;
            ++n;
        }
        return {dot(input[item], input[anchor]), best, sum/max(n,1.f)};
    }
};
