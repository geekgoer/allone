#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <tuple>
#include <vector>

namespace state_correction {

using Features = std::array<double, 3>;
using Options = std::array<int, 3>;
using Slots = std::array<int, 3>;
constexpr Features radius{{.16, .075, .10}};
constexpr Features aligned_radius{{.16, .003, .10}};
constexpr int windows = 3;

struct Profile {
    Features features;
    int options;
};

inline Features observe(double x, double y, double vx, double vy, double gate, double center,
                        bool aligned = false) {
    const double forward = std::max(.25, vx);
    const double lateral = y - center;
    const double outward = lateral < 0. ? -vy : vy;
    const double phase_shift = aligned ? ((gate - 1.75) - x) / forward : 0.;
    return {{(gate - x) / forward, std::abs(lateral) + outward * phase_shift, outward}};
}

// Valid options are subsets of windows: zero (local), one, or two corrections.
// An option set contains only combinations with the same number of corrections.
inline int dose(int options) {
    if (!options) return -1;
    if (options == 1) return 0;
    constexpr int singles = (1 << 1) | (1 << 2) | (1 << 4);
    constexpr int pairs = (1 << 3) | (1 << 5) | (1 << 6);
    if ((options & singles) == options) return 1;
    if ((options & pairs) == options) return 2;
    return -1;
}

inline int classify(const Features& observed, const std::vector<Profile>& profiles,
                    const Features& tolerance = radius) {
    if (!std::all_of(observed.begin(), observed.end(), [](double x) { return std::isfinite(x); }))
        return 0;
    int common = -1;
    for (const auto& profile : profiles) {
        bool nearby = true;
        for (std::size_t k = 0; k < tolerance.size(); ++k)
            nearby &= std::abs(observed[k] - profile.features[k]) <= tolerance[k];
        if (nearby) common &= profile.options;
    }
    return std::max(0, common);
}

inline bool complete(int options, int delivered) {
    return options > 1 && (options & (1 << delivered));
}

// Latest window for the next correction that still fits a qualified combination.
inline int due(int options, int delivered, int window, int budget) {
    if (options <= 1 || complete(options, delivered)) return -1;
    int latest = -1;
    for (int mask = 1; mask < 7; ++mask) {
        if (!(options & (1 << mask)) || (mask & delivered) != delivered) continue;
        const int remaining = mask ^ delivered;
        if ((remaining & ((1 << window) - 1)) != 0) continue;
        const int first = remaining & -remaining;
        const int needed = remaining == first ? 1 : 2;
        if (needed <= budget && first != 0) {
            const int next = first == 1 ? 0 : (first == 2 ? 1 : 2);
            latest = std::max(latest, next);
        }
    }
    return latest;
}

inline bool eligible(int options, int delivered, int window, int budget) {
    if (budget <= 0 || options <= 1 || complete(options, delivered)) return false;
    const int after = delivered | (1 << window);
    return complete(options, after) || due(options, after, window + 1, budget - 1) >= 0;
}

struct Plan {
    Slots recipients{{-1,-1,-1}};
    int completed = 0;
};

inline Plan plan(const Options& options, const Slots& delivered, int start, int budget) {
    Plan best;
    Slots path{{-1,-1,-1}};
    std::tuple<int, int, int> best_score{-1, 0, 0};
    auto search = [&](auto&& self, int w, Slots progress, int left, int finish_sum) -> void {
        if (w == windows) {
            int count = 0;
            for (int v = 0; v < 3; ++v) count += complete(options[v], progress[v]);
            const auto score = std::make_tuple(count, left, -finish_sum);
            if (score > best_score) {
                best_score = score;
                best = {path, count};
            }
            return;
        }
        for (int v = 0; v < 3; ++v) {
            if (!eligible(options[v], progress[v], w, left)) continue;
            Slots next = progress;
            next[v] |= 1 << w;
            path[w] = v;
            self(self, w+1, next, left-1, finish_sum + (complete(options[v], next[v]) ? w : 0));
        }
        path[w] = -1;
        self(self, w+1, progress, left, finish_sum);
    };
    search(search, start, delivered, budget, 0);
    return best;
}

inline int greedy(const Options& options, const Slots& delivered, int window, int budget, bool finish_first) {
    int selected = -1;
    std::tuple<int,int,int> best{2, windows, 3};
    for (int v = 0; v < 3; ++v) {
        if (!eligible(options[v], delivered[v], window, budget)) continue;
        const auto rank = std::make_tuple(int(finish_first && !delivered[v]),
                                          due(options[v], delivered[v], window, budget), v);
        if (rank < best) { best = rank; selected = v; }
    }
    return selected;
}

}
