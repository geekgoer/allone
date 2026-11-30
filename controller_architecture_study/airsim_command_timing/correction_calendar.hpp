#pragma once
#include <algorithm>
#include <array>
#include <string>
#include <tuple>

namespace corrections {
using PairState = std::array<int, 3>;
constexpr int pair_unstarted = -1, pair_finished = -2;

inline bool pair_qualified(int vehicle, int start, int finish, bool mixed) {
    if (mixed && vehicle == 1) return start <= 1 && finish == 2;
    return (start == 0 && (finish == 2 || (vehicle == 0 && finish == 1))) ||
           (start == 1 && finish == 3);
}

inline int pair_due(int vehicle, int state, int now, bool mixed) {
    if (vehicle == 2) return mixed && state == pair_unstarted && (now == 1 || now == 2) ? 2 : -1;
    if (mixed && vehicle == 0 && state == pair_unstarted) return now == 0 ? 0 : -1;
    if (state == pair_unstarted) return now <= 1 ? 1 : -1;
    if (state < 0 || !pair_qualified(vehicle, state, now, mixed)) return -1;
    if (mixed) return 2;
    return state == 0 ? 2 : 3;
}

inline void pair_record(PairState& state, int vehicle, int window) {
    state[vehicle] = vehicle != 2 && state[vehicle] == pair_unstarted ? window : pair_finished;
}

struct Action {
    int vehicle = -1;
    int model = 0;
};
using Table = std::array<Action, 3>;
struct Costs {
    int small, standard, cap;
    int guard(int model) const { return model == 5 ? small : standard; }
};

// A window can serve one aircraft. Admission also charges microseconds.
// Enumerate at most 7^3 leaves (three aircraft x two models, plus idle).
inline Table plan(int window, PairState state, const PairState& next_release, int remaining,
                  const Costs& costs, const Table* fixed_models = nullptr) {
    Table trial{}, best{};
    std::tuple<int,int,int,int,int> best_rank{-1,0,0,0,0};
    auto visit = [&](auto&& self, int w, PairState progress, int left) -> void {
        if (w == 3) {
            int completed = 0, paired_standard = 0, standard = 0, finish_sum = 0;
            for (int v = 0; v < 3; ++v) {
                if (progress[v] != pair_finished || state[v] == pair_finished) continue;
                ++completed;
                int finish = window;
                for (int k = window; k < 3; ++k) {
                    if (trial[k].vehicle != v) continue;
                    finish = k;
                    if (trial[k].model == 11) {
                        ++standard;
                        if (v != 2) ++paired_standard;
                    }
                }
                finish_sum += finish;
            }
            // Prefer the calibrated model for paired recoveries, then other completed groups.
            // Counting only completed groups avoids spending on unreachable follow-ups.
            const auto rank = std::make_tuple(completed, paired_standard, standard, left, -finish_sum);
            if (best_rank < rank) { best_rank = rank; best = trial; }
            return;
        }
        for (int v = 0; v < 3; ++v) {
            if (w < next_release[v] || pair_due(v, progress[v], w, true) < 0) continue;
            auto after = progress;
            pair_record(after, v, w);
            for (int model : {11,5}) {
                if (fixed_models && model != (*fixed_models)[w].model) continue;
                const int cost = costs.guard(model);
                if (cost > left) continue;
                trial[w] = {v, model};
                self(self, w+1, after, left-cost);
            }
        }
        trial[w] = {};
        self(self, w+1, progress, left);
    };
    visit(visit, window, state, remaining);
    return best;
}

inline int period_slots(const Table& plan, int w) {
    const int v = plan[w].vehicle;
    for (int k = w+1; k < 3; ++k)
        if (plan[k].vehicle == v) return k-w;
    return 2;
}

struct Dispatch {
    Action action;
    int period = 1;
};

inline Dispatch decide(const std::string& arm, int w, PairState state, const PairState& release,
                       int charged, const Costs& costs, const Table& nominal) {
    if (arm == "local") return {};
    Table selected = nominal;
    if (arm != "static") {
        auto models = nominal;
        if (arm == "order11" || arm == "order5")
            for (auto& a : models) a.model = arm == "order11" ? 11 : 5;
        const bool choose_model = arm == "joint" || arm == "lock_T";
        selected = plan(w, state, release, costs.cap-charged, costs, choose_model ? nullptr : &models);
    }
    const auto a = selected[w];
    if (a.vehicle < 0 || w < release[a.vehicle] || charged+costs.guard(a.model) > costs.cap) return {};
    return {a, arm == "joint" ? period_slots(selected, w) : 1};
}
}
