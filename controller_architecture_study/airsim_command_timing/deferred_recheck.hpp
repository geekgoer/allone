#pragma once
#include "joint_calendar.hpp"

namespace joint18 {
struct Recheck {
    std::uint64_t expected=0;
    Time not_before=0, expires=0;

    const char* action(const State& snapshot, std::uint64_t sent, Time now, Time ordinary) const {
        if (now+commit_guard>=expires) return "expired";
        if (sent!=expected || snapshot.command>expected || snapshot.acknowledged>expected)
            return "superseded";
        if (matches(snapshot,expected,now)) return "reuse";
        if (now<not_before) return "wait";
        // Skip this gap if it cannot cover the 2 ms RPC plus the guard.
        return now+3000<std::min(ordinary,expires) ? "read" : "no_gap";
    }
};
} // namespace joint18
