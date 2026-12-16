#pragma once

#include <cstdint>

namespace segment {

struct TailChoice {
    std::int64_t now_us, peer_service_us, tail_us, resumed_tail_us;
    std::int64_t long_due_us, peer_due_us, suffix_end_us, guard_us;
    std::int64_t peer_visible_us, prefix_start_us, prefix_end_us;
    double long_weight, peer_weight;
};

struct YieldDecision {
    bool yield, continuation_fits, insertion_fits, new_during_prefix;
    double benefit_us;
};

inline YieldDecision decide_tail(const TailChoice& c, double minimum_gain_us) {
    const auto continued_long=c.now_us+c.tail_us;
    const auto continued_peer=continued_long+c.peer_service_us;
    const auto inserted_peer=c.now_us+c.peer_service_us;
    const auto inserted_long=inserted_peer+c.resumed_tail_us;
    const auto fits=[&](std::int64_t end, std::int64_t due) { return end+c.guard_us<due; };
    const bool original=fits(continued_long,c.long_due_us) && fits(continued_peer,c.peer_due_us) &&
                        continued_peer+c.guard_us<=c.suffix_end_us;
    const bool insertion=fits(inserted_long,c.long_due_us) && fits(inserted_peer,c.peer_due_us) &&
                         inserted_long+c.guard_us<=c.suffix_end_us;
    const bool new_arrival=c.peer_visible_us>c.prefix_start_us && c.peer_visible_us<=c.prefix_end_us &&
                           c.peer_visible_us<=c.now_us;
    const double gain=c.peer_weight*(continued_peer-inserted_peer)-
                      c.long_weight*(inserted_long-continued_long);
    return {new_arrival && insertion && (!original || gain>minimum_gain_us),
            original,insertion,new_arrival,gain};
}

}  // namespace segment
