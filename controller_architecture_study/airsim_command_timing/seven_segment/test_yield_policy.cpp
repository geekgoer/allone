#include "yield_policy.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <random>

int main() {
    segment::TailChoice example{1250,1270,1250,1250,4200,3100,4200,0,1200,0,1250,1.,2.};
    assert(segment::decide_tail(example,300).yield);
    auto failure=example;
    failure.long_due_us=3500;
    assert(!segment::decide_tail(failure,300).yield);
    failure=example;
    failure.peer_visible_us=1400;
    assert(!segment::decide_tail(failure,300).yield);
    failure=example;
    failure.long_due_us=3770;
    assert(!segment::decide_tail(failure,300).yield);

    std::mt19937 rng(20261216);
    for (int i=0;i<15000;++i) {
        auto c=example;
        c.guard_us=rng()%600;
        c.peer_service_us=700+rng()%1800;
        c.tail_us=300+rng()%1300;
        c.resumed_tail_us=c.tail_us+rng()%300;
        c.long_due_us=2500+rng()%3500;
        c.peer_due_us=1500+rng()%4300;
        c.suffix_end_us=2400+rng()%4300;
        c.peer_visible_us=rng()%3000;
        const auto decision=segment::decide_tail(c,300.);
        if (decision.yield) {
            // Independent event-based replay, preserving both deadlines and the next reservation.
            const auto first=std::max(c.now_us,c.peer_visible_us)+c.peer_service_us;
            const auto second=first+c.resumed_tail_us;
            assert(first+c.guard_us<c.peer_due_us && second+c.guard_us<c.long_due_us);
            assert(second+c.guard_us<=c.suffix_end_us && c.peer_visible_us<=c.prefix_end_us);
        }
    }
    std::cout<<"TAIL_CHOICE_PASS cases=15000 plus strict deadline and first visibility cases\n";
}
