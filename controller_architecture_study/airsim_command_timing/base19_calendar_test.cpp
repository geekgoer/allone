#include "fleet24_calendar.hpp"
#include "seven_segment/yield_policy.hpp"

#include <cassert>
#include <iostream>
#include <vector>

int main() {
    using fleet24::Slot;
    using fleet24::Time;
    // Local service is constrained even when a whole-flight allowance remains.
    std::vector<Slot> jobs{{0,4000,1355},{0,3800,1355},{10000,12500,1355}};
    std::vector<Time> committed(jobs.size()), updated;
    const auto get=[&](std::size_t i){return jobs[i];};
    assert(fleet24::check(committed,0,2,0,get,updated,false).fits);
    committed=updated;
    jobs[0].service=1784;
    const auto direct=fleet24::check(committed,0,0,0,get,updated);
    assert(direct.fits && direct.end==3);
    jobs[0].service=2489;
    assert(!fleet24::check(committed,0,0,0,get,updated).fits);
    jobs[1].service=0;  // The additional update was withdrawn.
    assert(fleet24::check(committed,0,1,0,get,updated).fits);

    segment::TailChoice boundary{1320,1355,1190,1190,4450,3100,4450,350,
                                  1310,12,1310,1.,1.5};
    assert(segment::decide_tail(boundary,300.).yield);
    boundary.peer_visible_us++;
    assert(!segment::decide_tail(boundary,300.).yield);
    boundary.peer_visible_us--;
    boundary.long_due_us=4215;  // Equality at the guarded finish is too late.
    assert(!segment::decide_tail(boundary,300.).yield);
    boundary.long_due_us=4450;
    boundary.suffix_end_us=4214;
    assert(!segment::decide_tail(boundary,300.).yield);
    std::cout<<"BASE19_CALENDAR_PASS direct upgrade, local contention, withdrawal and strict segment boundary\n";
}
