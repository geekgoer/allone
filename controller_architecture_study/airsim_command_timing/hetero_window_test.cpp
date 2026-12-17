#include "hetero_window.hpp"
#include <cassert>
#include <iostream>

int main() {
    using hetero::Charge;
    using hetero::DeviceWindows;
    const std::vector<Charge> empty;
    DeviceWindows race(1000,44000,95000);
    race.apply({100,42000});
    race.apply({145,42000});
    race.apply({185,8000});
    assert(race.allows({191,2000},{191,0},90,empty));
    race.apply({191,2000});
    assert(!race.allows({193,2000},{193,0},90,empty));
    assert(race.allows({193,2000},{191,-2000},90,empty));

    DeviceWindows carry(1000,30000,80000);
    carry.apply({120,29999});
    assert(carry.allows({130,1},{130,0},119,empty));
    assert(!carry.allows({130,2},{130,0},119,empty));
    // An older unreconciled command must be charged after the window start.
    assert(!carry.allows({130,1},{130,0},119,{{50,1}}));
    assert(carry.allows({131,0},{130,0},119,{{50,50000}}));
    hetero::PlanningStarts planning(2,3,1);
    assert(planning.acquire(1000));
    assert(!planning.acquire(1100));
    planning.release();
    assert(planning.acquire(1200));
    planning.release();
    assert(!planning.acquire(1300));
    assert(planning.acquire(46001));
    planning.release();
    assert(!planning.acquire(50000));
    assert(planning.acquire(101001));
    planning.release();
    std::cout << "HETERO_WINDOW_PASS serialized two edits, rolling boundary, 1us, carry, planning starts\n";
}
