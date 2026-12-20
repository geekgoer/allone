#include "phase_yield.hpp"
#include <cassert>
#include <iostream>
int main() {
    using namespace segment;
    assert(phase_crossing(1200,1600,0,3000,3000)>.13);
    assert(phase_crossing(2800,3100,0,100,3000)==1.);
    assert(phase_crossing(1200,1400,0,100,3000)==0.);
    assert(phase_crossing(1000,4000,0,100,3000)==1.);
    assert(!phase_yield(true,true,true,true,.9,.5,1.,2.,.1,true).insert);
    assert(phase_yield(true,true,true,true,.9,.1,2.,1.,.1,true).insert);
    assert(!phase_yield(true,true,true,true,.9,.1,2.,1.,.1,false).insert);
    assert(phase_yield(true,false,true,true,0,0,0,0,.1,false).insert);
    assert(!phase_yield(false,false,true,true,1,0,3,1,0,true).insert);
    assert(!phase_yield(true,false,true,false,1,0,3,1,0,true).insert);
    std::cout<<"SEGMENT_PHASE_YIELD_PASS\n";
}
