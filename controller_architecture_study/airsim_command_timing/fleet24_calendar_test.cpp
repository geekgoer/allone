#include "fleet24_calendar.hpp"
#include <cassert>
#include <iostream>

int main() {
    using namespace fleet24;
    std::vector<Time> previous(48), out;
    std::vector<Slot> jobs;
    for (int k=0;k<2;++k) for (int i=0;i<24;++i) {
        const int r=180000*k+7500*i;
        jobs.push_back({r+24000,r+30000,2127});
    }
    const auto at=[&](std::size_t i){return jobs.at(i);};
    assert(check(previous,0,jobs.size()-1,0,at,out,false).fits);
    previous=out;
    jobs[1].ready=jobs[1].due;
    const auto late=check(previous,1,1,previous[0],at,out);
    assert(!late.fits && late.end==1);
    jobs[1].ready=31500;
    const auto running=check(previous,0,0,29500,at,out);
    assert(!running.fits && running.end==0);
    jobs[0].service=2500;
    assert(check(previous,0,0,0,at,out).end==2);
    jobs[0].service=7000;
    assert(!check(previous,0,0,0,at,out).fits);
    jobs[0].service=2127;
    assert(check(previous,0,0,0,at,out).fits && out[0]==previous[0]);
    const std::vector<Slot> neighbors{{0,10,4},{2,11,4},{3,13,4}};
    const std::vector<Time> ends{4,8,12};
    const auto edit=[&](std::size_t i){auto s=neighbors[i];if(!i)s.service=5;return s;};
    const auto propagation=check(ends,0,0,0,edit,out);
    assert(!propagation.fits && propagation.end==2 && propagation.finish==13);
    assert(ends[0]==4 && ends[1]==8 && ends[2]==12);
    std::cout<<"fleet24 calendar checks passed\n";
}
