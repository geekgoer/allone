#include "fleet24_calendar.hpp"
#include <cassert>
#include <iostream>
#include <random>

int main() {
    std::mt19937 random(2140269);
    unsigned pass=0, reject=0;
    for (int trial=0;trial<12000;++trial) {
        const unsigned size=45+random()%36;
        std::vector<fleet24::Slot> rows(size);
        std::vector<fleet24::Time> baseline(size), local, full, baseline_tail;
        const unsigned early=5+random()%10, original=early+12, late=original+12;
        for (unsigned i=0;i<size;++i) {
            const int release=2350*i;
            const auto service=1600+random()%1250;
            rows[i]={release+24000,release+30000,int(service)};
        }
        rows[early].service=rows[late].service=0;
        rows[original].service=2129;
        const auto prior=fleet24::check(baseline,0,size-1,0,
            [&](std::size_t i){return rows[i];},baseline_tail,false);
        if (!prior.fits) continue;
        baseline=baseline_tail;
        const unsigned next=trial%2 ? early : late;
        const unsigned first=early-2;
        const unsigned last=std::max(next,original);
        auto candidate=rows;
        candidate[original].service=0;
        candidate[next].service=2129;
        if (trial%7==0) candidate[next].due=candidate[next].ready+candidate[next].service;
        const auto at=[&](std::size_t i){return candidate[i];};
        const auto checked=fleet24::check(baseline,first,last,baseline[first-1],at,local);
        const auto independent=fleet24::check(baseline,first,size-1,baseline[first-1],at,full,false);
        assert(checked.fits==independent.fits);
        assert(candidate[early].service+candidate[original].service+candidate[late].service==2129);
        if (checked.fits) {
            assert(checked.end>last && (checked.end==size || checked.finish<=baseline[checked.end-1]));
            ++pass;
        } else ++reject;
    }
    assert(pass+reject>=10000 && reject>0);
    std::cout<<"equal-count switches: "<<pass<<" accepted, "<<reject<<" rejected\n";
}
