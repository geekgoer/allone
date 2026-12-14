#include "gate_risk_policy.hpp"
#include "fleet24_calendar.hpp"
#include <cassert>
#include <iostream>
#include <random>

int main() {
    const gate_risk::Frame g{{7.5,0.,-3.},1.,0.,1.,1.25,.5};
    const std::array<double,3> p{{5.,.1,-2.95}}, v{{5.,-.12,0.}}, ref{{5.,0.,-3.}}, rv{{5.,0.,0.}};
    const auto risk=gate_risk::predict(g,p,v,ref,rv,5.,{{1.,1.,0.}},{{1.,1.,0.}},.02);
    assert(std::abs(risk.tau-.5)<1e-12);
    assert(std::abs(risk.y-.04)<1e-12);
    assert(std::abs(risk.margin-.44)<1e-12);
    assert(gate_risk::better({2,1.,0.,720,true},{1,1.,0.,2030,true}));
    assert(gate_risk::useful_swap(0,3800,2200,13000,10000,6000,3000));
    assert(!gate_risk::useful_swap(0,2200,2200,13000,10000,6000,3000));
    assert(!gate_risk::useful_swap(0,3800,2200,12000,10000,6000,3000));
    const std::vector<fleet24::Slot> slots{{24000,30000,2100},{25000,31000,0},{26000,32000,2100},
        {32000,38000,2100}};
    std::vector<fleet24::Time> ends(slots.size()), changes;
    auto baseline=fleet24::check(ends,0,3,0,[&](std::size_t i){return slots[i];},changes,false);
    assert(baseline.fits); ends=changes;
    auto change=[&](std::size_t i){auto s=slots[i]; if(i==1)s.service=2200; return s;};
    auto local=fleet24::check(ends,1,1,ends[0],change,changes);
    assert(local.fits && local.end==4);
    auto reject=[&](std::size_t i){auto s=slots[i]; if(i==2)s.service=6000; return s;};
    assert(!fleet24::check(ends,1,2,ends[0],reject,changes).fits);
    std::mt19937 rng(20261214);
    std::vector<fleet24::Slot> mixed(80);
    unsigned kept=0, rejected=0;
    for (int trial=0;trial<4000;++trial) {
        ends.assign(mixed.size(),0);
        for (std::size_t i=0;i<mixed.size();++i) {
            const auto ready=(trial%3==0 ? 2500 : 3000)*static_cast<fleet24::Time>(i);
            const int service=i%3==1 ? 0 : 2110+80*(rng()%3);
            mixed[i]={ready,ready+6000,service};
        }
        assert(fleet24::check(ends,0,mixed.size()-1,0,[&](std::size_t i){return mixed[i];},changes,false).fits);
        ends=changes;
        const auto first=static_cast<std::size_t>(rng()%24)*3;
        const auto last=first+2;
        const auto edit=[&](std::size_t i){
            auto s=mixed[i];
            if(first<=i && i<=last) s.service=trial%2 ? 2492 : 3851;
            return s;
        };
        const auto partial=fleet24::check(ends,first,last,first ? ends[first-1] : 0,edit,changes);
        const auto full=fleet24::check(ends,0,mixed.size()-1,0,edit,changes,false);
        assert(partial.fits==full.fits);
        kept+=partial.fits;
        rejected+=!partial.fits;
    }
    assert(kept && rejected);
    std::cout<<"gate risk and dispatch conditions passed; mixed calendars "<<kept<<" kept, "<<rejected<<" rejected\n";
}
