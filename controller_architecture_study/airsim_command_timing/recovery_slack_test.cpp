#include "fleet24_calendar.hpp"
#include "recovery_slack.hpp"
#include <cassert>
#include <iostream>
#include <random>

int main() {
    using namespace recovery_slack;
    Request optional{18000,2130,1000,181000,1,true};
    Request base{13600,2130,1000,271000,2,false};
    assert(can_withdraw(optional,true,false));
    assert(!can_withdraw(optional,false,false));
    assert(!can_withdraw(optional,true,true));
    assert(!can_withdraw(base,true,false));
    assert(slack(base)<0 && slack(optional)>0);
    assert(exchange(6000,optional,base,5000,true));
    assert(exchange(6000,optional,base,5000,false));
    assert(!exchange(9000,optional,base,5000,true));
    auto missing=optional;
    missing.successor=0;
    assert(!can_withdraw(missing,true,false));
    missing=optional;
    missing.successor=196000;
    assert(!can_withdraw(missing,true,false));
    auto later=base;
    later.extra=true; later.held=65000; later.successor=250000;
    optional.due=12500; later.due=12100;
    optional.successor=248000;
    assert(prefer(later,optional,false));
    assert(!prefer(later,optional,true));

    std::mt19937 random(204811);
    unsigned admitted=0, refused=0;
    for (unsigned iteration=0;iteration<12000;++iteration) {
        const unsigned n=280;
        const unsigned first=3+random()%16;
        const unsigned edit=first+7+random()%246;
        std::vector<fleet24::Slot> jobs(n);
        std::vector<fleet24::Time> base(n), changed;
        for (unsigned k=0;k<n;++k)
            jobs[k]={10000+2350*k,16000+2350*k,1800+static_cast<int>(random()%800)};
        assert(fleet24::check(base,0,n-1,0,[&](std::size_t k){return jobs[k];},changed,false).fits);
        base=changed;
        jobs[edit].service=0;
        if (iteration%5==0) jobs[edit+1].due=jobs[edit+1].ready+jobs[edit+1].service;
        const bool full=[&] {
            fleet24::Time end=0;
            for (const auto& j:jobs) {
                if (!j.service) continue;
                end=std::max(end,j.ready)+j.service;
                if (end>=j.due) return false;
            }
            return true;
        }();
        const auto local=fleet24::check(base,first,edit+1,base[first-1],[&](std::size_t k){return jobs[k];},changed);
        assert(local.fits==full);
        if (local.fits) ++admitted; else ++refused;
    }
    std::cout<<admitted<<" admitted, "<<refused<<" rejected, independent calendar matched\n";
    assert(admitted+refused==12000);
    admitted=refused=0;
    for (unsigned iteration=0;iteration<12000;++iteration) {
        const unsigned first=1+random()%8;
        const unsigned a=first+1+random()%60;
        const unsigned b=a+1+random()%24;
        std::vector<fleet24::Slot> jobs(100);
        std::vector<fleet24::Time> base(jobs.size()), changed;
        for (unsigned k=0;k<jobs.size();++k)
            jobs[k]={10000+2150*k,15500+2150*k,k==b ? 0 : 1600+int(random()%490)};
        assert(fleet24::check(base,0,base.size()-1,0,[&](std::size_t k){return jobs[k];},changed,false).fits);
        base=changed;
        jobs[b].service=jobs[a].service;
        jobs[a].service=0;
        if (iteration%5==0) jobs[b].due=jobs[b].ready+jobs[b].service;
        const auto local=fleet24::check(base,first,b,base[first-1],
                                        [&](std::size_t k){return jobs[k];},changed);
        fleet24::Time end=0;
        bool oracle=true;
        for (const auto& j:jobs) {
            if (!j.service) continue;
            end=std::max(end,j.ready)+j.service;
            if (end>=j.due) {oracle=false;break;}
        }
        assert(oracle==local.fits);
        if (local.fits) ++admitted; else ++refused;
    }
    std::cout<<admitted<<" transfers admitted, "<<refused<<" rejected, independent calendar matched\n";
}
