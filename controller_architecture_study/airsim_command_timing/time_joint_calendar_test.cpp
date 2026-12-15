#include "fleet24_calendar.hpp"
#include <cassert>
#include <iostream>
#include <random>

int main() {
    std::mt19937 rand(20261215);
    unsigned passes=0;
    for (unsigned k=0;k<15000;++k) {
        std::vector<fleet24::Slot> jobs(160);
        std::vector<fleet24::Time> ends(jobs.size()),changes;
        auto run=[&](std::size_t i){return jobs[i];};
        const unsigned target=30+rand()%35, donor=target-1-rand()%14, after=target+1;
        for (unsigned i=0;i<jobs.size();++i) {
            const int r=2700*i;
            jobs[i]={r+24000,r+30000,(i%2 ? 2049 : 2374)};
        }
        if (k%3==0) jobs[target].service=0;
        assert(fleet24::check(ends,0,ends.size()-1,0,run,changes,false).fits);
        ends=changes;
        jobs[donor].service=0;
        jobs[target].service=k%2 ? 2415 : 3782;
        if (k%5==0) jobs[after].due=jobs[after].ready+2000;
        const auto local=fleet24::check(ends,donor,after,ends[donor-1],run,changes);
        fleet24::Time t=0;
        bool pass=true;
        for (const auto& slot:jobs) {
            if (!slot.service) continue;
            t=std::max(t,slot.ready)+slot.service;
            if (t>=slot.due) {pass=false;break;}
        }
        assert(local.fits==pass);
        passes+=pass;
    }
    std::cout<<passes<<" passed and "<<15000-passes<<" rejected in 15000 mixed service calendars\n";
}
