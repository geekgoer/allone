#include "fleet24_calendar.hpp"
#include <array>
#include <cassert>
#include <chrono>
#include <iostream>
#include <random>

int main() {
    std::mt19937 random(892971);
    unsigned accepted=0, conflict=0, limited=0;
    double maximum_us=0.;
    for (unsigned trial=0;trial<12000;++trial) {
        const unsigned length=280+random()%80;
        const unsigned origin=5+random()%15;
        const unsigned distance=10+random()%250;
        const std::array<unsigned,2> donated{origin+1,origin+distance};
        const std::array<unsigned,2> gained{origin+2,origin+distance+1};
        std::vector<fleet24::Slot> original(length);
        std::vector<fleet24::Time> before(length), local;
        fleet24::Time finish=0;
        for (unsigned k=0;k<length;++k) {
            const fleet24::Time release=2400*k;
            original[k]={release+24000, release+30000, 1800+static_cast<int>(random()%801)};
            if (k==gained[0] || k==gained[1]) original[k].service=0;
            if (k==donated[0] || k==donated[1]) original[k].service=2129;
            if (original[k].service) finish=std::max(finish,original[k].ready)+original[k].service;
            assert(finish<original[k].due);
            before[k]=finish;
        }
        auto updated=original;
        for (unsigned k:donated) updated[k].service=0;
        for (unsigned k:gained) updated[k].service=2129;
        if (trial%7==0) updated[gained[1]].due=updated[gained[1]].ready+2129;
        if (trial%11==0) updated[gained[1]+1].due=updated[gained[1]+1].ready+updated[gained[1]+1].service;
        bool independent=true;
        finish=0;
        for (const auto& job:updated) {
            if (!job.service) continue;
            if (finish<job.ready) finish=job.ready;
            finish+=job.service;
            if (finish>=job.due) independent=false;
        }
        const auto started=std::chrono::steady_clock::now();
        const auto result=fleet24::check(before,origin,gained[1],before[origin-1],
            [&](std::size_t k) {
                if (k-origin==256) return fleet24::Slot{0,0,1};
                return updated[k];
            },local);
        maximum_us=std::max(maximum_us,std::chrono::duration<double,std::micro>(
            std::chrono::steady_clock::now()-started).count());
        const bool bounded=result.end-origin==256 && !result.fits;
        if (bounded) {
            ++limited;
        } else {
            assert(result.fits==independent);
        }
        if (result.fits) {
            assert(result.end>gained[1] && (result.end==length || result.finish<=before[result.end-1]));
            assert(updated[gained[0]].service+updated[gained[1]].service==4258);
            assert(updated[donated[0]].service+updated[donated[1]].service==0);
            ++accepted;
        } else {
            assert(original[donated[0]].service==2129 && original[donated[1]].service==2129);
            assert(original[gained[0]].service==0 && original[gained[1]].service==0);
            if (!bounded) ++conflict;
        }
    }
    assert(accepted && conflict && limited);
    assert(accepted+conflict+limited==12000);
    std::cout<<"block candidates: "<<accepted<<" accepted, "<<conflict<<" rejected, "
             <<limited<<" scan limit, kernel max "<<maximum_us<<" us\n";
}
