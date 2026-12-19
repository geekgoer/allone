#include "continuity_dispatch.hpp"
#include <cassert>
#include <iostream>

using namespace continuity_dispatch;

static Job job(unsigned tag, Time due, Time hold, Time successor, unsigned misses) {
    return {tag, 87*ms, due, 1355000, hold*ms, successor*ms, misses};
}

int main() {
    const auto at=90*ms;
    const Time finish=21600*ms;
    std::array<Job,max_visible> queue{};
    // A missing calendar head cannot block a genuinely visible request.
    queue[0]=job(12,100*ms,250,190,0);
    assert(choose(queue,1,at,finish,false).selected==12);
    // An already expired job is ignored, including equality at cutoff.
    queue[0]=job(4,at+1355000+delivery,200,190,0);
    queue[1]=job(12,100*ms,250,190,0);
    assert(choose(queue,2,at,finish,false).selected==12);
    // A victim with a confirmed old control and a viable successor may yield.
    queue[0]=job(3,98*ms,250,190,0);
    queue[1]=job(7,98500000,170,180,1);
    auto result=choose(queue,2,at,finish,true);
    assert(result.selected==7 && result.edf==3 && result.displaced==3 && result.reason==1);
    // EDF retains order when no deadline loss is predicted.
    queue[1]=job(7,101*ms,170,180,1);
    assert(choose(queue,2,at,finish,true).selected==3);
    // A 53 ms successor still precedes the hold deadline.
    queue[1]=job(7,98500000,170,143,1);
    assert(choose(queue,2,at,finish,true).selected==3);
    for (auto peer : {job(3,98*ms,0,190,0),job(3,98*ms,170,180,1),
                      job(3,98*ms,200,190,2),job(3,98*ms,205,190,0)}) {
        queue[0]=peer;
        queue[1]=job(7,98500000,170,180,1);
        result=choose(queue,2,at,finish,true);
        assert(result.selected==3 && result.reason==2);
    }
    // A confirmed late ACK advances the version; zero misses removes protection.
    queue[0]=job(3,98*ms,250,190,0);
    queue[1]=job(7,98500000,250,180,0);
    assert(choose(queue,2,at,finish,true).selected==3);
    queue[1]=job(7,98500000,170,0,1);
    assert(choose(queue,2,at,finish,true).selected==7);
    assert(choose(queue,2,at,100*ms,true).selected==3);
    // Equal cutoff and ready use tag, with the entire 60-aircraft queue.
    for (unsigned i=0;i<queue.size();++i)
        queue[i]=job(60-i,200*ms,250,190,0);
    assert(choose(queue,60,at,finish,true).selected==1);
    // Service jitter is not forecast as a guaranteed successful adoption.
    assert(fits(queue[0],at));
    queue[0].service=120*ms;
    assert(!fits(queue[0],at));
    std::cout<<"continuity dispatch cases passed\n";
}
