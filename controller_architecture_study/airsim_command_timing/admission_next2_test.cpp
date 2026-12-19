#include "admission_next2.hpp"

#include <cassert>
#include <iostream>

using namespace admission_next2;

int main() {
    const Profile p{2*ms,ms,4*ms,6*ms,{}};
    Snapshot s;
    s.now=s.available=100*ms; s.horizon=380*ms; s.finish=320*ms;
    s.state[0]={290*ms,100,0,0,0,false};
    s.state[1]={108*ms,90,1,0,0,false};
    s.jobs={{1,0,95*ms,97*ms,108*ms,true,true,3,4},
            {2,1,96*ms,98*ms,108*ms,true,true,0,0},
            {3,0,205*ms,0,240*ms,true,false,4,0},
            {4,0,311*ms,0,345*ms,true,false,0,0}};
    auto v=compare(s,p,{Move::promote,2});
    assert(v.reason==accepted && v.donor==1 && v.b1==3 && v.b2==4 && !v.second_after_miss);
    assert(v.first_finish==216*ms && v.second_finish==322*ms);
    s.jobs[3].due=322*ms;
    assert(compare(s,p,{Move::promote,2}).reason==successor_loss); // equality cannot pass
    s.jobs[3].due=345*ms;
    s.state[0].b1=3;
    assert(compare(s,p,{Move::promote,2}).reason==unsafe_donor); // repeated sacrifice
    s.state[0].b1=0;
    s.state[0].pending=true;
    assert(compare(s,p,{Move::promote,2}).reason==unsafe_donor); // unconfirmed/late ACK
    s.state[0].pending=false;
    s.state[0].misses=1;
    assert(compare(s,p,{Move::promote,2}).reason==unsafe_donor);
    s.state[0].misses=0;
    s.state[0].hold=215*ms;
    assert(compare(s,p,{Move::promote,2}).reason==new_base_loss); // b1 itself now loses its renewal
    s.state[0].hold=290*ms;
    s.jobs[1].base=false;
    assert(compare(s,p,{Move::commit,2}).reason==new_base_loss); // no base sacrificed for an extra
    s.jobs[1].due=112*ms;
    s.state[1].hold=112*ms;
    assert(compare(s,p,{Move::insert,2}).reason==accepted);
    s.jobs.push_back({5,2,96*ms,99*ms,112*ms,false,true,0,0});
    s.jobs[1].due=s.jobs[4].due=110*ms;
    assert(compare(s,p,{Move::insert,5}).reason!=accepted); // the first extra owns the only slot
    s.jobs.pop_back(); // a refused opportunity never becomes a required successor
    s.jobs[1].base=true;
    s.jobs[1].due=108*ms;
    s.state[1].hold=108*ms;
    s.jobs[2].due=217*ms;
    assert(compare(s,p,{Move::promote,2},true).reason==new_base_loss);
    s.truncated=true;
    assert(compare(s,p,{Move::promote,2}).reason==too_large);
    std::cout << "next2 admission and successor cases passed\n";
}
