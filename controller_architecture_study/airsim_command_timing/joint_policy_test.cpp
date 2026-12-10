#include "joint_policy.hpp"
#include <cassert>

int main() {
    using namespace joint_policy;
    Pool pool{};
    pool[7]={8,950,1050,.02};
    pool[17]={18,1040,1140,.01};
    pool[5]={6,11760,11860,.0001};
    assert(choose(pool,.02,0.,.00001,13000,15000,15000).id==6);
    assert(choose(pool,.02,0.,.00001,13500,1000,15000).id==0);
    assert(choose(pool,.02,.5,.00001,13500,2000,2000,2200).id==8);
    assert(choose(pool,.02,.5,.00001,13500,2000,2000,2300).id==18);

    std::vector<Ready> order={{0,2000,14000,0,1.},{1,3000,15000,0,8.},{2,2000,16000,0,1.}};
    assert(dispatch_bounded(order,0)==1);
    order.push_back({3,4000,16500,0,1.});
    assert(dispatch_bounded(order,0)==0);
    order.back().due=18000;
    assert(dispatch_bounded(order,0)==1);
}
