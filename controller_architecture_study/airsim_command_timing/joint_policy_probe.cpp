// Offline probe for the exact chooser and dispatcher used by the PS.
#include "joint_policy.hpp"
#include <cassert>
#include <iostream>
#include <string>
int main() {
    using namespace joint_policy;
    std::array<Pool,6> pools{};
    for (auto& p:pools) for (auto& m:p)
        if (!(std::cin>>m.id>>m.api>>m.service>>m.mse)) return 2;
    std::string kind;
    // One upgrade can fit while the midpoint cannot; a dominated upgrade never wins.
    Pool demo{};
    for (auto& m:demo) m={18,3000,4000,.01};
    demo[0]={5,100,150,1.}; demo[1]={12,180,240,.2};
    assert(choose(demo,1.,0.,.04,180,1000,1000).id==12);
    assert(choose(demo,1.,2.,.04,200,1000,1000).calls==2);
    assert(choose(demo,1.,2.,.04,200,1000,100).calls==1);
    assert(!choose(demo,1.,0.,.04,90,1000,1000).calls);
    std::array<Ready,3> ready{{{0,800,9000,0,1.},{1,250,10000,20,5.},{}}};
    assert(dispatch(ready,2,0)==1);
    ready[0].due=6900;
    assert(dispatch(ready,2,0)==0);
    while (std::cin>>kind) {
        if (kind=="state") {
            int g,room,endpoint,midpoint;
            double growth,price;
            if (!(std::cin>>g>>growth>>price>>room>>endpoint>>midpoint) || g<0 || g>=6) return 3;
            auto c=choose(pools[g],pools[g][4].mse,growth,price,room,endpoint,midpoint);
            std::cout<<c.id<<" "<<c.calls<<" "<<c.cost<<std::endl;
        } else if (kind=="ready") {
            int count;
            std::int64_t now;
            if (!(std::cin>>count>>now) || count<1 || count>3) return 3;
            for (int i=0;i<count;++i) {
                auto& r=ready[i];
                if (!(std::cin>>r.owner>>r.service>>r.due>>r.visible>>r.weight)) return 3;
            }
            std::cout<<dispatch(ready,count,now)<<std::endl;
        } else return 4;
    }
}
