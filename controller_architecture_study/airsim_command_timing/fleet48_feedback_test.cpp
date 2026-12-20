#include "fleet48_feedback.hpp"
#include <cassert>
#include <iostream>
int main() {
    using namespace fleet48_feedback;
    Observation invalid{0,0,0,0,0,false};
    assert(!choose(0,invalid,.54,false) && choose(1,invalid,.54,false));
    assert(choose(2,invalid,.54,false) && !choose(3,invalid,.54,false));
    Observation approach{.79,1.6,0,.02,.02,true};
    assert(!choose(0,approach,.54,false) && choose(1,approach,.54,true));
    approach.ey=.12; approach.slope=.32;
    assert(choose(0,approach,.54,false));
    approach.ey=-.12; approach.slope=-.32;
    assert(choose(0,approach,.54,false));
    Observation exited{-.7,-.45,0,.1,-.25,true};
    assert(!choose(3,exited,.54,true));
    exited.slope=.25; assert(choose(3,exited,.54,true));
    std::cout<<"FLEET48_FEEDBACK_PASS\n";
}
