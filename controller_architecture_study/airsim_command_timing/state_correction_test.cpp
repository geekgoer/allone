#include "state_correction.hpp"
#include <cassert>
#include <iostream>

using namespace state_correction;

int oracle(const Options& options, int budget) {
    int best = 0;
    for (int code = 0; code < 64; ++code) {
        auto n = code;
        Slots masks{};
        int used = 0;
        for (int w = 0; w < 3; ++w, n /= 4) {
            const int aircraft = n % 4;
            if (aircraft == 3) continue;
            masks[aircraft] |= 1 << w;
            ++used;
        }
        if (used > budget) continue;
        int count = 0;
        for (int v = 0; v < 3; ++v)
            count += masks[v] != 0 && ((options[v] >> masks[v]) & 1);
        best = std::max(best, count);
    }
    return best;
}

int main() {
    const auto reading = observe(8., 1.4, 1.5, .4, 9.5, 1.);
    const auto mirrored = observe(8., -1.4, 1.5, -.4, 9.5, -1.);
    assert(reading == mirrored);
    const std::vector<Profile> profiles{{reading, 4|16}, {{1.1,.4,.42}, 16|2}};
    assert(classify(reading, profiles) == 16);
    auto uncertain = profiles;
    uncertain.push_back({reading, 1});
    assert(classify(reading, uncertain) == 0 && classify({{1.,1.,.4}}, profiles) == 0);
    assert(classify({{1.,.4,std::numeric_limits<double>::infinity()}}, profiles) == 0);
    assert(dose(0) == -1 && dose(1) == 0 && dose(16) == 1 && dose(32+64) == 2);
    const auto at_anchor = observe(7.75, 1.4, 1.5, .375, 9.5, 1., true);
    const auto downstream = observe(7.77, 1.405, 1.5, .375, 9.5, 1., true);
    assert(std::abs(at_anchor[1] - downstream[1]) < 1e-12);
    const std::vector<Profile> doses{{at_anchor, 16}, {{at_anchor[0], .416, at_anchor[2]}, 32}};
    assert(classify(at_anchor, doses) == 0);
    assert(classify(at_anchor, doses, aligned_radius) == 16);
    assert(classify({{at_anchor[0], .408, at_anchor[2]}}, doses, aligned_radius) == 0);

    int cases = 0;
    for (int a : {0,1,2,4,16,4+16,8,32,64,8+32,32+64})
        for (int b : {0,1,2,4,16,4+16,8,32,64,8+32,32+64})
            for (int c : {0,1,2,4,16,4+16,8,32,64,8+32,32+64})
                for (int budget = 0; budget <= 3; ++budget) {
                    const Options options{{a,b,c}};
                    const auto out = plan(options,{},0,budget);
                    assert(out.completed == oracle(options,budget));
                    ++cases;
                }

    // A has started; both A and B would need the last opportunity if B starts here.
    const Options contested{{8|32,64,16}};
    const Slots received{{1,0,0}};
    assert(greedy(contested,received,1,2,false) == 1);
    assert(greedy(contested,received,1,2,true) == 0);
    assert((plan(contested,received,1,2).recipients == Slots{{-1,0,2}}));

    // Window 0 was lost. The remainder of the fixed plan cannot complete A.
    const Options lost_first{{8,64,0}};
    const auto fixed = plan(lost_first,{},0,3);
    assert((fixed.recipients == Slots{{0,0,-1}}));
    const auto recovered = plan(lost_first,{},1,3);
    assert((recovered.recipients == Slots{{-1,1,1}}));
    // With only one more affordable inference, the single correction takes precedence.
    assert((plan(contested,{},1,1).recipients == Slots{{-1,-1,2}}));

    std::cout << cases << " independent device-budget comparisons passed\n";
}
