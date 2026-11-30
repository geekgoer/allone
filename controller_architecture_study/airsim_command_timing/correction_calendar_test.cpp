#include "correction_calendar.hpp"
#include <cassert>
#include <iostream>

using namespace corrections;
namespace {
const Costs costs{367,1596,3559};
const Table nominal = plan(0, {{-1,-1,-1}}, {{0,0,0}}, costs.cap, costs);

// Independent oracle for completed sequences. Bit k means actual update in window k.
int complete(int v, int mask) {
    if (v == 0) return mask == 3 || mask == 5;
    if (v == 1) return mask == 5 || mask == 6;
    return mask == 2 || mask == 4;
}

int score(const Table& table, int active) {
    PairState masks{};
    for (int w = 0; w < 3; ++w)
        if (table[w].vehicle >= 0) masks[table[w].vehicle] |= 1 << w;
    int count = 0;
    for (int v = 0; v < 3; ++v)
        if ((active & (1<<v)) && complete(v,masks[v])) ++count;
    return count;
}

int oracle(int active, int cap) {
    int best = 0;
    // Base four encodes 3 recipients or idle in each of 3 windows.
    for (int code = 0; code < 64; ++code) {
        Table t{};
        int cost = 0, n = code;
        for (auto& a : t) {
            int v = n%4; n /= 4;
            if (v != 3) { a = {v,5}; cost += costs.small; }
        }
        if (cost <= cap) best = std::max(best,score(t,active));
    }
    return best;
}

Table replay(const std::string& arm, int active, int available, int first_extra) {
    PairState state{}, release{};
    for (int v = 0; v < 3; ++v) state[v] = (active & (1<<v)) ? pair_unstarted : pair_finished;
    Table delivered{};
    int spent = 0;
    for (int w = 0; w < 3; ++w) {
        auto d = decide(arm,w,state,release,spent,costs,nominal);
        auto a = d.action;
        if (a.vehicle < 0) continue;
        assert(release[a.vehicle] <= w && spent+costs.guard(a.model) <= costs.cap);
        assert(arm == "joint" || d.period == 1);
        release[a.vehicle] = w+d.period;
        if (!(available & (1<<w))) continue;
        spent += costs.guard(a.model) + (w == 0 ? first_extra : 0);
        delivered[w] = a;
        if (pair_due(a.vehicle,state[a.vehicle],w,true) >= 0) pair_record(state,a.vehicle,w);
    }
    return delivered;
}
}

int main() {
    assert(nominal[0].vehicle == 0 && nominal[1].vehicle == 0 && nominal[2].vehicle == 2);
    assert(nominal[0].model == 11 && nominal[1].model == 11 && nominal[2].model == 5);
    int searched = 0, replays = 0;
    for (int mask = 0; mask < 8; ++mask) {
        PairState state{};
        for (int v = 0; v < 3; ++v) state[v] = (mask & (1<<v)) ? pair_unstarted : pair_finished;
        for (int cap : {0,366,367,734,1101,1596,1963,3192,3559,4788}) {
            assert(score(plan(0,state,{{0,0,0}},cap,costs),mask) == oracle(mask,cap));
            ++searched;
        }
        for (int supply = 0; supply < 8; ++supply)
            for (const auto arm : {"static","order","order11","order5","joint","lock_T","local"})
                for (int overrun : {0,5000}) {
                    const auto t = replay(arm,mask,supply,overrun);
                    if (overrun && t[0].vehicle >= 0) assert(t[1].vehicle < 0 && t[2].vehicle < 0);
                    if (std::string(arm) == "local") assert(score(t,mask) == 0);
                    ++replays;
                }
    }
    const auto quiet_a = replay("joint",6,7,0);
    assert(quiet_a[0].vehicle == 1 && quiet_a[1].vehicle == 2 && quiet_a[2].vehicle == 1);
    assert(quiet_a[0].model == 11 && quiet_a[1].model == 5 && quiet_a[2].model == 11);
    assert(period_slots(nominal,0) == 1 && period_slots(quiet_a,0) == 2);
    // Lost first attempt: the committed 250 ms period prevents B from retrying at 125 ms.
    assert(replay("joint",6,6,0)[1].vehicle != 1);
    assert(replay("lock_T",6,6,0)[1].vehicle == 1);
    std::cout << searched << " oracle comparisons, " << replays << " three-window replays passed\n";
}
