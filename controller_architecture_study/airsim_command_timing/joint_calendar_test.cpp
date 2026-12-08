#include "joint_live.hpp"
#include "deferred_recheck.hpp"
#include <cassert>
#include <chrono>
#include <iostream>
#include <random>

using namespace joint18;
using Clock=std::chrono::steady_clock;

std::vector<Job> baseline(unsigned length=30) {
    std::vector<Job> jobs;
    for (unsigned i=0;i<length;++i) {
        const Time release=Time(i/3)*180000+(i%3)*23000;
        jobs.push_back({i+1,int(i%3),5,int(i%3),release,0,release+response,82,100});
    }
    return jobs;
}

int main() {
    const State old{94,94,13500,13000}, ack_only{94,97,13500,13000}, fresh{97,97,16000,15800};
    const Transition transition{4,94,97,13500,100000};
    assert(transition.check(old,17000,true)=="waiting_ack");
    assert(transition.check(ack_only,17000,true)=="waiting_matching_sample");
    assert(transition.check(fresh,17000,false)=="demand_vanished");
    assert(transition.check(fresh,17000,true)=="ready");
    assert(transition.check({98,98,16000,15800},17000,true)=="unexpected_version");
    assert(transition.check(fresh,99000,true)=="published_or_late");
    assert(transition.check(fresh,55000,true)=="waiting_matching_sample");
    const Recheck review{97,18000,100000};
    assert(std::string(review.action(old,97,17000,23000))=="wait");
    assert(std::string(review.action(old,97,18000,23000))=="read");
    assert(std::string(review.action(old,97,18000,20000))=="no_gap");
    assert(std::string(review.action(ack_only,97,18000,23000))=="read");
    assert(std::string(review.action(fresh,97,18000,19000))=="reuse");
    assert(std::string(review.action(fresh,98,18000,23000))=="superseded");
    assert(std::string(review.action({98,98,16000,15800},97,18000,23000))=="superseded");
    assert(std::string(review.action(fresh,97,99000,120000))=="expired");

    Calendar c(baseline());
    c.publish(1);
    auto variants=candidates(c,c.at(1),0,9,107,220,15000,18000);
    auto get=[&](const std::string& n)->Plan {
        for (auto& v:variants) if (v.action==n) return v.plan;
        throw std::logic_error("candidate missing");
    };
    auto combined=get("T+c");
    assert(combined.why.empty() && combined.patch.at(4).release==165000);
    assert(combined.patch.at(7).release==330000 && c.full_check(combined.patch));
    std::array<State,3> samples{{fresh,{},{}}};
    std::array<std::uint64_t,3> expected{{97,0,0}};
    assert(c.commit(combined,samples,expected,19000,c.remaining())=="device_budget");
    auto surplus=c.remaining()+51;
    assert(c.commit(combined,samples,{{94,0,0}},19000,surplus)=="missing_matching_state");
    const auto saved=get("c");
    assert(c.commit(combined,samples,expected,19000,surplus)=="installed");
    assert(c.at(7).model==9 && c.at(10).model==5);
    assert(c.commit(saved,samples,expected,19000,surplus)=="reservation_changed");
    c.publish(4);
    auto again=c.at(7);
    again.model=12;
    again.api=220;
    again.service=245;
    const auto second=c.prepare({{7,again}},174000);
    samples[0]={100,100,173000,170000}; expected[0]=100;
    assert(c.commit(second,samples,expected,174000,c.remaining()+200)=="installed");
    assert(c.at(7).model==12 && c.at(10).model==5);
    auto moved=c.at(8);
    moved.release=c.at(7).start;
    const auto collision=c.prepare({{8,moved}},180000);
    assert(collision.owners.size()==2 && collision.patch.count(7));
    assert(c.full_check(collision.patch)==collision.why.empty());
    assert(c.commit(collision,samples,expected,181000,c.remaining()+200)=="missing_matching_state" ||
           !collision.why.empty());

    auto simultaneous=baseline();
    simultaneous[4].release=simultaneous[3].release;
    Calendar dispatch(simultaneous);
    auto swapped=candidates(dispatch,dispatch.at(2),4,5,82,100,0,50000);
    assert(swapped.size()==1 && swapped[0].action=="sigma");
    assert(swapped[0].plan.owners.size()==2 &&
        swapped[0].plan.patch.at(5).start<swapped[0].plan.patch.at(4).start);
    assert(dispatch.full_check(swapped[0].plan.patch));

    std::mt19937 rng(71207);
    int compared=0, local_pass=0, full_pass=0;
    std::vector<long long> local,full;
    for (int i=0;i<9000;++i) {
        Calendar trial(baseline());
        auto j=trial.at(4+rng()%20);
        j.release+=int(rng()%100001)-50000;
        j.service+=rng()%19000;
        const auto l=Clock::now();
        auto p=trial.prepare({{j.id,j}},1500);
        const auto f=Clock::now();
        if (p.patch.empty()) continue;
        const bool global=trial.full_check(p.patch);
        const auto end=Clock::now();
        local.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(f-l).count());
        full.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end-f).count());
        ++compared;
        local_pass+=p.why.empty();
        full_pass+=global;
        assert(global || !p.why.empty());
    }
    std::sort(local.begin(),local.end()); std::sort(full.begin(),full.end());
    std::cout<<"compared="<<compared<<" local_pass="<<local_pass<<" full_pass="<<full_pass
             <<" local_median_ns="<<local[local.size()/2]<<" full_median_ns="<<full[full.size()/2]<<'\n';
    assert(compared>3000);

    // Same candidate and independent whole-table scan with a full-horizon calendar.
    Calendar horizon(baseline(402));
    local.clear(); full.clear();
    for (int i=0;i<3000;++i) {
        auto j=horizon.at(4+rng()%390);
        j.release+=int(rng()%100001)-50000;
        const auto begin=Clock::now();
        const auto p=horizon.prepare({{j.id,j}},1500);
        const auto unchecked=Clock::now();
        assert(p.patch.empty() || horizon.full_check(p.patch)==p.why.empty());
        const auto done=Clock::now();
        if (p.patch.empty()) continue;
        local.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(unchecked-begin).count());
        full.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(done-unchecked).count());
    }
    std::sort(local.begin(),local.end()); std::sort(full.begin(),full.end());
    assert(local.size()>2900);
    std::cout<<"horizon=402 compared="<<local.size()
             <<" local_p50_ns="<<local[local.size()/2]<<" local_p99_ns="<<local[local.size()*99/100]
             <<" full_p50_ns="<<full[full.size()/2]<<" full_p99_ns="<<full[full.size()*99/100]<<'\n';
}
