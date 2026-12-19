#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <queue>
#include <tuple>
#include <vector>

namespace admission_next2 {
using Time=std::int64_t;
constexpr Time ms=1'000'000;
constexpr Time delivery=6*ms;
constexpr Time validity=250*ms;
constexpr std::size_t lanes=60;
constexpr std::size_t max_jobs=320;

struct Profile {
    Time step=1'650'000, infer=1'400'000, ready=4*ms, slow_ready=9*ms;
    std::array<Time,6> margin{};
};
struct Job {
    unsigned tag=0, lane=0;
    Time release=0, ready=0, due=0;
    bool base=true, actual=false;
    unsigned b1=0, b2=0;
};
struct State {
    Time hold=0;
    unsigned version=0, misses=0, b1=0, b2=0;
    bool pending=false;
};
struct Snapshot {
    std::vector<Job> jobs;
    std::array<State,lanes> state{};
    Time now=0, available=0, horizon=0, finish=0;
    bool truncated=false;
};
struct Move {
    enum Kind { insert, promote, commit } kind;
    unsigned tag;
};
enum Reason { accepted, too_large, cannot_finish, new_base_loss, existing_debt,
              unsafe_donor, successor_loss, reserved_loss, stale, deadline, no_state,
              already_planning, unavailable_budget };
struct Verdict {
    Reason reason=too_large;
    unsigned donor=0, b1=0, b2=0, affected=0, debt=0, witness=0;
    Time slack=0, first_due=0, second_due=0, first_finish=0, second_finish=0;
    bool second_after_miss=false;
    std::uint64_t lane_mask=0;
};

struct Outcome { Time end=0, due=0, slack=0; };

// Predict at the time a task could enter the dispatcher, not when its sample was taken.
// Actual visible tasks retain their observed cutoff. A hypothetical completion may
// extend the hold only via a base update, using the earliest possible adoption.
inline std::vector<Outcome> timeline(const Snapshot& s, const Profile& p, unsigned exclude,
                                     unsigned first, bool slow) {
    const auto n=s.jobs.size();
    std::vector<Outcome> results(n);
    std::vector<std::size_t> by_ready;
    by_ready.reserve(n);
    const auto visible=[&](std::size_t i) {
        const auto& j=s.jobs[i];
        return j.actual ? j.ready : std::max(s.now,j.release+(slow ? p.slow_ready : p.ready));
    };
    for (std::size_t i=0;i<n;++i) if (s.jobs[i].tag!=exclude && s.jobs[i].tag!=first) by_ready.push_back(i);
    std::sort(by_ready.begin(),by_ready.end(),[&](auto i,auto j){
        return std::make_tuple(visible(i),s.jobs[i].tag)<std::make_tuple(visible(j),s.jobs[j].tag);
    });
    const auto after=[&](auto i,auto j){
        return std::make_tuple(s.jobs[i].due,visible(i),s.jobs[i].tag)>
               std::make_tuple(s.jobs[j].due,visible(j),s.jobs[j].tag);
    };
    std::priority_queue<std::size_t,std::vector<std::size_t>,decltype(after)> queue(after);
    std::array<Time,lanes> holds{}, adopted{};
    for (std::size_t i=0;i<holds.size();++i) holds[i]=s.state[i].hold;
    auto now=std::max(s.now,s.available);
    unsigned busy=0;
    const auto run=[&](std::size_t i) {
        const auto& j=s.jobs[i];
        const auto start=std::max({now,visible(i),adopted[j.lane]});
        auto due=j.due;
        if (holds[j.lane]) due=std::min(due,holds[j.lane]);
        const auto depth=start>now ? 0u : busy;
        const unsigned bucket=depth<1 ? 0 : depth<2 ? 1 : depth<4 ? 2 : depth<8 ? 3 : depth<16 ? 4 : 5;
        const auto end=start+p.infer+delivery+p.margin[bucket];
        results[i]={0,due,due-end};
        if (end>=due) {
            // Keep the nominal demand of future lanes even if the hold
            // prediction says that a lane will no longer publish usable input.
            if (!j.actual && end<j.due) { now=start+p.step; busy=depth+1; }
            return;
        }
        results[i].end=end;
        now=start+p.step;
        busy=depth+1;
        adopted[j.lane]=end;
        if (j.base && (!holds[j.lane] || j.release+validity>holds[j.lane])) holds[j.lane]=j.release+validity;
    };
    if (first) for (std::size_t i=0;i<n;++i) if (s.jobs[i].tag==first) { run(i); break; }
    std::size_t k=0;
    while (k<by_ready.size() || !queue.empty()) {
        if (queue.empty() && visible(by_ready[k])>now) { now=visible(by_ready[k]); busy=0; }
        while (k<by_ready.size() && visible(by_ready[k])<=now) queue.push(by_ready[k++]);
        const auto next=queue.top();
        queue.pop();
        run(next);
    }
    return results;
}

inline Verdict compare(const Snapshot& s, const Profile& p, Move move, bool slow=false) {
    Verdict v;
    if (s.truncated || s.jobs.size()>max_jobs) return v;
    const auto find=[&](unsigned tag){
        return std::size_t(std::find_if(s.jobs.begin(),s.jobs.end(),[&](const Job& j){return j.tag==tag;})-s.jobs.begin());
    };
    const auto target=find(move.tag);
    if (target==s.jobs.size()) return v;
    const bool insert=move.kind!=Move::promote;
    const auto before=timeline(s,p,insert ? move.tag : 0,0,slow);
    const auto after=timeline(s,p,0,move.kind==Move::insert ? 0 : move.tag,slow);
    v.slack=after[target].slack;
    if (!after[target].end) {v.reason=cannot_finish; v.witness=move.tag; return v;}
    if (!insert && before[target].end) {v.reason=existing_debt; return v;}
    for (std::size_t i=0;i<s.jobs.size();++i) {
        const auto& j=s.jobs[i];
        if (i==target || j.due>s.horizon) continue;
        if (j.base && !before[i].end) ++v.debt;
        if (!before[i].end || (after[i].end && after[i].end<=before[i].end)) continue;
        ++v.affected;
        v.lane_mask|=std::uint64_t(1)<<j.lane;
        const auto& st=s.state[j.lane];
        if (!after[i].end) {
            v.witness=j.tag;
            v.slack=std::min(v.slack,after[i].slack);
            if (!j.base || j.tag==st.b1 || j.tag==st.b2) {v.reason=reserved_loss; return v;}
            if (insert || v.donor) {v.reason=new_base_loss; return v;}
            if (!st.hold || !st.version || st.pending || st.b1 || st.b2 || st.misses || !j.actual) {
                v.reason=unsafe_donor; return v;
            }
            v.donor=j.tag; v.b1=j.b1; v.b2=j.b2;
        }
    }
    if (v.donor) {
        const auto i=find(v.donor);
        const auto hold=s.state[s.jobs[i].lane].hold;
        const auto b1=find(v.b1), b2=find(v.b2);
        if ((v.b1 && b1==s.jobs.size()) || (v.b2 && b2==s.jobs.size())) return v;
        if (v.b1) {
            v.first_due=std::min(after[b1].due,hold);
            v.first_finish=after[b1].end;
            v.slack=std::min(v.slack,v.first_due-v.first_finish);
        }
        if (v.b2) {
            v.second_due=after[b2].due;
            v.second_finish=after[b2].end;
            v.second_after_miss=v.second_finish && v.second_finish<hold;
            v.slack=std::min(v.slack,v.second_due-v.second_finish);
        }
        if ((!v.b1 && hold<s.finish) || (v.b1 && (!v.first_finish || v.first_finish>=v.first_due)) ||
            (!v.b2 && v.b1 && s.jobs[b1].release+validity<s.finish) ||
            (v.b2 && (!v.second_finish || v.second_finish>=v.second_due))) {
            v.reason=successor_loss; v.witness=!v.first_finish || v.first_finish>=v.first_due ? v.b1 : v.b2; return v;
        }
    }
    v.reason=accepted;
    return v;
}
}
