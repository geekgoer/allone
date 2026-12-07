#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace joint18 {
using Time = std::int64_t;  // microseconds on the PS monotonic clock relative to origin
const Time response=55000, freshness=36000, hold=250000;
const Time preparation=7000, delivery=6000, commit_guard=1000;
const std::size_t impact_limit=12;

struct Job {
    unsigned id=0;
    int vehicle=0, model=0, priority=0;
    Time release=0, start=0, due=0, api=0, service=0;
    Time end() const { return start+preparation+service+delivery; }
};
using Edit = std::map<unsigned,Job>;
using Order = std::map<std::pair<Time,int>,unsigned>;

struct Plan {
    Edit patch;
    std::set<int> owners;
    std::map<int,Time> first_start;
    std::string why;
    std::uint64_t revision=0;
    Time expires=0, extra_api=0;
};

struct State {
    std::uint64_t command=0, acknowledged=0;
    Time sample=0, adopted=0;
};

inline bool matches(const State& state, std::uint64_t expected, Time now) {
    return expected && state.command==expected && state.acknowledged==expected &&
        state.adopted<=state.sample && state.sample<=now && now-state.sample<=freshness;
}

class Calendar {
    Edit rows_;
    Order ordered_;
    std::map<unsigned,std::pair<unsigned,unsigned>> neighbors_;
    std::set<unsigned> published_;
    std::uint64_t revision_=0;
    Time remaining_=0;

    const Job& from(unsigned id, const Edit& changed) const {
        const auto c=changed.find(id);
        return c==changed.end() ? rows_.at(id) : c->second;
    }
    bool linked(unsigned prev, unsigned next, const Edit& changed) const {
        if (!prev || !next) return true;
        const auto &a=from(prev,changed), &b=from(next,changed);
        return a.release<b.release && a.end()<=b.start && b.end()-a.start<=hold;
    }
    bool deadline(const Job& j) const {
        return j.release<=j.start && j.end()<=std::min(j.due,j.start+freshness);
    }
    void insert(const Job& j) {
        if (!ordered_.emplace(std::make_pair(j.start,j.priority),j.id).second)
            throw std::invalid_argument("duplicate executor slot");
    }
public:
    explicit Calendar(const std::vector<Job>& ordered) {
        std::array<unsigned,3> prev{};
        Time cursor=0;
        for (auto j:ordered) {
            if (!j.id || !rows_.emplace(j.id,j).second || j.vehicle<0 || j.vehicle>=3 ||
                j.api<=0 || j.service<j.api)
                throw std::invalid_argument("invalid joint calendar job");
            j.start=std::max(cursor,j.release);
            rows_.at(j.id)=j;
            neighbors_[j.id]={prev[j.vehicle],0};
            if (prev[j.vehicle]) neighbors_[prev[j.vehicle]].second=j.id;
            prev[j.vehicle]=j.id;
            insert(j);
            cursor=j.end();
            remaining_+=j.api;
        }
        if (!full_check({})) throw std::invalid_argument("baseline calendar misses modeled limits");
    }
    const Job& at(unsigned id) const { return rows_.at(id); }
    unsigned after(unsigned id) const { return neighbors_.at(id).second; }
    Time remaining() const { return remaining_; }
    Order::const_iterator begin() const { return ordered_.begin(); }
    Order::const_iterator end() const { return ordered_.end(); }

    unsigned next(Time now) const {
        // Only used on the next few entries after the current job.
        auto it=ordered_.lower_bound({now,0});
        for (;it!=ordered_.end();++it)
            if (!published_.count(it->second)) return it->second;
        return 0;
    }
    void publish(unsigned id) {
        if (!published_.insert(id).second) throw std::logic_error("job published twice");
        remaining_-=at(id).api;
    }

    bool full_check(const Edit& edits) const {
        std::vector<Job> all;
        for (const auto& r:rows_) all.push_back(from(r.first,edits));
        std::sort(all.begin(),all.end(),[](const Job& a,const Job& b){return a.start<b.start;});
        std::array<const Job*,3> last{};
        const Job* prev=nullptr;
        for (const auto& j:all) {
            if (j.start<j.release || j.end()>j.due || j.end()-j.start>freshness ||
                (prev && prev->end()>j.start)) return false;
            const auto p=last[j.vehicle];
            if (p && (p->release>=j.release || p->end()>j.start || j.end()-p->start>hold))
                return false;
            last[j.vehicle]=&j;
            prev=&j;
        }
        return true;
    }

    Plan prepare(Edit changed, Time now) const {
        Plan p;
        p.revision=revision_;
        for (const auto& r:changed) {
            const auto& before=at(r.first);
            const auto& after=r.second;
            if (before.id!=after.id || before.vehicle!=after.vehicle || after.api<=0 || after.service<after.api) {
                p.why="identity_or_cost"; return p;
            }
        }
        while (!changed.empty() && changed.size()<=impact_limit) {
            std::vector<Job> list;
            for (const auto& r:changed) list.push_back(r.second);
            std::sort(list.begin(),list.end(),[](const Job& a,const Job& b) {
                return std::tie(a.release,a.priority,a.id)<std::tie(b.release,b.priority,b.id);
            });
            Edit complete, collisions;
            Time cursor=now+commit_guard;
            for (auto j:list) {
                if (published_.count(j.id) || std::min(j.release,at(j.id).release)<=now+commit_guard) {
                    p.why="published_or_late"; return p;
                }
                // All three stages share the single releasing executor in this pilot.
                j.start=std::max(cursor,j.release);
                cursor=j.end();
                complete.emplace(j.id,j);
                auto it=ordered_.lower_bound({j.start,0});
                if (it!=ordered_.begin()) --it;
                for (;it!=ordered_.end() && it->first.first<j.end();++it) {
                    const auto& old=at(it->second);
                    if (!changed.count(old.id) && old.end()>j.start)
                        collisions.emplace(old.id,old);
                }
            }
            if (!collisions.empty()) {
                changed.insert(collisions.begin(),collisions.end());
                continue;
            }
            p.patch=std::move(complete);
            p.expires=p.patch.begin()->second.release;
            bool different=false;
            for (const auto& r:p.patch) {
                const auto& j=r.second;
                const auto& old=at(j.id);
                const auto n=neighbors_.at(j.id);
                p.expires=std::min({p.expires,j.release,old.release,j.start,old.start});
                p.owners.insert(j.vehicle);
                auto inserted=p.first_start.emplace(j.vehicle,j.start);
                inserted.first->second=std::min(inserted.first->second,j.start);
                p.extra_api+=j.api-old.api;
                different=different || std::tie(j.release,j.start,j.model,j.priority)!=
                    std::tie(old.release,old.start,old.model,old.priority);
                if (!deadline(j) || !linked(n.first,j.id,p.patch) || !linked(j.id,n.second,p.patch))
                    p.why="deadline_or_hold";
            }
            if (!different) p.why="unchanged";
            return p;
        }
        p.why=changed.empty() ? "unchanged" : "propagation_limit";
        return p;
    }

    std::string commit(const Plan& p, const std::array<State,3>& states,
                       const std::array<std::uint64_t,3>& expected, Time now, Time room) {
        if (!p.why.empty()) return p.why;
        if (p.patch.empty()) return "unchanged";
        if (revision_!=p.revision) return "reservation_changed";
        if (now+commit_guard>=p.expires) return "published_or_late";
        if (room<remaining_+p.extra_api) return "device_budget";
        for (const auto& r:p.patch)
            if (published_.count(r.first)) return "published_or_late";
        for (const int owner:p.owners) {
            const auto& s=states[owner];
            if (!matches(s,expected[owner],now)) return "missing_matching_state";
            // Unchanged normal updates before the affected interval bridge this
            // gap. Require the currently held command to reach the next slot.
            auto next_slot=p.first_start.at(owner);
            for (const auto& r:p.patch) {
                if (r.second.vehicle!=owner || r.second.start!=next_slot) continue;
                const unsigned prev=neighbors_.at(r.first).first;
                const Job* bridge=prev && !published_.count(prev) ? &at(prev) : nullptr;
                if ((bridge ? bridge->end() : r.second.end())-s.adopted>hold)
                    return "current_hold";
            }
        }
        for (const auto& r:p.patch) {
            const auto& old=at(r.first);
            ordered_.erase({old.start,old.priority});
        }
        for (const auto& r:p.patch) {
            rows_.at(r.first)=r.second;
            insert(r.second);
        }
        remaining_+=p.extra_api;
        ++revision_;
        return "installed";
    }
};

// Keep the plan's planned normal command separate from the command that was
// observed while preparing it. Neither version identifies the edited task.
struct Transition {
    unsigned edited_job=0;
    std::uint64_t observed=0, expected=0;
    Time prepared=0, expires=0;

    std::string check(const State& sample, Time at, bool need) const {
        if (at+commit_guard>=expires) return "published_or_late";
        if (sample.command>expected || sample.acknowledged>expected) return "unexpected_version";
        if (sample.acknowledged!=expected) return "waiting_ack";
        if (sample.command!=expected || !matches(sample,expected,at)) return "waiting_matching_sample";
        return need ? "ready" : "demand_vanished";
    }
};
}  // namespace joint18
