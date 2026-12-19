#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>

namespace continuity_dispatch {
using Time = std::int64_t;
constexpr Time ms = 1000000;
constexpr Time delivery = 6*ms;
constexpr Time input = 24*ms;
constexpr std::size_t max_visible = 60;

struct Job {
    unsigned tag;
    Time ready, due, service, hold, successor;
    unsigned misses;
};

struct Choice {
    unsigned edf=0, selected=0, critical=0, displaced=0;
    unsigned reason=0; // 0 EDF, 1 protected, 2 another job at risk.
    unsigned boundary=0;
};

inline bool fits(const Job& job, Time start) {
    return start+job.service+delivery<job.due;
}

inline bool critical(const Job& job, Time finish) {
    return job.hold && job.misses &&
           (job.successor ? job.successor>=job.hold : job.hold<finish);
}

inline Choice choose(std::array<Job,max_visible>& jobs, std::size_t count, Time now,
                     Time finish, bool protect) {
    Choice result;
    if (!count) return result;
    std::sort(jobs.begin(),jobs.begin()+count,[](const Job& a,const Job& b) {
        return std::tie(a.due,a.ready,a.tag)<std::tie(b.due,b.ready,b.tag);
    });
    std::array<bool,max_visible> on_time{};
    Time predicted=now;
    std::size_t candidate=count;
    const auto risk_rank=[](const Job& j) {
        return std::make_tuple(j.due-j.service-delivery,j.hold,j.tag);
    };
    for (std::size_t i=0;i<count;++i) {
        const auto& j=jobs[i];
        if (!fits(j,now)) continue;
        if (!result.edf) result.selected=result.edf=j.tag;
        if (!protect) break;
        const bool last=critical(j,finish);
        if (j.hold && j.successor && j.successor<j.hold && j.successor+j.service+delivery>=j.hold)
            ++result.boundary;
        if (fits(j,predicted)) {
            on_time[i]=true;
            predicted+=j.service;
        } else if (last && (candidate==count || risk_rank(j)<risk_rank(jobs[candidate]))) {
            candidate=i;
        }
    }
    if (candidate==count) return result;
    const auto& proposed=jobs[candidate];
    result.critical=proposed.tag;
    predicted=now+proposed.service;
    for (std::size_t i=0;i<count;++i) {
        if (i==candidate) continue;
        const auto& peer=jobs[i];
        if (fits(peer,predicted)) predicted+=peer.service;
        else if (on_time[i]) {
            if (result.displaced || critical(peer,finish) || !peer.hold || peer.misses>1 ||
                !peer.successor || peer.successor+input+peer.service+delivery>=peer.hold) {
                result.reason=2;
                return result;
            }
            result.displaced=peer.tag;
        }
    }
    result.reason=1;
    result.selected=proposed.tag;
    return result;
}
}
