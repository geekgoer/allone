#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fleet24 {
using Time=std::int64_t;
struct Slot {Time ready=0, due=0, service=0;};
struct Check {std::size_t end; Time finish; bool fits;};

// Absolute microseconds. Inactive slots retain their position in the calendar.
// 'ends' is the previously admitted completion time at each index.
template<class At>
Check check(const std::vector<Time>& ends, std::size_t first, std::size_t last_edit,
            Time finish, At at, std::vector<Time>& changes, bool stop_on_rejoin=true) {
    changes.clear();
    for (std::size_t i=first;i<ends.size();++i) {
        const Slot j=at(i);
        if (j.service) {
            finish=std::max(finish,j.ready)+j.service;
            if (finish>=j.due) return {i,finish,false};
        }
        changes.push_back(finish);
        if (stop_on_rejoin && i>=last_edit && finish<=ends[i]) return {i+1,finish,true};
    }
    return {ends.size(),finish,true};
}
}
