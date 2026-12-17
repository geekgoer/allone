#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

namespace hetero {
using Time=std::int64_t;
struct Charge {int release_ms; Time service_us;};

// Each millisecond is a possible window start; a release belongs to
// [start,start+width). Service is counted once regardless of job class.
class DeviceWindows {
    struct Window {int width; Time cap; std::vector<Time> demand;};
    std::array<Window,2> windows_;
    static int first(int release,int width) {return std::max(0,release-width+1);}
public:
    DeviceWindows(int horizon,Time short_cap,Time long_cap)
        : windows_{{{45,short_cap,std::vector<Time>(horizon)},
                    {100,long_cap,std::vector<Time>(horizon)}}} {}

    void apply(Charge edit) {
        if (!edit.service_us) return;
        for (auto& w:windows_)
            for (int k=first(edit.release_ms,w.width);k<=edit.release_ms;++k)
                w.demand[k]+=edit.service_us;
    }

    bool allows(Charge a,Charge b,int now_ms,const std::vector<Charge>& carry) const {
        for (const auto& w:windows_) {
            const int low=first(std::min(a.release_ms,b.release_ms),w.width);
            const int high=std::max(a.release_ms,b.release_ms);
            for (int k=low;k<=high;++k) {
                const auto inside=[&](int r) {return k<=r && r<k+w.width;};
                const Time added=(inside(a.release_ms)?a.service_us:0)+(inside(b.release_ms)?b.service_us:0);
                if (added<=0 || k+w.width<=now_ms) continue;
                Time outstanding=0;
                for (const auto& c:carry) if(c.release_ms<k)
                    outstanding+=c.service_us;
                if (w.demand[k]+added+outstanding>w.cap) return false;
            }
        }
        return true;
    }
};

// The worker reserves one start before any supplementary RPC. Reservations
// survive rejection, since the CPU work has already been started.
class PlanningStarts {
    std::deque<Time> starts_;
    std::deque<std::pair<Time,Time>> finished_;
    unsigned short_limit_,long_limit_,parallel_,in_flight_=0;
public:
    PlanningStarts(unsigned short_limit,unsigned long_limit,unsigned parallel)
        : short_limit_(short_limit),long_limit_(long_limit),parallel_(parallel) {}
    const char* reject(Time t) {
        while (!starts_.empty() && starts_.front()<=t-100000) starts_.pop_front();
        while (!finished_.empty() && finished_.front().first<=t-100000) finished_.pop_front();
        Time short_lock=0,long_lock=0;
        for (const auto& v:finished_) {
            long_lock+=v.second;
            if (v.first>t-45000) short_lock+=v.second;
        }
        const auto in_short=starts_.end()-std::upper_bound(starts_.begin(),starts_.end(),t-45000);
        if (in_flight_>=parallel_) return "parallel";
        if (starts_.size()>=long_limit_ || in_short>=short_limit_) return "start_count";
        if (short_lock>=3500 || long_lock>=7000) return "lock_time";
        return nullptr;
    }
    bool acquire(Time t) {
        if (reject(t)) return false;
        ++in_flight_;
        starts_.push_back(t);
        return true;
    }
    void release(Time at=0,Time held=0) {
        --in_flight_;
        if (held>0) finished_.emplace_back(at,held);
    }
};
}
