#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

// Time and costs in microseconds, error in normalized teacher-output MSE.
namespace joint_policy {
struct Model {
    int id=0, api=0, service=0;
    double mse=0.;
};
using Pool=std::array<Model,18>;
struct Choice {
    int id=0, calls=0, cost=0;
    double score=std::numeric_limits<double>::infinity();
};
inline Choice choose(const Pool& pool, double normalizer, double growth_mps, double price,
                     int room_us, int endpoint_service_us, int midpoint_service_us,
                     int shared_service_us=std::numeric_limits<int>::max()) {
    Choice best;
    for (const auto& m:pool) for (int n:{1,2}) {
        if (!m.id || n*m.api>room_us || m.service>endpoint_service_us ||
            (n==2 && (m.service>midpoint_service_us || 2*m.service>shared_service_us))) continue;
        const double drift=growth_mps*(.180/n)/.08;
        const double score=m.mse/normalizer+drift*drift+price*n*m.api/100.;
        if (std::make_tuple(score,n*m.api,n,m.id)<std::make_tuple(best.score,best.cost,best.calls,best.id))
            best={m.id,n,n*m.api,score};
    }
    return best;
}

struct Ready {
    int owner=0, service=0;
    std::int64_t due=0, visible=0;
    double weight=1.;
};
// At most three ready requests. Among on-time orders reduce weighted
// completion delay. Preserve earliest deadline order on a tie or overload.
inline int dispatch(std::array<Ready,3> list, int count, std::int64_t now) {
    std::sort(list.begin(),list.begin()+count,[](const Ready& a,const Ready& b) {
        return std::tie(a.due,a.visible,a.owner)<std::tie(b.due,b.visible,b.owner);
    });
    int first=list[0].owner;
    double best=std::numeric_limits<double>::infinity();
    std::array<int,3> order{{0,1,2}};
    do {
        int elapsed=0;
        double loss=0.;
        bool fits=true;
        for (int i=0;i<count;++i) {
            const auto& r=list[order[i]];
            elapsed+=r.service;
            if (now+elapsed+6000>=r.due) {fits=false; break;}
            loss+=r.weight*elapsed;
        }
        if (fits && loss<best) {best=loss; first=list[order[0]].owner;}
    } while (std::next_permutation(order.begin(),order.begin()+count));
    return first;
}

// EDF and at most three alternatives. Every order includes all ready jobs.
inline int dispatch_bounded(std::vector<Ready>& list, std::int64_t now) {
    std::sort(list.begin(),list.end(),[](const Ready& a,const Ready& b) {
        return std::tie(a.due,a.visible,a.owner)<std::tie(b.due,b.visible,b.owner);
    });
    int first=list.front().owner;
    double best=std::numeric_limits<double>::infinity();
    for (std::size_t front=0;front<std::min<std::size_t>(4,list.size());++front) {
        int elapsed=list[front].service;
        double loss=list[front].weight*elapsed;
        bool fits=now+elapsed+6000<list[front].due;
        for (std::size_t i=0;i<list.size() && fits;++i) if (i!=front) {
            elapsed+=list[i].service;
            fits=now+elapsed+6000<list[i].due;
            loss+=list[i].weight*elapsed;
        }
        if (fits && loss<best) {best=loss; first=list[front].owner;}
    }
    return first;
}
}
