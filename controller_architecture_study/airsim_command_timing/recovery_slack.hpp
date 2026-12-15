#pragma once
#include <cstdint>
#include <limits>
#include <tuple>

namespace recovery_slack {
using Time=std::int64_t;
constexpr Time hold_us=250000, response_us=55000;
struct Request {
    Time due, service, held, successor;
    unsigned tag;
    bool extra;
};
inline Time slack(const Request& q) {
    return q.held && q.successor ? q.held+hold_us-q.successor-response_us :
           std::numeric_limits<Time>::min();
}
inline bool fits(Time start,const Request& q,Time delivery) {
    return start+q.service+delivery<q.due;
}
inline bool can_withdraw(const Request& q,bool confirmed,bool recovering) {
    return q.extra && confirmed && !recovering && slack(q)>0;
}
inline bool prefer(const Request& other,const Request& head,bool recovery) {
    if (recovery) return std::make_tuple(slack(other),other.due,other.tag)<
                         std::make_tuple(slack(head),head.due,head.tag);
    return std::tie(other.extra,other.due,other.tag)<std::tie(head.extra,head.due,head.tag);
}
inline bool exchange(Time now,const Request& head,const Request& other,Time delivery,bool recovery,bool fixture=false) {
    const bool present=fits(now,head,delivery) && fits(now+head.service,other,delivery);
    const bool reversed=fits(now,other,delivery) && fits(now+other.service,head,delivery);
    return reversed && (fixture || (!present && prefer(other,head,recovery)));
}
}
