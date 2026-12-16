#pragma once

// This replay uses two logged RAW237 states and their observed ready-time
// separation. The second input becomes eligible at that replay timestamp.
int replay_pairs(const char* inputs_path, const char* schedule_path, const char* output_path) {
    const auto inputs=load_inputs(inputs_path);
    std::ifstream schedule(schedule_path);
    std::ofstream out(output_path);
    segment::require(bool(schedule) && bool(out),"pair replay files");
    Args args;
    Pool pool(args);
    const auto spec=std::find_if(std::begin(kCuts),std::end(kCuts),[](const CutSpec& c){
        return c.model==22 && c.cut==4;
    });
    segment::require(spec!=std::end(kCuts),"measured replay cut unavailable");
    SplitDpu split(*spec);
    Time warmup;
    for (unsigned i=0;i<20;++i) run_whole(pool,19,inputs[i%inputs.size()].raw,warmup);
    out<<"pair,method,ready_us,head_due_us,peer_due_us,front_start_us,front_end_us,"
          "peer_start_us,peer_end_us,head_end_us,yielded,matching,head_on_time,peer_on_time,api_us\n";
    unsigned id=0,ia=0,ib=0;
    std::int64_t offset=0,head_due=0,peer_due=0;
    while (schedule>>id>>ia>>ib>>offset>>head_due>>peer_due) {
        segment::require(ia<inputs.size() && ib<inputs.size() && offset>=0 && offset<5000,"unexpected replay input");
        Time ignored;
        const auto whole_head=run_whole(pool,22,inputs[ia].raw,ignored);
        const auto whole_peer=run_whole(pool,19,inputs[ib].raw,ignored);
        segment::require(!whole_head.status && !whole_peer.status,"replay whole references");
        for (unsigned method=0;method<4;++method) {
            const auto start=now_ns();
            const auto stamp=[&](segment::Ns t){return t ? std::int64_t(t-start)/1000 : 0;};
            const auto wait=[&]{while (stamp(now_ns())<offset) std::this_thread::yield();};
            Time peer{},front{},tail{};
            bool yielded=false,matching=true;
            segment::Ns head_end=0;
            const auto other=[&]{
                const auto r=run_whole(pool,19,inputs[ib].raw,peer);
                matching=matching && !r.status && matches(reference(r),reference(whole_peer),0);
            };
            const auto main=[&]{
                const auto r=run_whole(pool,22,inputs[ia].raw,front);
                head_end=front.end;
                matching=matching && !r.status && matches(reference(r),reference(whole_head),0);
            };
            if (method==0 || method==1) {
                if (method==1 && offset+1355+350<peer_due && offset+1355+2489+350<head_due) {
                    wait(); other(); main();
                } else {
                    main(); wait(); other();
                }
            } else {
                ActivationSlot slot;
                Key token{1,25,id+1,id+1,id+1,start,start+std::uint64_t(head_due)*1000,22,4};
                auto status=split.start(token,inputs[ia].raw,slot,front);
                if (status==Status::ok && method==3) {
                    const segment::TailChoice choose{stamp(now_ns()),1355,1190,1190,
                        head_due,peer_due,std::max(head_due,peer_due),350,
                        offset,stamp(front.api_begin),stamp(front.api_end),1.,1.};
                    yielded=segment::decide_tail(choose,300.).yield;
                    if (yielded) other();
                }
                Codes codes{};
                Physical physical{};
                if (status==Status::ok) status=split.finish(token,slot,codes,physical,tail);
                matching=status==Status::ok && matches({codes,physical},reference(whole_head),0) && matching;
                head_end=now_ns();
                if (!yielded) { wait(); other(); }
            }
            const auto api=front.api_end-front.api_begin+tail.api_end-tail.api_begin+peer.api_end-peer.api_begin;
            out<<id<<','<<method<<','<<offset<<','<<head_due<<','<<peer_due<<','<<stamp(front.api_begin)<<','
               <<stamp(front.api_end)<<','<<stamp(peer.api_begin)<<','<<stamp(peer.end)<<','<<stamp(head_end)
               <<','<<yielded<<','<<matching<<','<<(stamp(head_end)<head_due)<<','<<(stamp(peer.end)<peer_due)
               <<','<<api/1000<<'\n';
        }
    }
    segment::require(schedule.eof() && bool(out),"incomplete pair replay");
    return 0;
}
