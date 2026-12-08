// Included by the board executor. One link owner per aircraft and one DPU dispatcher.
Json run_resource_pipeline(rpc::client& main_rpc, const std::string& host, int port,
                           const Json& cfg, const Json& spec, psdpu::LocalDpu& dpu) {
    struct Work {
        Json log;
        Sample input{};
        f::Control output{};
        Ns release=0, ready=0, cutoff=0;
        std::uint64_t tag=0;
        int model=0, cost=0;
        bool computed=false;
    };
    const auto& settings=cfg.at("joint18");
    const auto& costs=settings.at("costs");
    const auto policy=settings.value("ready_policy",std::string("edf"));
    require(policy=="edf" || policy=="fifo","invalid ready policy");
    const Ns horizon=cfg.at("duration_ms").get<Ns>()*ms;
    const Ns budget=cfg.at("budget_us").get<Ns>();
    const auto& layouts=cfg.at("layouts");
    const auto& table=cfg.at("jobs");
    const std::array<std::string,3> names{{"Drone1","Drone2","Drone3"}};
    require(layouts.size()>=1 && layouts.size()<=3 && horizon==24000*ms && table.size()>0,"invalid pipeline route");
    const auto calibration=f::Calibration::from_json(spec.at("calibration"));
    const auto clock=calibrate(main_rpc);
    std::array<std::unique_ptr<rpc::client>,3> links;
    for (std::size_t i=0;i<layouts.size();++i) {
        links[i].reset(new rpc::client(host,std::uint16_t(port)));
        links[i]->set_timeout(5);
    }
    const auto origin=now()+150*ms;
    for (std::size_t i=0;i<layouts.size();++i)
        require(main_rpc.call("falconFeatureInitialize",names[i],layouts[i].dump(),
            std::uint64_t(clock.server_cutoff(origin)),0.).as<bool>(),"pipeline initialization failed");
    const auto relative=[&](Ns t){return t-origin;};
    std::vector<Work> jobs(table.size());
    std::array<std::vector<unsigned>,3> per_plane;
    Ns required=0;
    for (std::size_t i=0;i<table.size();++i) {
        const auto& row=table[i];
        auto& w=jobs[i];
        const auto plane=std::size_t(std::find(names.begin(),names.end(),row.at("vehicle").get<std::string>())-names.begin());
        require(plane<layouts.size(),"invalid pipeline owner");
        w.model=row.at("model");
        w.cost=costs.at(std::to_string(w.model)).at("api_us");
        w.release=origin+row.at("release_ms").get<Ns>()*ms;
        w.tag=i+1;
        require(w.release>=origin && w.release<origin+horizon && w.cost>0,"invalid pipeline job");
        if (!per_plane[plane].empty())
            require(w.release>jobs[per_plane[plane].back()].release,"same aircraft releases out of order");
        per_plane[plane].push_back(i);
        required+=w.cost;
        w.log=row;
        w.log["tag"]=w.tag;
        w.log["stable_job_id"]=w.tag;
        w.log["release_ns"]=relative(w.release);
        w.log["worker"]=plane;
    }
    require(required<=budget,"pipeline table exceeds device reservation");
    std::mutex mutex;
    std::condition_variable cv;
    std::array<Work*,3> ready{};
    Ns spent=0;
    std::size_t completed=0;
    bool aborted=false;
    std::vector<std::thread> workers;
    for (std::size_t plane=0;plane<layouts.size();++plane) workers.emplace_back([&,plane]{
        auto& link=*links[plane];
        std::uint64_t version=0, unconfirmed=0;
        Ns held=0;
        unsigned previous=0;
        const auto record_receipt=[&](Work& job,const Sample& s) {
            job.log["adopt_server_ns"]=s.adopted;
            job.log["adoption_upper_ns"]=relative(clock.latest(s.adopted));
            job.log["receipt_ns"]=relative(now());
            job.log["status"]=clock.latest(s.adopted)<=job.cutoff ? "adopted" : "adopted_late";
            version=s.id; held=s.adopted; unconfirmed=0;
        };
        for (unsigned index:per_plane[plane]) {
            auto& w=jobs[index];
            std::string phase="input";
            try {
                until(w.release);
                w.log["input_begin_ns"]=relative(now());
                unsigned reads=0;
                const Ns input_limit=w.release+24*ms;
                while (now()<input_limit) {
                    ++reads;
                    if (read_sample(link,names[plane],version,w.input,unconfirmed)) {
                        if (unconfirmed && w.input.id==unconfirmed)
                            record_receipt(jobs[previous],w.input);
                        if (clock.earliest(w.input.stamp)>=w.release && clock.latest(w.input.stamp)<=now()) {
                            // A fresh, matching old version after the prior expiry
                            // proves the former command can no longer be applied.
                            if (unconfirmed && clock.earliest(w.input.stamp)>jobs[previous].cutoff)
                                unconfirmed=0;
                            if (unconfirmed) continue;
                            w.ready=now();
                            break;
                        }
                    }
                    until(now()+500000);
                }
                w.log["input_rpc_count"]=reads;
                w.log["input_end_ns"]=relative(now());
                if (!w.ready || w.ready>=input_limit) {
                    w.log["status"]="missing_or_late_sample";
                } else {
                    w.cutoff=std::min(w.release+55*ms,clock.earliest(w.input.stamp)+freshness);
                    if (held) w.cutoff=std::min(w.cutoff,clock.earliest(held)+250*ms);
                    w.log["cutoff_ns"]=relative(w.cutoff);
                    w.log["ready_ns"]=relative(w.ready);
                    w.log["sample_server_ns"]=w.input.stamp;
                    w.log["sample_adopted_id"]=w.input.id;
                    w.log["position"]=w.input.position;
                    w.log["velocity"]=w.input.velocity;
                    w.log["quaternion"]=w.input.quaternion;
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        if (!aborted) {
                            w.log["visible_ns"]=relative(now());
                            ready[plane]=&w;
                            cv.notify_all();
                            cv.wait(lock,[&]{return aborted || w.computed;});
                        }
                        if (aborted) w.log["status"]="executor_aborted";
                    }
                    phase="delivery";
                    if (!w.log.count("status") && now()>=w.cutoff) w.log["status"]="late_before_send";
                    if (!w.log.count("status")) {
                        auto u=f::native_rpc_command(f::prepare_live_command(w.output,calibration));
                        w.log["command_send_ns"]=relative(now());
                        bool accepted=false, unknown=false;
                        try {
                            accepted=link.call("falconFeatureCommand",names[plane],w.tag,w.input.id,
                                std::uint64_t(clock.server_cutoff(w.cutoff)),float(u.roll_rate),
                                float(u.pitch_rate),float(u.yaw_rate),float(u.throttle)).as<bool>();
                        } catch (const rpc::timeout&) { unknown=true; }
                        w.log["command_rpc_return_ns"]=relative(now());
                        w.log["receiver_accepted"]=unknown ? Json(nullptr) : Json(accepted);
                        if (!accepted && !unknown) w.log["status"]="receiver_rejected";
                        else {
                            previous=index;
                            unconfirmed=w.tag;
                            unsigned polls=0;
                            const auto limit=std::min(w.cutoff+8*ms,w.release+70*ms);
                            while (now()<limit) {
                                ++polls;
                                Sample s{};
                                if (read_sample(link,names[plane],w.tag,s) && s.adopted) {
                                    record_receipt(w,s); break;
                                }
                                until(now()+600000);
                            }
                            w.log["receipt_polls"]=polls;
                            w.log["receipt_end_ns"]=relative(now());
                            if (unconfirmed) w.log["status"]="adoption_unconfirmed";
                        }
                    }
                }
            } catch (const std::exception& e) {
                w.log["status"]=phase+"_error";
                w.log["error"]=e.what();
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                ++completed;
            }
            cv.notify_all();
        }
    });
    std::exception_ptr failure;
    try {
        std::unique_lock<std::mutex> lock(mutex);
        while (completed<jobs.size()) {
            Work** next=nullptr;
            for (auto& w:ready) if (w) {
                if (!next || (policy=="edf" ? std::tie(w->cutoff,w->ready,w->tag)<std::tie((*next)->cutoff,(*next)->ready,(*next)->tag)
                                           : std::tie(w->ready,w->tag)<std::tie((*next)->ready,(*next)->tag))) next=&w;
            }
            if (!next) { cv.wait(lock); continue; }
            auto& w=**next;
            *next=nullptr;
            lock.unlock();
            w.log["dispatch_ns"]=relative(now());
            if (now()+5*ms+w.cost*1000>=w.cutoff || spent+w.cost>budget)
                w.log["status"]=spent+w.cost>budget ? "dpu_budget_exhausted" : "late_before_dpu";
            else {
                w.log["dpu_start_ns"]=relative(now());
                const auto result=dpu.infer(w.model,w.input.raw);
                w.log["dpu_done_ns"]=relative(now());
                const Ns use=result.run_end_us-result.run_start_us;
                w.log["dpu_run_us"]=use;
                w.log["inferred_model"]=w.model;
                spent+=use;
                if (!result.status) std::copy_n(result.output.begin(),w.output.size(),w.output.begin());
                else {
                    w.log["status"]="inference_rejected";
                    w.log["rejected_channels"]=result.rejected_channels;
                }
            }
            lock.lock();
            w.computed=true;
            cv.notify_all();
        }
    } catch (...) {
        failure=std::current_exception();
        std::lock_guard<std::mutex> lock(mutex);
        aborted=true; cv.notify_all();
    }
    for (auto& thread:workers) thread.join();
    if (failure) std::rethrow_exception(failure);
    until(origin+horizon+100*ms);
    bool consistent=false;
    try {
        const auto last=calibrate(main_rpc);
        consistent=std::max(clock.low,last.low)<=std::min(clock.high,last.high);
    } catch (const std::exception&) {}
    Json rows=Json::array();
    for (auto& job:jobs) rows.push_back(std::move(job.log));
    return {{"clock_consistent",consistent},{"clock_offset_ns",{clock.low,clock.high}},
        {"server_origin_ns",clock.server_cutoff(origin)},{"dpu_us",spent},{"requests",rows},
        {"dpu",dpu.identity()},{"pipeline",true},{"ready_policy",policy}};
}
