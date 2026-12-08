// Included by ps_central_admission.cpp in the board-only split build.
struct DuelKernelTime { Ns begin=0, input_ready=0, kernel_end=0, output_ready=0; };

struct DuelKernel {
    const char *in,*out;
    DPUKernel* kernel;
    DPUTask* task=nullptr;
    DuelKernel(const char* name,const char* i,const char* o,int n,int m,float si,float so):
        in(i),out(o),kernel(dpuLoadKernel(name)) {
        if (kernel) task=dpuCreateTask(kernel,T_MODE_NORMAL);
        if (!task || dpuGetInputTensorSize(task,in)!=n || dpuGetOutputTensorSize(task,out)!=m ||
            dpuGetInputTensorScale(task,in)!=si || dpuGetOutputTensorScale(task,out)!=so) {
            if (task) dpuDestroyTask(task);
            if (kernel) dpuDestroyKernel(kernel);
            throw std::runtime_error("split weight/tensor contract failed");
        }
    }
    ~DuelKernel() { dpuDestroyTask(task); dpuDestroyKernel(kernel); }
    template<std::size_t N,std::size_t M>
    Ns apply(std::array<std::int8_t,N>& a,std::array<std::int8_t,M>& b,DuelKernelTime* clock) {
        const auto begin=now();
        require(dpuSetInputTensorInHWCInt8(task,in,a.data(),N)==0,"split input");
        const auto t=now();
        require(dpuRunTask(task)==0,"split DPU");
        const auto end=now();
        require(dpuGetOutputTensorInHWCInt8(task,out,b.data(),M)==0,"split output");
        if (clock) *clock={begin,t,end,now()};
        return end-t;
    }
};

struct DuelSplit {
    DuelKernel prefix{"rb11_seg_a","conv_00","conv_01",240,1024,16.f,1.f/32.f};
    DuelKernel suffix{"rb11_seg_b","conv_02","conv_04",1024,4,32.f,1.f/16.f};
    struct Activation {
        std::array<std::int8_t,1024> data{};
        std::uint64_t tag=0, sample_version=0;
        Ns sample_time=0;
    };
    bool front(const Sample& s,std::uint64_t tag,Activation& a,Ns& cost,DuelKernelTime* clock=nullptr) {
        std::array<std::int8_t,240> raw{};
        for (std::size_t i=0;i<s.raw.size();++i) {
            const float v=((s.raw[i]-kXMean[i])/kXStd[i])*16.f;
            if (!std::isfinite(v) || v<=-129.f || v>=128.f) return false;
            raw[i]=static_cast<std::int8_t>(v);
        }
        cost=prefix.apply(raw,a.data,clock);
        a.tag=tag; a.sample_version=s.id; a.sample_time=s.stamp;
        return true;
    }
    f::Control back(const Sample& s,std::uint64_t tag,Activation& a,Ns& cost,DuelKernelTime* clock=nullptr) {
        require(a.tag==tag && a.sample_version==s.id && a.sample_time==s.stamp,"split activation belongs to another command");
        std::array<std::int8_t,4> y{};
        cost=suffix.apply(a.data,y,clock);
        f::Control out{};
        for (std::size_t i=0;i<y.size();++i) out[i]=(float(y[i])*(1.f/16.f))*kUStd[i]+kUMean[i];
        return out;
    }
};

Json run_duel(rpc::client& rpc,const std::string& host,int port,const Json& cfg,const Json& spec,psdpu::LocalDpu& dpu) {
    const auto layout=cfg.at("layout").dump();
    const auto release_ms=cfg.at("release_ms").get<std::vector<int>>();
    const auto hit=cfg.at("probe").get<std::size_t>();
    const int offset=cfg.at("offset_us");
    const auto policy=cfg.at("policy").get<std::string>();
    const bool audit=cfg.value("audit_segment_timing",false);
    const bool phase_ok=audit ? (offset==400 || offset==800 || offset==1200) : (offset==-700 || offset==800);
    require(hit>0 && hit+1<release_ms.size() && phase_ok &&
           (policy=="whole" || policy=="defer" || policy=="split"),"invalid duel plan");
    const std::array<std::string,2> names{{"Drone1","Drone2"}};
    const auto calibration=f::Calibration::from_json(spec.at("calibration"));
    DuelSplit split;
    // Compare the exact two-segment path used below against the resident whole model.
    std::ifstream vectors(cfg.at("goldens").get<std::string>());
    unsigned gold=0;
    Json golden=Json::array();
    std::string line;
    while (std::getline(vectors,line)) {
        std::istringstream f(line);
        Sample s{};
        for (auto& v:s.raw) require(bool(f>>v),"bad split golden input");
        const auto whole=dpu.infer(11,s.raw);
        Ns a=0,b=0;
        DuelKernelTime pa,pb;
        DuelSplit::Activation token;
        require(!whole.status && split.front(s,1,token,a,&pa),"golden DPU failure");
        const auto output=split.back(s,1,token,b,&pb);
        for (std::size_t i=0;i<output.size();++i)
            require(std::abs(output[i]-whole.output[i])<1.e-5,"split output differs from whole");
        if (audit) golden.push_back({{"index",gold},{"whole",whole.output},{"split",output},
            {"whole_api_ns",(whole.run_end_us-whole.run_start_us)*1000},{"prefix_api_ns",a},{"suffix_api_ns",b},
            {"prefix_write_ns",pa.input_ready-pa.begin},{"prefix_read_ns",pa.output_ready-pa.kernel_end},
            {"suffix_write_ns",pb.input_ready-pb.begin},{"suffix_read_ns",pb.output_ready-pb.kernel_end}});
        ++gold;
    }
    require(gold==32,"missing split goldens");
    const auto clock=calibrate(rpc);
    rpc::client first(host,std::uint16_t(port)), second(host,std::uint16_t(port));
    std::array<rpc::client*,2> links{{&first,&second}};
    for (auto* l:links) l->set_timeout(6);
    const Ns origin=now()+120*ms;
    for (const auto& name:names)
        require(rpc.call("falconFeatureInitialize",name,layout,std::uint64_t(clock.server_cutoff(origin)),0.).as<bool>(),
                "duel initialization");
    std::array<std::uint64_t,2> version{};
    std::array<Ns,2> adopted{};
    Json rows=Json::array();
    Json duel=Json::object();
    Ns spent=0;
    const Ns cap=cfg.at("budget_us").get<Ns>()*1000;
    const auto rel=[&](Ns t){return t ? t-origin : 0;};
    struct Task { Sample sample{}; Ns release=0,ready=0,cutoff=0,visibility_before=0,visibility_after=0; };
    for (std::size_t j=0;j<release_ms.size();++j) {
        const bool probe=j==hit;
        std::array<Task,2> tasks;
        std::array<std::atomic<bool>,2> visible{};
        std::array<std::future<void>,2> fetches;
        std::array<std::future<Json>,2> completed;
        std::array<Json,2> recorded;
        const auto tag=[&](int i){return std::uint64_t(j*2+i+1);};
        for (int i:{0,1}) {
            visible[i].store(false);
            tasks[i].release=origin+release_ms[j]*ms+(i==1 ? (probe ? offset : 29000)*1000 : 0);
            fetches[i]=std::async(std::launch::async,[&,i]{
                auto& job=tasks[i];
                until(job.release);
                const Ns ready_by=job.release+19*ms;
                while (now()<ready_by) {
                    if (read_sample(*links[i],names[i],version[i],job.sample) &&
                        clock.earliest(job.sample.stamp)>=job.release && clock.latest(job.sample.stamp)<=now()) {
                        job.ready=now();
                        job.cutoff=std::min(job.release+(probe && i==1 ? 36 : 45)*ms,clock.earliest(job.sample.stamp)+freshness);
                        if (adopted[i]) job.cutoff=std::min(job.cutoff,clock.earliest(adopted[i])+max_hold);
                        break;
                    }
                    until(now()+250000);
                }
                job.visibility_before=now();
                visible[i].store(true,std::memory_order_release);
                job.visibility_after=now();
            });
        }
        auto logged=[&](int i){
            auto& j=tasks[i];
            return Json{{"vehicle",names[i]},{"tag",tag(i)},{"model",i==0?11:5},
                {"release_ns",rel(j.release)},{"ready_ns",j.ready ? Json(rel(j.ready)) : Json(nullptr)},
                {"cutoff_ns",j.ready ? Json(rel(j.cutoff)) : Json(nullptr)},
                {"sample_server_ns",j.ready ? Json(j.sample.stamp) : Json(nullptr)},
                {"sample_adopted_id",j.sample.id},{"position",j.sample.position},{"velocity",j.sample.velocity},
                {"quaternion",j.sample.quaternion}};
        };
        auto send=[&](int i,Json row,f::Control value){
            completed[i]=std::async(std::launch::async,[&,i,row,value]() mutable {
                const auto& job=tasks[i];
                const auto u=f::native_rpc_command(f::prepare_live_command(value,calibration));
                row["physical_output"]=value;
                if (!probe) until(job.release+15*ms);
                if (now()>=job.cutoff) {row["status"]="late_before_send"; return row;}
                row["command_send_ns"]=rel(now());
                bool accepted=false;
                try {
                    accepted=links[i]->call("falconFeatureCommand",names[i],tag(i),job.sample.id,
                        std::uint64_t(clock.server_cutoff(job.cutoff)),float(u.roll_rate),float(u.pitch_rate),
                        float(u.yaw_rate),float(u.throttle)).as<bool>();
                } catch (const rpc::timeout&) {row["receiver_accepted"]=nullptr;}
                row["command_rpc_return_ns"]=rel(now());
                if (!row.count("receiver_accepted")) row["receiver_accepted"]=accepted;
                Sample receipt{};
                // A receipt arriving after the deadline is still evidence of
                // actual use. Independent AirSim audit verifies missing receipts.
                const auto observe=job.cutoff+12*ms;
                while (now()<observe) {
                    if (read_sample(*links[i],names[i],tag(i),receipt) && receipt.adopted) {
                        version[i]=tag(i);
                        adopted[i]=receipt.adopted;
                        row["adoption_upper_ns"]=rel(clock.latest(receipt.adopted));
                        row["adopt_server_ns"]=receipt.adopted;
                        row["receipt_ns"]=rel(now());
                        break;
                    }
                    until(now()+300000);
                }
                row["status"]=!receipt.adopted ? "adoption_unconfirmed" :
                    clock.latest(receipt.adopted)<=job.cutoff ? "adopted" : "adopted_late";
                return row;
            });
        };
        auto whole=[&](int i){
            auto row=logged(i);
            const auto& job=tasks[i];
            if (!job.ready || now()+4*ms>=job.cutoff || spent+1400*1000>cap) {
                row["status"]=!job.ready ? "missing_input" : "no_device_or_delivery_room";
                recorded[i]=row; return;
            }
            row["dpu_start_ns"]=rel(now());
            const auto result=dpu.infer(i==0?11:5,job.sample.raw);
            row["dpu_done_ns"]=rel(now());
            if (audit) {
                row["kernel_start_ns"]=rel(Ns(result.run_start_us)*1000);
                row["kernel_end_ns"]=rel(Ns(result.run_end_us)*1000);
            }
            const Ns api=(result.run_end_us-result.run_start_us)*1000;
            row["dpu_api_ns"]=api;
            spent+=api;
            if (result.status) {row["status"]="inference_rejected"; recorded[i]=row;return;}
            f::Control control{};
            std::copy_n(result.output.begin(),control.size(),control.begin());
            send(i,row,control);
        };
        auto done=[&](int i){return visible[i].load(std::memory_order_acquire);};
        if (!probe) {
            fetches[0].get(); whole(0); fetches[1].get(); whole(1);
        } else {
            const Ns sample_wait=std::max(tasks[0].release,tasks[1].release)+21*ms;
            while (!done(0) && !done(1) && now()<sample_wait) std::this_thread::yield();
            const Ns choice=now();
            const bool first_ready=done(0) && tasks[0].ready;
            const bool second_ready=done(1) && tasks[1].ready;
            duel={{"choice_ns",rel(choice)},{"both_ready_at_choice",first_ready && second_ready},
                  {"short_ready_at_choice",second_ready},{"long_ready_at_choice",first_ready},
                  {"offset_us",offset},{"policy",policy},{"yielded",false}};
            if (second_ready || !first_ready) {
                fetches[1].get(); whole(1); fetches[0].get(); whole(0);
            } else {
                // The two guarded policies know the same nominal release. Use
                // only a bounded wait, leaving room for both actual command paths.
                const Ns short_bound=std::min(choice+3*ms,tasks[1].release+7*ms);
                const Ns donor_due=tasks[0].cutoff;
                const Ns short_due=tasks[1].release+36*ms;
                const bool hold_window=short_bound>choice && short_bound+8*ms<short_due &&
                    short_bound+9500*1000<donor_due;
                if (audit) {
                    duel["short_bound_ns"]=rel(short_bound);
                    duel["hold_allowed"]=hold_window;
                }
                if (policy=="defer" && hold_window) {
                    while (!done(1) && now()<short_bound) std::this_thread::yield();
                    duel["wait_end_ns"]=rel(now());
                    if (done(1) && tasks[1].ready) {whole(1); whole(0);}
                    else {whole(0); fetches[1].get(); whole(1);}
                } else if (policy=="split" && hold_window && spent+1600*1000<=cap) {
                    auto row=logged(0);
                    DuelSplit::Activation token;
                    const auto begin=now();
                    Ns a=0,b=0;
                    DuelKernelTime pa,pb;
                    const bool ok=split.front(tasks[0].sample,tag(0),token,a,&pa);
                    const auto middle=now();
                    if (!ok) {
                        row["status"]="split_input_rejected"; recorded[0]=row;
                        fetches[1].get(); whole(1);
                    } else {
                        while (!done(1) && now()<short_bound) std::this_thread::yield();
                        const auto decision=now();
                        const bool can_yield=done(1) && tasks[1].ready && decision+8*ms<tasks[1].cutoff &&
                            decision+9500*1000<tasks[0].cutoff;
                        duel["yielded"]=can_yield;
                        if (can_yield) whole(1);
                        const auto resume=now();
                        const auto value=split.back(tasks[0].sample,tag(0),token,b,&pb);
                        const auto end=now();
                        spent+=a+b;
                        row["dpu_start_ns"]=rel(begin);
                        row["dpu_done_ns"]=rel(end);
                        row["dpu_api_ns"]=a+b;
                        row["segments"]={{"prefix_end_ns",rel(middle)},{"suffix_start_ns",rel(resume)},
                            {"prefix_wall_ns",middle-begin},{"suffix_wall_ns",end-resume},
                            {"input_version",token.sample_version},{"input_sample_server_ns",token.sample_time}};
                        if (audit) {
                            row["segments"]["token_owner"]=token.tag;
                            row["segments"]["boundary_decision_ns"]=rel(decision);
                            row["segments"]["prefix_kernel_start_ns"]=rel(pa.input_ready);
                            row["segments"]["prefix_kernel_end_ns"]=rel(pa.kernel_end);
                            row["segments"]["suffix_kernel_start_ns"]=rel(pb.input_ready);
                            row["segments"]["suffix_kernel_end_ns"]=rel(pb.kernel_end);
                            row["segments"]["prefix_output_read_ns"]=pa.output_ready-pa.kernel_end;
                            row["segments"]["suffix_input_write_ns"]=pb.input_ready-pb.begin;
                        }
                        send(0,row,value);
                        if (!can_yield) {fetches[1].get(); whole(1);}
                    }
                } else {
                    whole(0); fetches[1].get(); whole(1);
                }
                fetches[0].get();
            }
        }
        for (int i:{0,1}) {
            if (fetches[i].valid()) fetches[i].get();
            auto row=completed[i].valid() ? completed[i].get() : recorded[i];
            if (audit && tasks[i].ready) {
                row["visible_before_ns"]=rel(tasks[i].visibility_before);
                row["visible_after_ns"]=rel(tasks[i].visibility_after);
            }
            rows.push_back(std::move(row));
        }
        if (probe) duel["requests"]={rows[rows.size()-2],rows[rows.size()-1]};
        if (!adopted[0] || !adopted[1] || version[0]!=tag(0) || version[1]!=tag(1))
            break;
    }
    until(origin+release_ms.back()*ms+100*ms);
    const auto end=calibrate(rpc);
    return Json{{"server_origin_ns",clock.server_cutoff(origin)},{"clock_offset_ns",{clock.low,clock.high}},
        {"clock_consistent",std::max(end.low,clock.low)<=std::min(end.high,clock.high)},
        {"end_clock_offset_ns",{end.low,end.high}},{"duel",duel},{"requests",rows},
        {"dpu_api_ns",spent},{"golden_pass",gold},{"golden_outputs",std::move(golden)}};
}
