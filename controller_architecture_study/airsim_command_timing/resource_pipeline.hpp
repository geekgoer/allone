// Included by the board executor. One link owner per aircraft and one DPU dispatcher.
Json run_resource_pipeline(rpc::client& main_rpc, const std::string& host, int port,
                           const Json& cfg, const Json& spec, psdpu::LocalDpu& dpu) {
    struct Work {
        struct ReadyLog {
            std::uint64_t tag=0;
            Ns cutoff=0, ready=0;
            joint_policy::Ready item{};
        };
        Json log;
        Sample input{};
        f::Control output{};
        Ns release=0, ready=0, cutoff=0;
        std::uint64_t tag=0;
        int model=0, cost=0, service=0, service_cap=6000;
        double weight=1.;
        std::vector<ReadyLog> dispatch_jobs;
        Ns dispatch_choice=0, dispatch_start=0;
        int dispatch_count=0;
        bool computed=false, optional=false, active=true;
        bool retired=false;
        Ns proposal_sample=0, proposal_latest=0, proposal_adopted=0, proposed_at=0;
        std::uint64_t proposal_version=0;
        std::size_t owner=0;
        bool rate_core=false, rate_candidate=false;
        int rate_gate=0;
        double rate_score=0., rate_bound=-1.;
    };
    const auto& settings=cfg.at("joint18");
    const auto& costs=settings.at("costs");
    const bool restricted=settings.count("allowed_models")!=0;
    const bool six_models=settings.count("normalizer_model")!=0;
    const bool calendar=settings.value("fixed_order_calendar",false);
    require(!calendar || six_models,"fixed-order calendar requires the six-model configuration");
    const bool rotate=settings.count("rate_quota")!=0;
    const bool elastic=settings.count("rate_elastic")!=0;
    const auto elastic_spec=settings.value("rate_elastic",Json::object());
    const bool gust=elastic_spec.count("gust_enable")!=0;
    const bool gust_enable=elastic_spec.value("gust_enable",false);
    const bool require_growth=elastic_spec.value("require_growth",true);
    const int rate_limit=elastic ? settings.at("rate_elastic").at("extras").get<int>() : 0;
    require((!rotate && !elastic) || (calendar && !(rotate && elastic)),"invalid rate admission policy");
    require(!elastic || (rate_limit>0 && rate_limit<=854),"invalid whole-flight rate budget");
    std::array<bool,19> allowed{};
    if (restricted) {
        for (int id:settings.at("allowed_models")) {
            require(id>=1 && id<=18 && !allowed[id],"invalid permitted model");
            allowed[id]=true;
        }
        const auto count=std::count(allowed.begin(),allowed.end(),true);
        if (six_models)
            require(count==6 && allowed[3] && allowed[16] && allowed[7] && allowed[17] &&
                    allowed[2] && allowed[6] && settings.at("normalizer_model").get<int>()==16,"invalid six-model menu");
        else require(count==10 && allowed[8],"invalid ten-model menu");
    } else std::fill(allowed.begin()+1,allowed.end(),true);
    require(!six_models || restricted,"six-model normalizer requires a restricted menu");
    const int normalizer_id=six_models ? 16 : restricted ? 8 : 5;
    const int local_window_us=restricted ? settings.at("local_service_us").get<int>() : 6000;
    require(local_window_us>0 && local_window_us<55000,"invalid local service window");
    const auto policy=settings.value("ready_policy",std::string("edf"));
    const bool joint=policy=="joint18_v1";
    const bool dispatch_audit=restricted || settings.count("joint_dispatch")!=0;
    const auto dispatch_mode=settings.value("joint_dispatch",std::string(restricted && !joint ? "edf" : "sigma"));
    require(!dispatch_audit || (joint && dispatch_mode=="sigma") || ((joint || restricted) && dispatch_mode=="edf"),
            "invalid joint dispatcher");
    const bool patch=settings.count("gate_patch")!=0;
    const auto gate_patch=settings.value("gate_patch",Json::object());
    const bool window_trace=settings.value("gate_guard_trace",false);
    require(!patch || (policy=="edf" && !restricted),"gate patch requires the original EDF dispatcher");
    require(policy=="edf" || policy=="fifo" || joint,"invalid ready policy");
    std::array<joint_policy::Pool,6> pools{};
    std::vector<f::Trajectory> guides;
    double price=0.;
    if (joint || patch) {
        price=settings.at("price_per_100us");
        require(std::isfinite(price) && price>0.,"invalid joint price");
        for (const auto& layout:cfg.at("layouts")) guides.push_back(f::Trajectory::from_layout(layout));
        int group=0;
        for (const std::string phase:{"straight","entry","exit"}) for (const std::string trend:{"other","outward"}) {
            const auto& errors=settings.at("phase_mse").at(phase+"/"+trend);
            for (int m=1;m<=18;++m) if (allowed[m]) {
                const auto key=std::to_string(m);
                auto& p=pools[group][m-1];
                p={m,costs.at(key).at("api_us").get<int>(),costs.at(key).at("service_us").get<int>()+80,
                   errors.at(key).get<double>()};
                require(p.api>0 && p.service>=p.api && std::isfinite(p.mse) && p.mse>=0.,"invalid joint model");
            }
            require(pools[group++][normalizer_id-1].mse>0.,"invalid joint normalizer");
        }
        require(settings.at("bends").size()==guides.size(),"missing route bends");
    }
    const Ns horizon=cfg.at("duration_ms").get<Ns>()*ms;
    const Ns budget=cfg.at("budget_us").get<Ns>();
    const auto& layouts=cfg.at("layouts");
    const auto& table=cfg.at("jobs");
    const auto speed_study=cfg.value("speed_study",false);
    const auto route_finish=cfg.value("route_finish_ms",24000)*ms;
    require(layouts.size()>=1 && layouts.size()<=(restricted ? 48 : 3) && table.size()>0 &&
            (speed_study ? route_finish>=16000*ms && route_finish<=24000*ms && horizon==route_finish+540*ms
                         : horizon==24000*ms),"invalid pipeline route");
    std::vector<std::string> names;
    for (std::size_t i=0;i<layouts.size();++i) names.push_back("Drone"+std::to_string(i+1));
    std::vector<double> forward(names.size(),1.6),start_x(names.size()),finish_x(names.size());
    if (speed_study) for (std::size_t i=0;i<layouts.size();++i) {
        const auto guide=f::Trajectory::from_layout(layouts.at(i));
        const auto initial=guide.evaluate(0.);
        forward[i]=initial.velocity[0]; start_x[i]=initial.position[0];
        finish_x[i]=guide.evaluate(double(route_finish)/1e9).position[0];
        require(std::isfinite(forward[i]) && forward[i]>0.,"invalid forward reference speed");
    }
    const auto calibration=f::Calibration::from_json(spec.at("calibration"));
    const auto clock=calibrate(main_rpc);
    std::vector<std::unique_ptr<rpc::client>> links(names.size());
    for (std::size_t i=0;i<layouts.size();++i) {
        links[i].reset(new rpc::client(host,std::uint16_t(port)));
        links[i]->set_timeout(5);
    }
    const Ns origin=now()+(restricted ? 250+10*Ns(names.size()) : 150)*ms;
    for (std::size_t i=0;i<layouts.size();++i)
        require(main_rpc.call("falconFeatureInitialize",names[i],layouts[i].dump(),
            std::uint64_t(clock.server_cutoff(origin)),0.).as<bool>(),"pipeline initialization failed");
    const auto trial_id=cfg.value("trial_id",std::string());
    if (cfg.value("report_origin",false))
        std::cout<<Json{{"route_origin_ns",clock.server_cutoff(origin)},{"trial_id",trial_id}}.dump()<<std::endl;
    const auto relative=[&](Ns t){return t-origin;};
    std::vector<Work> jobs(table.size());
    std::vector<std::vector<unsigned>> per_plane(names.size());
    std::vector<std::vector<unsigned>> neighbors(jobs.size());
    std::vector<int> reserved_service(jobs.size());
    Ns required=0;
    int rate_used=0;
    for (std::size_t i=0;i<table.size();++i) {
        const auto& row=table[i];
        auto& w=jobs[i];
        const auto plane=std::size_t(std::find(names.begin(),names.end(),row.at("vehicle").get<std::string>())-names.begin());
        require(plane<layouts.size(),"invalid pipeline owner");
        w.model=row.at("model");
        require(w.model>=1 && w.model<=18 && allowed[w.model],"unpermitted pipeline model");
        require((!rotate && !elastic) || w.model==16,"rate rotation uses only model 16");
        w.cost=costs.at(std::to_string(w.model)).at("api_us");
        w.service=(joint || patch) ? pools[0].at(w.model-1).service :
            restricted ? costs.at(std::to_string(w.model)).at("service_us").get<int>()+80 : w.cost;
        w.optional=row.value("optional",false);
        w.owner=plane;
        if (elastic) {
            const auto role=row.value("rate_role",std::string());
            w.rate_core=role=="protected";
            w.rate_candidate=role=="candidate";
            if (gust && w.rate_candidate) {
                w.rate_gate=row.at("rate_gate");
                w.rate_bound=row.value("rate_bound_m",-1.);
                require((w.rate_gate==2 || w.rate_gate==3) && std::isfinite(w.rate_bound),"invalid route update candidate");
            }
            require((role.empty() || w.rate_core || w.rate_candidate || role=="outside") &&
                    w.optional==(w.rate_candidate || role=="outside"),"invalid elastic slot role");
            rate_used+=w.rate_core;
        }
        require(joint || patch || !w.optional,"optional releases require adaptation");
        w.active=!w.optional;
        w.release=origin+row.at("release_ms").get<Ns>()*ms;
        w.tag=i+1;
        require(w.release>=origin && w.release<origin+horizon && w.cost>0,"invalid pipeline job");
        if (!per_plane[plane].empty())
            require(w.release>jobs[per_plane[plane].back()].release,"same aircraft releases out of order");
        per_plane[plane].push_back(i);
        if (w.active) required+=w.cost;
        w.log=row;
        w.log["tag"]=w.tag;
        w.log["stable_job_id"]=w.tag;
        w.log["release_ns"]=relative(w.release);
        w.log["worker"]=plane;
    }
    if (joint || patch || restricted) {
        // Jobs can occupy the device only between release and cutoff. Bound
        // interference using reservations even when peers have no fresh state.
        for (unsigned i=0;i<jobs.size();++i) {
            if (i) require(jobs[i-1].release<=jobs[i].release,"unordered joint grid");
            for (unsigned k=i;k>0 && jobs[i].release-jobs[k-1].release<55*ms;--k) {
                neighbors[i].push_back(k-1);
                neighbors[k-1].push_back(i);
            }
        }
        if (restricted && !calendar) for (unsigned i=0;i<jobs.size();++i) {
            std::sort(neighbors[i].begin(),neighbors[i].end());
            neighbors[i].insert(std::lower_bound(neighbors[i].begin(),neighbors[i].end(),i),i);
            for (const auto k:neighbors[i]) if (jobs[k].active) reserved_service[i]+=jobs[k].service;
            require(reserved_service[i]<=local_window_us,"baseline exceeds overlapping service window");
        }
        if (!restricted) for (unsigned i=0;i<jobs.size();++i) {
            const int share=6000/int(1+neighbors[i].size());
            jobs[i].service_cap=std::min(jobs[i].service_cap,share);
            for (auto k:neighbors[i]) jobs[k].service_cap=std::min(jobs[k].service_cap,share);
        }
        if (joint) for (const auto& lane:per_plane) for (unsigned k=0;k<lane.size();++k) {
            auto& w=jobs[lane[k]];
            require((w.optional || w.rate_core)==bool(k%2) && (!k || w.release-jobs[lane[k-1]].release==90*ms)
                    && (restricted || w.service<=w.service_cap),"invalid joint reservation grid");
        }
        if (patch) {
            unsigned optional=0, matches=0;
            const Ns root=gate_patch.at("probe_ms").get<Ns>()*ms;
            const auto owner=gate_patch.at("vehicle").get<std::string>();
            for (std::size_t i=0;i<per_plane.size();++i) {
                const auto& lane=per_plane[i];
                for (std::size_t k=0;k<lane.size();++k) {
                    const auto& w=jobs[lane[k]];
                    require(w.service<=w.service_cap,"B fixed reservation exceeds local share");
                    optional+=w.optional;
                    if (names[i]==owner && w.release==origin+root) {
                        require(k+3<lane.size() && !w.optional && jobs[lane[k+1]].optional &&
                            jobs[lane[k+1]].release==w.release+90*ms && !jobs[lane[k+2]].optional &&
                            jobs[lane[k+2]].release==w.release+180*ms && !jobs[lane[k+3]].optional &&
                            jobs[lane[k+3]].release-jobs[lane[k+2]].release+55*ms<=250*ms,
                            "invalid gate patch or recovery neighbors");
                        ++matches;
                    }
                }
            }
            require(optional==1 && matches==1,"gate patch must reserve exactly one midpoint");
        }
    }
    require(required<=budget,"pipeline table exceeds device reservation");
    require(!elastic || rate_used<=rate_limit,"protected midpoints exceed whole-flight rate budget");
    if (!trial_id.empty()) require(required/costs.at("16").at("api_us").get<int>()<=6389,"flight count budget exceeded");
    typedef fleet24::Time CalendarTime;
    std::vector<CalendarTime> ends(jobs.size()), rebuild;
    rebuild.reserve(jobs.size());
    const auto slot=[&](unsigned i,int service) {
        const auto& w=jobs[i];
        const auto r=relative(w.release)/1000;
        return fleet24::Slot{r+24000,r+freshness/1000-6000,service};
    };
    if (calendar) {
        const auto result=fleet24::check(ends,0,ends.size()-1,0,[&](std::size_t i){
            return slot(i,jobs[i].active?jobs[i].service:0);
        },rebuild,false);
        if (!result.fits) throw std::runtime_error("fixed-order baseline fails task "+std::to_string(result.end+1));
        ends.swap(rebuild);
    }
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<Work*> ready(names.size());
    Ns spent=0;
    std::size_t completed=0;
    std::size_t cursor=0;
    CalendarTime busy_until=0;
    std::vector<std::uint64_t> matched_versions(names.size());
    std::vector<std::array<bool,4>> gate_used(names.size());
    unsigned gust_used=0;
    struct RateGroup {
        std::vector<unsigned> slots;
        Ns freeze=0;
        int quota=0;
        bool decided=false;
    };
    constexpr int group_ms=24;
    constexpr int groups_per_epoch=(180+group_ms-1)/group_ms;
    const auto rate_group_index=[&](Ns release) {
        const auto t=relative(release)/ms;
        return std::size_t(t/180)*groups_per_epoch+(t%180)/group_ms;
    };
    std::vector<RateGroup> group_at((std::size_t(horizon/(180*ms))+1)*groups_per_epoch);
    if (rotate || elastic) for (unsigned i=0;i<jobs.size();++i) if (gust ? jobs[i].rate_candidate : jobs[i].optional || jobs[i].rate_core) {
        const auto bucket=rate_group_index(jobs[i].release);
        auto& group=group_at[bucket];
        if (!group.freeze) {
            group.freeze=jobs[i].release-55*ms;
            if (rotate) group.quota=settings.at("rate_quota").value(std::to_string(bucket),0);
        }
        if (rotate || jobs[i].rate_candidate) group.slots.push_back(i);
    }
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
            if (elastic) {
                std::lock_guard<std::mutex> lock(mutex);
                matched_versions[plane]=s.id;
            }
        };
        const auto describe=[&](const Sample& s) {
            const auto t=std::max(0.,(s.position[0]-start_x[plane])/forward[plane]);
            const auto ref=guides[plane].evaluate(t);
            const double e=s.position[1]-ref.position[1];
            const double slope=s.velocity[1]-ref.velocity[1]*s.velocity[0]/forward[plane];
            int phase=0;
            for (const auto& bend:settings.at("bends").at(plane)) {
                const double a=bend.at(0), b=bend.at(1);
                if (t>=a && t<b+.45*1.6/forward[plane]) {phase=t<(a+b)/2 ? 1 : 2; break;}
            }
            const bool outward=std::abs(e)>.01 && e*slope>0.;
            return std::make_pair(2*phase+int(outward), e*slope>=0. ? std::abs(slope) : 0.);
        };
        const auto& lane=per_plane[plane];
        for (unsigned k=0;k<lane.size();++k) {
            const unsigned index=lane[k];
            auto& w=jobs[index];
            const bool probe=patch && names[plane]==gate_patch.at("vehicle").get<std::string>() &&
                             relative(w.release)/ms==gate_patch.at("probe_ms").get<Ns>();
            if (probe) w.log["gate_decision"]={{"status","missing_matched_receipt"}};
            if (elastic && w.rate_core) w.log["rate_selection"]="protected";
            if (elastic && w.optional && !w.rate_candidate) w.log["rate_selection"]="outside_window";
            if ((rotate && w.optional) || (elastic && w.rate_candidate)) {
                auto& group=group_at[rate_group_index(w.release)];
                until(group.freeze);
                std::lock_guard<std::mutex> lock(mutex);
                if (!group.decided) {
                    group.decided=true;
                    const auto started=now();
                    std::vector<unsigned> ranked;
                    for (const auto i:group.slots) {
                        const auto& job=jobs[i];
                        if (job.proposal_sample && job.proposed_at<=group.freeze &&
                            started-job.proposal_sample<=freshness && started+ms<job.release &&
                            job.release+55*ms<=job.proposal_adopted+250*ms &&
                            (!elastic || (job.proposal_latest<=group.freeze &&
                                         job.proposal_version==matched_versions[job.owner]))) {
                            if (!elastic || job.rate_score>0.) ranked.push_back(i);
                            else jobs[i].log["rate_selection"]=gust && job.rate_bound<0. ? "no_threshold" : "no_request";
                        }
                    }
                    std::sort(ranked.begin(),ranked.end(),[&](unsigned a,unsigned b){
                        return std::make_tuple(-jobs[a].rate_score,jobs[a].release,a)<
                               std::make_tuple(-jobs[b].rate_score,jobs[b].release,b);
                    });
                    int filled=0;
                    for (const auto i:ranked) {
                        auto& job=jobs[i];
                        const char* outcome=elastic ? "budget_or_time" : "quota";
                        if (elastic) {
                            const auto check_at=now();
                            const auto first=cursor;
                            const auto begin=std::max(busy_until,relative(check_at)/1000);
                            const auto current=[&](Ns t) {
                                return !aborted && job.proposal_version==matched_versions[job.owner] &&
                                    t-job.proposal_sample<=freshness && t+ms<job.release && t-started<ms;
                            };
                            if (gust && !gust_enable) outcome="shadow_request";
                            else if (gust && gate_used[job.owner][job.rate_gate]) outcome="gate_limit";
                            else if (rate_used>=rate_limit || required+job.cost>budget || (gust && gust_used>=90)) outcome="whole_budget";
                            else if (!current(check_at) || i<first) outcome="decision_expired";
                            else if (i-first>=128) outcome="scan_limit";
                            else {
                                const auto result=fleet24::check(ends,first,i,begin,[&](std::size_t k){
                                    if (k-first==128) return fleet24::Slot{0,0,1};
                                    return slot(k,k==i || jobs[k].active?jobs[k].service:0);
                                },rebuild);
                                const auto commit=now();
                                outcome=result.fits ? "decision_expired" : result.end-first==128 ?
                                    "scan_limit" : "calendar_rejected";
                                if (result.fits && current(commit)) {
                                    std::copy(rebuild.begin(),rebuild.end(),ends.begin()+first);
                                    job.active=true; ++filled; ++rate_used; required+=job.cost;
                                    if (gust) { gate_used[job.owner][job.rate_gate]=true; ++gust_used; }
                                    job.log["period_ms"]=90;
                                    outcome="installed";
                                }
                                job.log["rate_check"]={{"cursor",first+1},{"busy_until_us",busy_until},
                                    {"begin_us",begin},{"checked",rebuild.size()},{"fits",result.fits},
                                    {"end",result.end+1},{"at_ns",relative(check_at)},{"commit_ns",relative(commit)},
                                    {"elapsed_us",(commit-check_at)/1000}};
                            }
                        } else if (filled<group.quota) {
                            const auto begin=std::max(busy_until,relative(now())/1000);
                            outcome="calendar_or_budget";
                            if (i>=cursor && i-cursor<128 && required+job.cost<=budget && now()-started<ms) {
                                const auto result=fleet24::check(ends,cursor,i,begin,[&](std::size_t k){
                                    if (k-cursor==128) return fleet24::Slot{0,0,1};
                                    return slot(k,k==i || jobs[k].active?jobs[k].service:0);
                                },rebuild);
                                if (result.fits && now()+ms<job.release && now()-started<ms) {
                                    std::copy(rebuild.begin(),rebuild.end(),ends.begin()+cursor);
                                    job.active=true; ++filled; required+=job.cost;
                                    job.log["period_ms"]=90;
                                    outcome="installed";
                                }
                            }
                        }
                        job.log["rate_selection"]=outcome;
                    }
                    Json visible=Json::array();
                    for (auto i:ranked) visible.push_back(jobs[i].tag);
                    jobs[group.slots.front()].log["rate_group"]={{"frozen_ns",relative(group.freeze)},
                        {"budget",group.quota},{"filled",filled},{"eligible",visible},{"elapsed_us",(now()-started)/1000}};
                    if (elastic) {
                        auto& log=jobs[group.slots.front()].log["rate_group"];
                        log["budget"]=rate_limit; log["whole_used"]=rate_used;
                        log["started_ns"]=relative(started);
                    }
                    for (auto i:group.slots) if (!jobs[i].log.count("rate_selection"))
                        jobs[i].log["rate_selection"]="state_missing_or_stale";
                }
            }
            if (!w.active) {
                w.log["status"]="unused_opportunity";
                {std::lock_guard<std::mutex> lock(mutex); w.retired=true; ++completed;}
                cv.notify_all();
                continue;
            }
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
                    if (speed_study || (window_trace && relative(w.release)>=17000*ms && relative(w.release)<=20200*ms))
                        w.log["raw237"]=w.input.raw;
                    if (speed_study && joint) {
                        const auto t=std::max(0.,(w.input.position[0]-start_x[plane])/forward[plane]);
                        const auto ref=guides[plane].evaluate(t);
                        w.log["route_progress"]={{"s",t},{"position",ref.position},{"velocity",ref.velocity},
                            {"acceleration",ref.acceleration},{"group",describe(w.input).first},
                            {"remaining_m",std::max(0.,finish_x[plane]-w.input.position[0])}};
                    }
                    if (joint) w.weight=1.+describe(w.input).second*.180/.08;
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
                        if (window_trace || speed_study) {
                            w.log["dnn_output"]=w.output;
                            w.log["command_rates_throttle"]={u.roll_rate,u.pitch_rate,u.yaw_rate,u.throttle};
                        }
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
                                    record_receipt(w,s);
                                    if (probe) {
                                        auto& mid=jobs[lane[k+1]];
                                        auto& end=jobs[lane[k+2]];
                                        const auto g=gate_patch.at("geometry");
                                        const double dx=s.position[0]-g["x"].get<double>();
                                        const double dy=s.position[1]-g["y"].get<double>();
                                        const double nx=g["nx"], ny=g["ny"];
                                        const double v=s.velocity[0]*nx+s.velocity[1]*ny;
                                        const double eta=v>.3 ? -(dx*nx+dy*ny)/v : -1.;
                                        const double projected=-ny*(dx+eta*s.velocity[0])+nx*(dy+eta*s.velocity[1]);
                                        const auto ref=guides[plane].evaluate(std::max(0.,s.position[0]/1.6));
                                        const double ey=s.position[1]-ref.position[1];
                                        const double slope=s.velocity[1]-ref.velocity[1]*s.velocity[0]/1.6;
                                        const auto state=describe(s);
                                        const int side=gate_patch.at("side");
                                        const bool trigger=side*ey>=gate_patch.at("min_error_m").get<double>() &&
                                            side*slope>=gate_patch.at("min_growth_mps").get<double>() && side*projected>0.;
                                        const auto& pool=pools[state.first];
                                        joint_policy::Choice pick;
                                        const char* outcome="below_threshold";
                                        Ns decision_ns=0;
                                        {
                                            std::lock_guard<std::mutex> lock(mutex);
                                            const Ns current=now();
                                            decision_ns=relative(current);
                                            const auto cutoff=std::min(mid.release+55*ms,clock.earliest(s.adopted)+250*ms);
                                            const auto later=end.release+55*ms;
                                            const int room=int(budget-required+end.cost);
                                            if (trigger) pick=joint_policy::choose(pool,pool[4].mse,state.second,price,
                                                          room,end.service_cap,mid.service_cap);
                                            if (aborted || version!=w.tag || clock.latest(s.adopted)>w.cutoff ||
                                                clock.latest(s.stamp)>current || current-clock.earliest(s.stamp)>freshness)
                                                outcome="state_invalid";
                                            else if (trigger) {
                                                const Ns first=pick.calls==2 ? mid.release : end.release;
                                                if (current+ms>=mid.release || cutoff<mid.release+24*ms ||
                                                    later>clock.earliest(s.adopted)+250*ms ||
                                                    eta<gate_patch.at("reaction_s").get<double>()+double(first-current+55*ms)/1.e9)
                                                    outcome="too_late";
                                                else if (!pick.calls) outcome="cost_or_service";
                                                else if (pick.calls==1 && pick.id==end.model) outcome="same_as_B";
                                                else if (!gate_patch.at("enable").get<bool>()) outcome="shadow_would_install";
                                                else {
                                                    const auto& model=pool[pick.id-1];
                                                    required+=pick.cost-end.cost;
                                                    end.model=model.id; end.cost=model.api; end.service=model.service;
                                                    end.log["model"]=model.id;
                                                    if (pick.calls==2) {
                                                        mid.active=true; mid.model=model.id; mid.cost=model.api; mid.service=model.service;
                                                        mid.log["model"]=model.id;
                                                    }
                                                    outcome="installed";
                                                }
                                            }
                                        }
                                        w.log["gate_decision"]={{"status",outcome},{"trigger",trigger},{"state_tag",s.id},
                                            {"sample_server_ns",s.stamp},{"state_adopted_server_ns",s.adopted},
                                            {"decision_ns",decision_ns},{"position",s.position},{"velocity",s.velocity},
                                            {"ey_m",ey},{"slope_mps",slope},{"projected_gate_y_m",projected},{"eta_s",eta},
                                            {"model",pick.id},{"calls",pick.calls},{"mid_tag",mid.tag},{"end_tag",end.tag}};
                                    }
                                    if ((rotate || elastic) && !w.optional && k+1<lane.size() && jobs[lane[k+1]].optional &&
                                        (!elastic || jobs[lane[k+1]].rate_candidate) &&
                                        clock.latest(s.adopted)<=w.cutoff) {
                                        const auto state=describe(s);
                                        const auto t_sample=clock.earliest(s.stamp);
                                        const auto next_release=gust ? jobs[lane.at(k+2)].release : w.release+180*ms;
                                        const double h=elastic ? double(next_release-t_sample)/1.e9 : .180;
                                        double ey=0., future=0., growth=state.second*.180;
                                        if (elastic) {
                                            const auto ref=guides[plane].evaluate((s.position[0]-start_x[plane])/5.);
                                            const auto next=guides[plane].evaluate((s.position[0]+s.velocity[0]*h-start_x[plane])/5.);
                                            ey=s.position[1]-ref.position[1];
                                            future=s.position[1]+s.velocity[1]*h-next.position[1];
                                            growth=std::max(0.,std::abs(future)-std::abs(ey));
                                        }
                                        std::lock_guard<std::mutex> lock(mutex);
                                        auto& mid=jobs[lane[k+1]];
                                        mid.proposed_at=now();
                                        mid.proposal_sample=t_sample;
                                        mid.proposal_latest=clock.latest(s.stamp);
                                        mid.proposal_adopted=clock.earliest(s.adopted);
                                        mid.proposal_version=s.id;
                                        const double drift=growth/.08;
                                        mid.rate_score=.75*drift*drift-price*mid.cost/100.;
                                        if (gust) mid.rate_score=mid.rate_bound>=0. && h>0. &&
                                            (!require_growth || growth>0.) ?
                                            std::max(0.,std::abs(future)-mid.rate_bound)/(mid.cost/1000.) : 0.;
                                        mid.log["rate_proposal"]={{"anchor",w.tag},{"gain",mid.rate_score},
                                            {"growth_mps",state.second},{"group",state.first},
                                            {"visible_ns",relative(mid.proposed_at)},{"sample_ns",relative(mid.proposal_sample)}};
                                        if (elastic) {
                                            auto& p=mid.log["rate_proposal"];
                                            p["state_tag"]=s.id; p["sample_latest_ns"]=relative(mid.proposal_latest);
                                            p["adopted_ns"]=relative(mid.proposal_adopted);
                                            p["position"]=s.position; p["velocity"]=s.velocity;
                                            p["h_s"]=h; p["ey_m"]=ey; p["predicted_ey_m"]=future; p["growth_m"]=growth;
                                            if (gust) p["forecast_release_ns"]=relative(next_release);
                                        }
                                    }
                                    if (joint && !rotate && !elastic && !w.optional && k+2<lane.size() && clock.latest(s.adopted)<=w.cutoff) {
                                        const auto started=now();
                                        const auto state=describe(s);
                                        auto& mid=jobs[lane[k+1]];
                                        auto& end=jobs[lane[k+2]];
                                        const auto& pool=pools[state.first];
                                        const auto& base=pool[end.model-1];
                                        joint_policy::Choice pick;
                                        const char* outcome="no_feasible_change";
                                        int room=0, end_room=end.service_cap, mid_room=mid.service_cap;
                                        int shared_room=std::numeric_limits<int>::max();
                                        {
                                            std::lock_guard<std::mutex> lock(mutex);
                                            room=int(budget-required+end.cost);
                                            if (restricted && !calendar) {
                                                const auto& e=neighbors[lane[k+2]];
                                                const auto& m=neighbors[lane[k+1]];
                                                end_room=mid_room=local_window_us;
                                                for (auto x:e) {
                                                    const int headroom=local_window_us-reserved_service[x]+end.service;
                                                    end_room=std::min(end_room,headroom);
                                                    if (std::binary_search(m.begin(),m.end(),x)) shared_room=std::min(shared_room,headroom);
                                                }
                                                for (auto x:m) if (!std::binary_search(e.begin(),e.end(),x))
                                                    mid_room=std::min(mid_room,local_window_us-reserved_service[x]);
                                            }
                                            pick=joint_policy::choose(pool,pool[normalizer_id-1].mse,state.second,price,
                                                room,end_room,mid_room,shared_room);
                                            const auto commit=now();
                                            if (aborted || clock.latest(s.stamp)>commit || commit-clock.earliest(s.stamp)>freshness ||
                                                commit+ms>=mid.release || end.release+55*ms>clock.earliest(s.adopted)+250*ms)
                                                outcome="expired_or_unmatched";
                                            else if (pick.calls && (pick.calls==2 || pick.id!=base.id)) {
                                                const auto& m=pool[pick.id-1];
                                                bool feasible=true;
                                                if (calendar) {
                                                    const std::size_t first=cursor, last=lane[k+2];
                                                    const auto begin=std::max(busy_until,relative(commit)/1000);
                                                    constexpr std::size_t max_checked=128;
                                                    if (first>lane[k+1] || last-first>=max_checked) feasible=false;
                                                    else {
                                                        const auto result=fleet24::check(ends,first,last,begin,[&](std::size_t i){
                                                            if (i-first==max_checked) return fleet24::Slot{0,0,1};
                                                            const auto& j=jobs[i];
                                                            const auto p=i==last || (i==lane[k+1] && pick.calls==2)?m.service:
                                                                j.active?j.service:0;
                                                            return slot(i,p);
                                                        },rebuild);
                                                        feasible=result.fits && now()+ms<mid.release && now()-started<ms;
                                                        w.log["calendar_checked"]=rebuild.size();
                                                        if (feasible) std::copy(rebuild.begin(),rebuild.end(),ends.begin()+first);
                                                    }
                                                }
                                                if (feasible) {
                                                    required+=pick.cost-end.cost;
                                                    if (restricted && !calendar) {
                                                        for (auto x:neighbors[lane[k+2]]) reserved_service[x]+=m.service-end.service;
                                                        if (pick.calls==2) for (auto x:neighbors[lane[k+1]]) reserved_service[x]+=m.service;
                                                    }
                                                    end.model=m.id; end.cost=m.api; end.service=m.service;
                                                    if (pick.calls==2) {
                                                        mid.active=true; mid.model=m.id; mid.cost=m.api; mid.service=m.service;
                                                    }
                                                    outcome="installed";
                                                } else {
                                                    outcome="calendar_rejected";
                                                }
                                            } else if (pick.calls) outcome="keep";
                                        }
                                        for (auto* changed:{&mid,&end}) if (changed->active) {
                                            changed->log["model"]=changed->model;
                                            changed->log["period_ms"]=mid.active ? 90 : 180;
                                        }
                                        w.log["joint_decision"]={{"state_tag",s.id},{"group",state.first},
                                            {"sample_server_ns",s.stamp},{"growth_mps",state.second},{"score",pick.calls ? Json(pick.score) : Json(nullptr)},
                                            {"calls",pick.calls},{"model",pick.id},{"status",outcome},{"mid_tag",mid.tag},
                                            {"end_tag",end.tag},{"decision_us",(now()-started)/1000}};
                                        if (dispatch_audit) w.log["joint_inputs"]={{"room_us",room},
                                            {"end_service_us",end_room},{"mid_service_us",mid_room},{"shared_service_us",shared_room}};
                                    }
                                    break;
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
                w.retired=true;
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
                if (!next || (policy!="fifo" ? std::tie(w->cutoff,w->ready,w->tag)<std::tie((*next)->cutoff,(*next)->ready,(*next)->tag)
                                           : std::tie(w->ready,w->tag)<std::tie((*next)->ready,(*next)->tag))) next=&w;
            }
            if (calendar) {
                while (cursor<jobs.size() && jobs[cursor].retired) ++cursor;
                next=nullptr;
                if (cursor<jobs.size()) for (auto& w:ready) if (w==&jobs[cursor]) next=&w;
            }
            if (!next) { cv.wait(lock); continue; }
            std::array<joint_policy::Ready,3> group{};
            std::array<std::uint64_t,3> tags{};
            std::array<Ns,3> cutoffs{}, readiness{};
            int count=0;
            Ns decision_start=0;
            std::uint64_t edf_tag=0;
            if (restricted) {
                std::vector<joint_policy::Ready> full;
                full.reserve(ready.size());
                for (std::size_t owner=0;owner<ready.size();++owner) if (ready[owner]) {
                    const auto& job=*ready[owner];
                    full.push_back({int(owner),job.service,job.cutoff/1000,job.ready/1000,job.weight});
                }
                count=int(full.size());
                edf_tag=(*next)->tag;
                decision_start=now();
                if (joint && !calendar && dispatch_mode=="sigma" && count>1)
                    next=&ready[joint_policy::dispatch_bounded(full,decision_start/1000)];
                if (count>1) for (const auto& r:full) {
                    const auto& job=*ready[r.owner];
                    (*next)->dispatch_jobs.push_back({job.tag,job.cutoff,job.ready,r});
                }
            } else if (joint) {
                for (int owner=0;owner<3;++owner) if (ready[owner]) {
                    const auto& job=*ready[owner];
                    group[count]={owner,job.service,job.cutoff/1000,job.ready/1000,job.weight};
                    if (dispatch_audit) {
                        tags[count]=job.tag; cutoffs[count]=job.cutoff; readiness[count]=job.ready;
                    }
                    ++count;
                }
                edf_tag=(*next)->tag;
                decision_start=now();
                if (dispatch_mode=="sigma" && (!dispatch_audit || count>1))
                    next=&ready[joint_policy::dispatch(group,count,decision_start/1000)];
            }
            const auto decision_cost=dispatch_audit ? now()-decision_start : 0;
            auto& w=**next;
            *next=nullptr;
            if (calendar) {
                ++cursor;
                busy_until=relative(now())/1000+w.service;
            }
            lock.unlock();
            w.log["dispatch_ns"]=relative(now());
            if (joint || restricted) {
                w.log["ready_count"]=count;
                w.log["edf_first_tag"]=edf_tag;
            }
            if (dispatch_audit) {
                w.dispatch_choice=decision_cost;
                if (count>1) {
                    w.dispatch_start=decision_start;
                    w.dispatch_count=count;
                    if (!restricted) for (int i=0;i<count;++i)
                        w.dispatch_jobs.push_back({tags[i],cutoffs[i],readiness[i],group[i]});
                }
            }
            if (now()+(joint ? 6 : 5)*ms+w.service*1000>=w.cutoff || spent+w.cost>budget)
                w.log["status"]=spent+w.cost>budget ? "dpu_budget_exhausted" : "late_before_dpu";
            else {
                w.log["dpu_start_ns"]=relative(now());
                const auto result=dpu.infer(w.model,w.input.raw);
                w.log["dpu_done_ns"]=relative(now());
                const Ns use=result.run_end_us-result.run_start_us;
                w.log["dpu_run_us"]=use;
                if (restricted && use>0) {
                    const auto api_end=w.log.at("dpu_done_ns").get<Ns>()-Ns(result.end_us-result.run_end_us)*1000;
                    w.log["dpu_api_start_ns"]=api_end-use*1000;
                    w.log["dpu_api_end_ns"]=api_end;
                    w.log["ps_dpu_service_us"]=result.end_us-result.start_us;
                }
                w.log["inferred_model"]=w.model;
                if (speed_study) w.log["saturated_input_channels"]=result.rejected_channels;
                spent+=use;
                if (!result.status) std::copy_n(result.output.begin(),w.output.size(),w.output.begin());
                else {
                    w.log["status"]="inference_rejected";
                    w.log["rejected_channels"]=result.rejected_channels;
                }
            }
            lock.lock();
            if (joint || patch) required+=std::max<Ns>(0,w.log.value("dpu_run_us",Ns(0))-w.cost);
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
    for (auto& job:jobs) {
        if (dispatch_audit && job.log.count("dispatch_ns")) job.log["dispatch_choice_ns"]=job.dispatch_choice;
        if (job.dispatch_count>1) {
            auto list=Json::array();
            for (int i=0;i<job.dispatch_count;++i) {
                const auto& e=job.dispatch_jobs[i];
                list.push_back({{"tag",e.tag},{"owner",e.item.owner},{"service_us",e.item.service},{"weight",e.item.weight},
                                {"cutoff_ps_ns",e.cutoff},{"ready_ps_ns",e.ready}});
            }
            job.log["dispatch_snapshot"]={{"time_ps_ns",job.dispatch_start},{"jobs",std::move(list)}};
        }
        rows.push_back(std::move(job.log));
    }
    return {{"clock_consistent",consistent},{"clock_offset_ns",{clock.low,clock.high}},{"trial_id",trial_id},
        {"server_origin_ns",clock.server_cutoff(origin)},{"dpu_us",spent},{"requests",rows},
        {"dpu",dpu.identity()},{"pipeline",true},{"ready_policy",policy},{"joint_dispatch",dispatch_mode}};
}
