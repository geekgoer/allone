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
        Ns previous_adopted=0, successor=0;
        std::uint64_t tag=0;
        int model=0, cost=0, service=0, service_cap=6000;
        double weight=1.;
        std::vector<ReadyLog> dispatch_jobs;
        Ns dispatch_choice=0, dispatch_start=0;
        int dispatch_count=0;
        bool computed=false, optional=false, active=true;
        bool retired=false, dispatched=false;
        bool time_joint_yielded=false;
        bool recovery_extra=false, recovery_withdrawn=false;
        Ns proposal_sample=0, proposal_latest=0, proposal_adopted=0, proposed_at=0;
        std::uint64_t proposal_version=0;
        std::size_t owner=0;
        unsigned lane_index=0, misses=0;
        unsigned next_base=0, second_base=0, base_before=0;
        bool frequency_extra=false, frequency_enabled=false;
        bool rate_core=false, rate_candidate=false;
        int rate_gate=0;
        double rate_score=0., rate_bound=-1.;
        int risk_index=-1;
    };
    const auto& settings=cfg.at("joint18");
    const auto& costs=settings.at("costs");
    const bool restricted=settings.count("allowed_models")!=0;
    const bool seven_models=settings.value("seven_models",false);
    const bool six_models=!seven_models && settings.count("normalizer_model")!=0;
    const bool calendar=settings.value("fixed_order_calendar",false);
    const bool fleet60=settings.value("fleet60_study",false);
    const auto fleet48=settings.value("fleet48_mode",std::string());
    const bool fleet48_trial=!fleet48.empty();
    const bool best_effort=settings.value("fleet60_best_effort",false);
    const auto continuity_mode=settings.value("fleet60_continuity",std::string());
    const bool continuity_trial=!continuity_mode.empty();
    const bool ready_edf=continuity_trial && continuity_mode!="O";
    const bool protect=continuity_mode=="P" || continuity_mode=="G" || continuity_mode=="Q";
    const bool screen_extra=continuity_mode=="G" || continuity_mode=="Q";
    const bool next2=continuity_mode=="Q";
    const auto next2_settings=settings.value("fleet60_next2",Json::object());
    const bool next2_trial=!next2_settings.empty();
    require(!screen_extra || next2_trial,"missing fleet service calibration");
    admission_next2::Profile next2_profile;
    if (next2_trial) {
        next2_profile={next2_settings.at("step_ns"),next2_settings.at("infer_ns"),
            next2_settings.at("ready_ns"),next2_settings.at("slow_ready_ns"),{}};
        const auto& margin=next2_settings.at("margin_ns");
        require(margin.size()==next2_profile.margin.size(),"invalid fleet service margins");
        for (unsigned i=0;i<margin.size();++i) next2_profile.margin[i]=margin.at(i).get<Ns>();
        require(next2_profile.infer>0 && next2_profile.step>=next2_profile.infer &&
                next2_profile.slow_ready>=next2_profile.ready && next2_profile.ready>0,
                "invalid fleet service calibration");
    }
    const bool risk=settings.count("gate_risk")!=0;
    const auto risk_spec=settings.value("gate_risk",Json::object());
    const auto continuity=settings.value("recovery",Json::object());
    const bool time_joint=continuity.value("time_joint",false);
    const bool time_joint_order=continuity.value("time_joint_order",false);
    const bool base19=continuity.value("base19",false);
    const bool hetero_grid=continuity.value("hetero_grid",false);
    const bool window_guard=continuity.value("online_windows",false);
    const bool limit_planning=continuity.value("limited_planning",false);
    const bool lite=continuity.value("risk_lite",false);
    const bool transfer_shadow=continuity.value("transfer_shadow",false);
    const int midpoint_ms=continuity.value("midpoint_ms",90);
    const auto recovery_mode=continuity.value("mode",std::string());
    const auto segment_mode=continuity.value("segment_mode",std::string("whole"));
#ifdef FALCON_SEVEN_SEGMENTS
    const bool segment_mechanism=continuity.value("segment_mechanism",false);
    const bool segment_shadow=continuity.value("segment_shadow",false);
    const auto phase_policy=continuity.value("segment_phase",Json::object());
    const bool phase_segment=!phase_policy.empty();
    const auto phase_step=phase_policy.value("step_us",3000);
    const auto phase_delivery=phase_policy.value("delivery_us",1400);
    const auto phase_error=phase_policy.value("phase_error_us",1500);
    const auto phase_drift=phase_policy.value("drift_us_per_step",0.);
    const auto phase_short_loss=phase_policy.value("short_loss",0.);
    const auto phase_long_loss=phase_policy.value("long_loss",0.);
    const auto phase_resolution=phase_policy.value("resolution",0.);
    const bool phase_physical=phase_policy.value("physical_evidence",false);
    require(!phase_segment || (segment_mode=="yield" && phase_step>=1000 && phase_step<=10000 &&
        phase_delivery>=0 && phase_delivery<=6000 && phase_error>=0 && phase_error<=10000 &&
        std::isfinite(phase_drift) && phase_drift>=0. && std::isfinite(phase_resolution) && phase_resolution>=0. &&
        std::isfinite(phase_short_loss) && phase_short_loss>=0. && std::isfinite(phase_long_loss) && phase_long_loss>=0. &&
        (!phase_physical || phase_policy.value("evidence_id",std::string()).size()>0)),"invalid segment physical-phase policy");
    const int segment_ready_us=continuity.value("segment_ready_prediction_us",4700);
    const Ns segment_first_us=continuity.value("segment_window_start_us",0);
    const Ns segment_last_us=continuity.value("segment_window_end_us",std::numeric_limits<int>::max());
    require(segment_ready_us>=0 && segment_ready_us<=24000 &&
            segment_first_us>=0 && segment_first_us<segment_last_us,"invalid segment observation window");
    struct SplitChoice {
        std::unique_ptr<segment::SplitDpu> engine;
        int front, tail, resumed, api;
    };
    std::array<SplitChoice,25> split_models{};
    require(segment_mode=="whole" || (seven_models && calendar &&
            (segment_mode=="split" || segment_mode=="yield" || segment_mode=="wait")),
            "invalid seven-model segment mode");
    if (segment_mode=="split" || segment_mode=="yield") {
        for (const auto& choice:continuity.at("segments")) {
            const int m=choice.at("model");
            require(m>=1 && m<static_cast<int>(split_models.size()) && !split_models[m].engine,
                    "duplicate or invalid segment model");
            const int cut=choice.at("cut");
            const auto spec=std::find_if(std::begin(segment::kCuts),std::end(segment::kCuts),
                [&](const auto& s){return s.model==m && s.cut==cut;});
            require(spec!=std::end(segment::kCuts),"segment kernel unavailable");
            const int front=choice.at("front_us"), tail=choice.at("tail_us");
            const int resumed=choice.at("resumed_us"), api=choice.at("api_us");
            require(front>0 && tail>0 && resumed>=tail && api>0 &&
                    api<=front+resumed && front+resumed<6000,"bad segment service reservation");
            split_models[m]={std::unique_ptr<segment::SplitDpu>(new segment::SplitDpu(*spec)),
                             front,tail,resumed,api};
        }
    }
#else
    require(segment_mode=="whole","segment mode requires the segment-linked build");
#endif
    const bool recovery_enabled=!recovery_mode.empty();
    const bool recovery_rank=recovery_mode=="slack";
    const bool recovery_admit=continuity.value("admission",false);
    require(!window_guard || !recovery_admit,"rolling guard requires one reservation writer");
    const bool recovery_exchange=continuity.value("exchange",false);
    const int recovery_service=continuity.value("reserve_service_us",0);
    const auto test_action=continuity.value("test_action",std::string());
    require((base19 && seven_models && time_joint && (midpoint_ms==65 || midpoint_ms==75 || midpoint_ms==90))
            || (!base19 && midpoint_ms==90),"invalid base 19 grid");
    require(base19 || !(hetero_grid || window_guard || limit_planning || transfer_shadow),"invalid rolling guard mode");
    require(!lite || (base19 && window_guard && limit_planning && !time_joint_order),"invalid risk-lite policy");
    require(!risk || calendar,"gate risk requires the fixed-order calendar");
    require(!calendar || six_models || seven_models,"fixed-order calendar requires a supported model menu");
    const bool rotate=settings.count("rate_quota")!=0;
    const bool elastic=settings.count("rate_elastic")!=0;
    const auto elastic_spec=settings.value("rate_elastic",Json::object());
    const bool gust=elastic_spec.count("gust_enable")!=0;
    const bool gust_enable=elastic_spec.value("gust_enable",false);
    const bool require_growth=elastic_spec.value("require_growth",true);
    const int rate_limit=elastic ? settings.at("rate_elastic").at("extras").get<int>() : 0;
    require((!rotate && !elastic) || (calendar && !(rotate && elastic)),"invalid rate admission policy");
    require(!elastic || (rate_limit>0 && rate_limit<=854),"invalid whole-flight rate budget");
    std::array<bool,25> allowed{};
    if (restricted) {
        for (int id:settings.at("allowed_models")) {
            require(id>=1 && id<static_cast<int>(allowed.size()) && (seven_models || id<=18) &&
                    !allowed[id],"invalid permitted model");
            allowed[id]=true;
        }
        const auto count=std::count(allowed.begin(),allowed.end(),true);
        if (seven_models) {
            require(count==7 && allowed[16] && allowed[19] && allowed[20] && allowed[21] &&
                    allowed[22] && allowed[23] && allowed[24] &&
                    settings.at("normalizer_model").get<int>()==16,"invalid seven-model menu");
            const auto identity=dpu.identity();
            require(identity.at("wire_tag_hex")=="6d2e8616f7f8bc1c","seven-model binary required");
        } else if (six_models)
            require(count==6 && allowed[3] && allowed[16] && allowed[7] && allowed[17] &&
                    allowed[2] && allowed[6] && settings.at("normalizer_model").get<int>()==16,"invalid six-model menu");
        else require(count==10 && allowed[8],"invalid ten-model menu");
    } else std::fill(allowed.begin()+1,allowed.begin()+19,true);
    require(!(six_models || seven_models) || restricted,"explicit model menu required");
    require(!seven_models || (calendar && !risk),"seven models require the reservation pipeline");
    const int normalizer_id=six_models || seven_models ? 16 : restricted ? 8 : 5;
    auto trial_models=allowed;
    if (risk) {
        trial_models.fill(false);
        for (int id:{16,3,7}) trial_models[id]=allowed[id];
    }
    const int local_window_us=restricted ? settings.at("local_service_us").get<int>() : 6000;
    require(local_window_us>0 && local_window_us<55000,"invalid local service window");
    const auto policy=settings.value("ready_policy",std::string("edf"));
    const bool joint=policy=="joint18_v1";
    require(!seven_models || !joint,"seven models require the fixed calendar dispatcher");
    const Ns delivery_ns=(joint || base19 ? 6 : 5)*ms;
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
    const bool reassign=continuity.count("reassign")!=0;
    if (joint || patch || risk || reassign || (base19 && continuity.count("gate3_time_s"))) {
        for (const auto& layout:cfg.at("layouts")) guides.push_back(f::Trajectory::from_layout(layout));
    }
    if (joint || patch) {
        price=settings.at("price_per_100us");
        require(std::isfinite(price) && price>0.,"invalid joint price");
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
    require(!best_effort || fleet60,"overload fallback requires the fleet study");
    require(!continuity_trial || ((fleet60 && layouts.size()==60 || fleet48_trial) && !best_effort &&
        (continuity_mode=="O" || continuity_mode=="D" || protect)),
        "invalid continuity experiment settings");
    require(!fleet60 || (seven_models && base19 && calendar && segment_mode=="whole" &&
                        budget==horizon/1000 && !rotate && !elastic && !recovery_admit),
            "invalid fleet study settings");
    require(!fleet48_trial || (!fleet60 && seven_models && base19 && calendar && segment_mode=="whole" &&
            budget==horizon/1000 && (layouts.size()==3 || layouts.size()==48) && !rotate && !elastic && !recovery_admit &&
            (fleet48=="fixed" || fleet48=="route" || fleet48=="online") &&
            (continuity_mode=="D" || continuity_mode=="O")),"invalid 48-aircraft experiment settings");
    require(layouts.size()>=1 && layouts.size()<=(fleet60 ? 60 : restricted ? 48 : 3) && table.size()>0 &&
            (speed_study ? route_finish>=16000*ms && route_finish<=24000*ms && horizon==route_finish+540*ms
                         : horizon==24000*ms),"invalid pipeline route");
    std::vector<std::string> names;
    for (std::size_t i=0;i<layouts.size();++i) names.push_back("Drone"+std::to_string(i+1));
    require(!recovery_enabled || (restricted && calendar && !joint && !risk &&
                 (!recovery_service || (recovery_service>=2129 && recovery_service<=3000)) &&
                 (test_action.empty() || names.size()==3)),"invalid recovery experiment settings");
    std::vector<double> forward(names.size(),1.6),start_x(names.size()),finish_x(names.size());
    if (speed_study) for (std::size_t i=0;i<layouts.size();++i) {
        const auto guide=f::Trajectory::from_layout(layouts.at(i));
        const auto initial=guide.evaluate(0.);
        forward[i]=initial.velocity[0]; start_x[i]=initial.position[0];
        finish_x[i]=guide.evaluate(double(route_finish)/1e9).position[0];
        require(std::isfinite(forward[i]) && forward[i]>0.,"invalid forward reference speed");
    }
    const auto dispatch_weight=[&](const Work& w){
        if (!continuity.count("gate3_time_s")) return 1.;
        const auto& s=w.input;
        const double t=std::max(0.,(s.position[0]-start_x[w.owner])/forward[w.owner]);
        const double lead=continuity.at("gate3_time_s").at(w.owner).get<double>()-t;
        const double m0=.50;
        if (lead<0. || lead>.75) return 1.;
        const auto ref=guides[w.owner].evaluate(t);
        const double e=s.position[1]-ref.position[1];
        const double slope=s.velocity[1]-ref.velocity[1]*s.velocity[0]/forward[w.owner];
        const double left=continuity.value("half_width_m",.50)-std::abs(e+std::min(.15,lead)*slope);
        return 1.+std::min(1.,std::max(0.,(m0-left)/m0));
    };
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
    const auto wire_base=cfg.value("trial_command_base",std::uint64_t(0));
    const auto wire_span=cfg.value("trial_command_span",8192u);
    require(fleet60 || fleet48_trial ? wire_span==32768 && wire_base!=0 :
                     wire_span==8192 || (seven_models && wire_span==16384),"invalid trial command span");
    require(!wire_base || (!trial_id.empty() && wire_base%wire_span==0 && table.size()<wire_span &&
                           wire_base<=((std::uint64_t(1)<<53)-wire_span)),"invalid trial command namespace");
    const auto wire=[&](std::uint64_t v){return v ? wire_base+v : v;};
    if (cfg.value("report_origin",false))
        std::cout<<Json{{"route_origin_ns",clock.server_cutoff(origin)},{"trial_id",trial_id}}.dump()<<std::endl;
    const auto relative=[&](Ns t){return t-origin;};
    const auto read_owned=[&](rpc::client& link,const std::string& name,std::uint64_t version,Sample& sample,
                              std::uint64_t alternate=0,SampleRead* diagnostic=nullptr){
        if (!read_sample(link,name,wire(version),sample,wire(alternate),nullptr,diagnostic)) return false;
        if (sample.id) sample.id-=wire_base;
        return true;
    };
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
        require(w.model>=1 && w.model<static_cast<int>(trial_models.size()) &&
                trial_models[w.model],"unpermitted pipeline model");
        require(!fleet60 || w.model==19,"fleet study uses model 19");
        require(fleet48!="online" || w.model==19,"online period experiment uses model 19");
        require((!rotate && !elastic) || w.model==16,"rate rotation uses only model 16");
        w.cost=costs.at(std::to_string(w.model)).at("api_us");
        w.service=(joint || patch) ? pools[0].at(w.model-1).service :
            restricted ? costs.at(std::to_string(w.model)).at("service_us").get<int>()+80 : w.cost;
        if (recovery_enabled) {
            require(time_joint || w.model==16,"recovery experiment requires model 16");
            if (!time_joint) w.service=std::max(w.service,recovery_service);
            w.recovery_extra=row.value("recovery_role",std::string())=="extra";
        }
        w.optional=row.value("optional",false);
        w.frequency_extra=row.value("study_role",std::string())=="inserted";
        w.frequency_enabled=!screen_extra || !w.frequency_extra;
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
        require(joint || patch || risk || recovery_enabled || !w.optional,"optional releases require adaptation");
        w.active=!w.optional;
        w.release=origin+row.at("release_ms").get<Ns>()*ms;
        w.tag=i+1;
        require(w.release>=origin && w.release<origin+horizon && w.cost>0,"invalid pipeline job");
        if (!per_plane[plane].empty())
            require(w.release>jobs[per_plane[plane].back()].release,"same aircraft releases out of order");
        w.lane_index=unsigned(per_plane[plane].size());
        per_plane[plane].push_back(i);
        if (w.active) required+=w.cost;
        w.log=row;
        w.log["tag"]=w.tag;
        w.log["stable_job_id"]=w.tag;
        if (wire_base) w.log["wire_id"]=wire(w.tag);
        w.log["release_ns"]=relative(w.release);
        w.log["worker"]=plane;
    }
    if (next2_trial) for (const auto& lane:per_plane) {
        unsigned first=0, second=0, count=0;
        for (auto k=lane.rbegin();k!=lane.rend();++k) {
            auto& w=jobs[*k];
            w.next_base=first; w.second_base=second;
            if (!w.frequency_extra) { second=first; first=unsigned(w.tag); }
        }
        for (const auto k:lane) {
            auto& w=jobs[k];
            w.base_before=count;
            if (!w.frequency_extra) ++count;
        }
    }
    if (recovery_enabled) for (const auto& lane:per_plane) {
        Ns successor=0;
        for (auto k=lane.rbegin();k!=lane.rend();++k) {
            auto& w=jobs[*k];
            w.successor=successor;
            if (w.recovery_extra) {
                const int gap_limit=hetero_grid ? table[*k].at("period_ms").get<int>() : midpoint_ms;
                require(gap_limit>0 && gap_limit<=195 && table[*k].at("period_ms")==gap_limit &&
                    successor>w.release && successor-w.release<=gap_limit*ms,"invalid recovery midpoint or successor");
            }
            if (w.active && !w.recovery_extra) successor=w.release;
        }
    }
    if (best_effort) for (const auto& lane:per_plane)
        for (std::size_t k=0;k<lane.size();++k) {
            const auto& w=jobs[lane[k]];
            require(!k || (w.optional!=jobs[lane[k-1]].optional && w.release-jobs[lane[k-1]].release==60*ms),
                    "invalid protected overload grid");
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
    if (!trial_id.empty() && !risk && !time_joint)
        require(required/costs.at("16").at("api_us").get<int>()<=6389,"flight count budget exceeded");
    if (risk) require(budget<=12969670,"gate-risk API budget exceeded");
    typedef fleet24::Time CalendarTime;
    struct DispatchEvent {
        Ns time, lock_ns, search_ns;
        unsigned head, edf, selected, critical, displaced, reason, boundary, offset, count;
    };
    std::vector<DispatchEvent> continuity_events;
    std::vector<std::uint16_t> continuity_tags;
    if (continuity_trial) {
        continuity_events.reserve(table.size());
        continuity_tags.reserve(table.size()*12);
    }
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
    // The latest safe start of each suffix protects all pending 120 ms
    // reservations, even if the next protected input has not arrived yet.
    std::vector<CalendarTime> protected_start(best_effort ? jobs.size()+1 : 0,
                                              std::numeric_limits<CalendarTime>::max());
    if (best_effort) for (std::size_t i=jobs.size();i-->0;) {
        const auto reserved=slot(i,jobs[i].active ? jobs[i].service : 0);
        protected_start[i]=reserved.service ?
            std::min(reserved.due-1,protected_start[i+1])-reserved.service : protected_start[i+1];
    }
    Ns protected_api=required;
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<Work*> ready(names.size());
    Ns spent=0;
    Ns live_api=required;
    const Ns edited_api_cap=continuity.value("edited_api_cap_us",budget);
    std::size_t completed=0;
    std::size_t cursor=0;
    CalendarTime busy_until=0;
    Ns actual_busy_until=0, last_service_start=0;
    int busy_service_us=0;
    int running_release_ms=0;
    std::uint64_t calendar_revision=0;
    std::vector<std::uint64_t> matched_versions(names.size());
    std::array<admission_next2::State,admission_next2::lanes> next2_states{};
    std::uint64_t next2_revision=0;
    Ns next2_busy_start=0;
    bool next2_planning=false;
    struct Next2Event {
        Ns at, available, cpu, lock_ns;
        unsigned tag, kind, version, count;
        std::uint64_t revision;
        admission_next2::Verdict result;
        unsigned edf=0, primary_donor=0;
        Ns committed=0;
    };
    std::vector<Next2Event> next2_events;
    if (next2_trial) next2_events.reserve(table.size()/5);
    const auto window_snapshot=[&](Ns at, const Work& target, unsigned donor) {
        using namespace admission_next2;
        Snapshot s;
        s.now=at;
        s.available=next2_busy_start ? std::max(at+next2_profile.infer/2,next2_busy_start+next2_profile.step) : at;
        s.finish=origin+route_finish;
        s.horizon=at+212*admission_next2::ms;
        if (donor) {
            const auto& w=jobs[donor-1];
            const auto tail=w.second_base ? w.second_base : w.next_base;
            if (tail) s.horizon=std::max(s.horizon,jobs[tail-1].release+55*admission_next2::ms);
        }
        s.state=next2_states;
        s.jobs.reserve(200);
        const auto begin=std::lower_bound(jobs.begin(),jobs.end(),at-55*admission_next2::ms,
                                         [](const Work& w,Ns t){return w.release<t;});
        for (auto i=begin;i!=jobs.end() && i->release<s.horizon;++i) {
            const auto& w=*i;
            if (w.retired || w.dispatched || (!w.frequency_enabled && &w!=&target)) continue;
            if (s.jobs.size()==max_jobs) {s.truncated=true; break;}
            const bool visible=ready[w.owner]==&w;
            const auto original_next=w.lane_index+1<per_plane[w.owner].size() ?
                jobs[per_plane[w.owner][w.lane_index+1]].release : w.release+55*admission_next2::ms;
            const auto due=std::min(original_next,visible ? w.cutoff : w.release+36*admission_next2::ms);
            s.jobs.push_back({unsigned(w.tag),unsigned(w.owner),w.release,visible ? w.ready : 0,
                              due,!w.frequency_extra,visible,w.next_base,w.second_base});
        }
        return s;
    };
    std::vector<Ns> waiting_for_recovery(names.size());
    bool aborted=false;
    struct TransferState {Sample state{}; Ns visible=0, started=0;};
    std::vector<TransferState> recent_state(limit_planning ? names.size() : 0);
    hetero::PlanningStarts planner(12,24,2);
    std::unique_ptr<hetero::DeviceWindows> device_windows;
    const auto release_millis=[&](const Work& w) {return int(relative(w.release)/ms);};
    if (window_guard) {
        const int short_cap=continuity.value("service_45_us",30000);
        const int long_cap=continuity.value("service_100_us",67000);
        require(short_cap>0 && short_cap<=45000 && long_cap>0 && long_cap<=100000,"invalid window service caps");
        device_windows.reset(new hetero::DeviceWindows(int((horizon+ms-1)/ms),short_cap,long_cap));
        for (const auto& w:jobs) if (w.active) device_windows->apply({release_millis(w),w.service});
    }
    struct Transfer {
        unsigned receiver;
        Ns freeze;
        std::vector<unsigned> members;
        std::vector<TransferState> states;
        int model=0;
        int donor_model=0;
        bool require_donor=false;
        bool decided=false;
        std::vector<int> upgrades;
    };
    std::vector<Transfer> transfers;
    std::vector<std::vector<unsigned>> lite_peers;
    std::vector<std::uint8_t> lite_installed(names.size(),0);
    std::vector<std::vector<std::pair<unsigned,unsigned>>> transfer_events(jobs.size());
    std::vector<std::uint8_t> editable_at_release(jobs.size(),0);
    // Different aircraft read different entries after leaving the calendar
    // lock. Give each entry its own byte so an adjacent edit cannot race it.
    std::vector<std::uint8_t> transferred(jobs.size(),0);
    if (reassign) {
        require(recovery_enabled && !recovery_exchange,"reassignment uses the original device order");
        for (const auto& option:continuity.at("reassign")) {
            const unsigned r=option.at("receiver");
            auto choices=option.at("donors").get<std::vector<unsigned>>();
            const int picked=option.value("model",0);
            require(r<jobs.size() && choices.size()<=4 &&
                    (base19 ? (jobs[r].active || jobs[r].recovery_extra) :
                     picked ? time_joint && picked>0 && picked<static_cast<int>(allowed.size()) && allowed[picked] &&
                        (jobs[r].active || jobs[r].recovery_extra) :
                        !jobs[r].active && jobs[r].recovery_extra && !choices.empty()),"invalid receiver midpoint");
            const auto group=unsigned(transfers.size());
            Transfer t{r,jobs[r].release-12*ms,{r},{}};
            t.model=picked;
            t.donor_model=option.value("donor_model",0);
            t.require_donor=option.value("require_donor",false);
            if (base19) {
                t.upgrades=option.value("upgrade_models",std::vector<int>{});
                require(t.upgrades.size()<=2 && !picked && !t.donor_model && !t.require_donor,
                        "invalid base19 action menu");
                for (const auto m:t.upgrades)
                    require(m>=1 && m<static_cast<int>(allowed.size()) && allowed[m] && m!=19,
                            "invalid upgrade model");
            }
            require(!t.donor_model || (seven_models && t.require_donor && jobs[r].active &&
                    t.donor_model>0 && t.donor_model<static_cast<int>(allowed.size()) &&
                    allowed[t.donor_model]),"invalid donor replacement model");
            for (auto d:choices) {
                require(d<jobs.size() && jobs[d].active &&
                        (jobs[d].recovery_extra || t.donor_model || (base19 && jobs[d].model!=19)) &&
                        jobs[d].owner!=jobs[r].owner && (base19 || picked || jobs[d].model==jobs[r].model) &&
                        std::abs(jobs[d].release-jobs[r].release)<=36*ms,"invalid donor midpoint");
                t.members.push_back(d);
                t.freeze=std::min(t.freeze,jobs[d].release-12*ms);
            }
            t.states.resize(t.members.size());
            if (hetero_grid) for (auto index:t.members) editable_at_release[index]=1;
            for (unsigned m=0;m<(limit_planning ? 1 : t.members.size());++m)
                transfer_events[t.members[m]].push_back({group,m});
            transfers.push_back(std::move(t));
        }
        for (auto& events:transfer_events) {
            std::sort(events.begin(),events.end(),[&](auto a,auto b){
                return transfers[a.first].freeze<transfers[b.first].freeze;
            });
        }
    }
    struct LiteState {f::Vec3 position{}, velocity{}; Ns stamp=0,visible=0; std::uint64_t version=0; bool matches=false;};
    struct Estimate {double m=0, e=0, slope=0, lead=0; bool valid=false;};
    std::vector<f::Reference> lite_gates;
    if (lite) {
        require(transfers.size()<=2*names.size(),"risk-lite permits two midpoints per aircraft");
        for (unsigned i=0;i<names.size();++i)
            lite_gates.push_back(guides[i].evaluate(continuity.at("gate3_time_s").at(i).get<double>()));
        lite_peers.resize(transfers.size());
        for (unsigned i=0;i<transfers.size();++i) {
            const auto& t=transfers[i];
            const auto& w=jobs[t.receiver];
            require(w.recovery_extra && !w.active && w.model==19 && t.members.size()==1 && t.upgrades.empty(),
                    "risk-lite needs an unopened model-19 midpoint");
            for (unsigned j=0;j<transfers.size();++j)
                if (jobs[transfers[j].receiver].owner!=w.owner &&
                    std::abs(transfers[j].freeze-t.freeze)<=20*ms) lite_peers[i].push_back(j);
        }
    }
    const double lite_half=continuity.value("half_width_m",.4);
    const auto lite_state=[&](const TransferState& s,unsigned owner) -> LiteState {
        return {s.state.position,s.state.velocity,clock.earliest(s.state.stamp),s.visible,s.state.id,
                s.state.adopted && s.state.id==matched_versions[owner]};
    };
    const auto lite_estimate=[&](const LiteState& s,const Work& w,Ns at) -> Estimate {
        if (!s.visible || s.visible>at || s.stamp>at || at-s.stamp>freshness || s.velocity[0]<=.5) return {};
        const auto& gate=lite_gates[w.owner];
        const double yaw=std::atan2(gate.velocity[1],gate.velocity[0]);
        const double nx=std::cos(yaw), ny=std::sin(yaw);
        const double vn=nx*s.velocity[0]+ny*s.velocity[1];
        if (vn<=1.) return {};
        const auto progress=std::max(0.,(s.position[0]-start_x[w.owner])/forward[w.owner]);
        const auto ref=guides[w.owner].evaluate(progress);
        const double tau=(nx*(gate.position[0]-s.position[0])+ny*(gate.position[1]-s.position[1]))/vn;
        const double e=nx*(s.position[1]-ref.position[1]);
        const double slope=nx*(s.velocity[1]-ref.velocity[1]*s.velocity[0]/forward[w.owner]);
        const double h=std::max(0.,std::min(.25,tau));
        const double lead=tau-double(w.release+55*ms-s.stamp)/1e9;
        return {lite_half-std::max(std::abs(e),std::abs(e+h*slope)),e,slope,lead,true};
    };
    const auto lite_eligible=[](Estimate z) {return z.valid && z.lead>=.10 && z.lead<=.65 && z.e*z.slope>0.;};
    const auto resolve_transfer=[&](Transfer& t,Ns locked_at,std::unique_lock<std::mutex>* planner_lock=nullptr) {
        t.decided=true;
        const auto started=now();
        const bool force=test_action=="transfer";
        auto& target=jobs[t.receiver];
        auto journal=Json::array();
        int chosen=-1;
        unsigned total_checked=0;
        Ns unlocked_time=0;
        Ns relock_wait=0;
        const double half_width=continuity.value("half_width_m",.4);
        const double noise=continuity.value("noise_m",.015), floor=continuity.value("floor_m",.18);
        const auto& gate_times=continuity.at("gate3_time_s");
        const auto infer=[&](unsigned m) -> Estimate {
            const auto& s=t.states[m];
            const auto& w=jobs[t.members[m]];
            if (!s.visible || s.visible>started || s.state.id!=matched_versions[w.owner] ||
                clock.latest(s.state.stamp)>s.visible || started-clock.earliest(s.state.stamp)>freshness ||
                !s.state.adopted || s.state.velocity[0]<=.5) return {};
            if (lite) return lite_estimate(lite_state(s,w.owner),w,started);
            const double progress=std::max(0.,(s.state.position[0]-start_x[w.owner])/forward[w.owner]);
            const auto& guide=guides[w.owner];
            const auto at=guide.evaluate(progress);
            const auto gate=guide.evaluate(gate_times.at(w.owner).get<double>());
            const double remaining=(gate.position[0]-s.state.position[0])/s.state.velocity[0];
            const double lead=remaining-double(w.release+55*ms-clock.earliest(s.state.stamp))/1e9;
            const double h=std::max(0.,std::min(remaining,
                double(w.successor+55*ms-clock.earliest(s.state.stamp))/1e9));
            const double e=s.state.position[1]-at.position[1];
            const double slope=s.state.velocity[1]-at.velocity[1]*s.state.velocity[0]/forward[w.owner];
            return {half_width-std::abs(e+h*slope),e,slope,lead,true};
        };
        const auto note=[&](unsigned m,Estimate z) {
            const auto& s=t.states[m];
            return Json{{"tag",jobs[t.members[m]].tag},{"valid",z.valid},{"version",s.state.id},
                {"observation_start_ns",s.started ? relative(s.started):0},
                {"visible_ns",s.visible ? relative(s.visible):0},
                {"stamp_earliest_ns",s.visible ? relative(clock.earliest(s.state.stamp)):0},
                {"stamp_latest_ns",s.visible ? relative(clock.latest(s.state.stamp)):0},
                {"adopted_earliest_ns",s.visible ? relative(clock.earliest(s.state.adopted)):0},
                {"position",s.state.position},{"velocity",s.state.velocity},{"margin_m",z.m},
                {"error_m",z.e},{"error_rate_mps",z.slope},{"lead_s",z.lead}};
        };
        const auto rz=infer(0);
        const auto was_enabled=target.active;
        const auto old_model=target.model;
        const bool risky=lite_eligible(rz);
        const bool model_useful=risky && rz.m<half_width-.03 &&
            (!seven_models || (std::abs(rz.e)>=.08 && std::abs(rz.slope)>=.08));
        bool needed_donor=false;
        bool shadowed=false;
        const auto attempt=[&](unsigned m,int model,bool edit_model) {
            const bool direct=m==0;
            const auto d=t.members[m];
            auto& donor=jobs[d];
            const auto dz=infer(m);
            auto log=note(m,dz);
            log["candidate_model"]=model;
            log["direct"]=direct;
            const auto time=now();
            const auto from=cursor;
            const auto last=std::max(d,t.receiver);
            const auto deadline=std::min(donor.release,target.release);
            const int donor_model=!direct && base19 && donor.model!=19 &&
                (!hetero_grid || donor.recovery_extra) ? 19 : t.donor_model;
            const bool keep_donor=!direct && donor_model;
            const int candidate_cost=costs.at(std::to_string(model)).at("api_us");
            const int candidate_service=costs.at(std::to_string(model)).at("service_us").get<int>()+80;
            const int donor_new_cost=keep_donor ? costs.at(std::to_string(donor_model)).at("api_us").get<int>() : 0;
            const int donor_new_service=keep_donor ?
                costs.at(std::to_string(donor_model)).at("service_us").get<int>()+80 : 0;
            const auto can_commit=[&](Ns at){
                return !aborted && at+ms<deadline && at<started+ms &&
                    target.active==was_enabled && (direct || donor.active) && !transferred[d] && !transferred[t.receiver] &&
                    !target.dispatched && !donor.dispatched && !target.retired && !donor.retired &&
                    !waiting_for_recovery[donor.owner] && !waiting_for_recovery[target.owner] &&
                    t.states[0].state.id==matched_versions[target.owner] &&
                    t.states[m].state.id==matched_versions[donor.owner] &&
                    at-clock.earliest(t.states[0].state.stamp)<=freshness &&
                    at-clock.earliest(t.states[m].state.stamp)<=freshness;
            };
            const char* reason="no_matching_state";
            if (rz.valid && dz.valid) {
                const auto old=clock.earliest(t.states[m].state.adopted);
                const auto prior=clock.earliest(t.states[0].state.adopted);
                const Ns hold=old+250*ms-donor.successor-55*ms;
                log["hold_margin_us"]=hold/1000;
                reason="state_does_not_favor_exchange";
                const bool qualifies=base19 ?
                    (model==old_model ? (!was_enabled && risky) : model_useful) &&
                    (direct || (dz.m>=floor && rz.m<dz.m-noise && dz.e*dz.slope<=0. &&
                                (keep_donor || donor.recovery_extra))) :
                    (t.model ? model_useful && (direct ||
                        (dz.m>=floor && rz.m<dz.m-noise && dz.e*dz.slope<=0.)) :
                        rz.lead>0. && dz.m>=floor && rz.m<dz.m-noise && rz.e*rz.slope>0. && dz.e*dz.slope<=0.);
                if (force || qualifies) {
                    reason="hold_or_release_guard";
                    if ((direct || (keep_donor ? donor.release+55*ms<old+250*ms : hold>0)) &&
                        target.release+55*ms<prior+250*ms &&
                        from<=std::min(d,t.receiver) && last-from<256 && can_commit(time)) {
                        const auto begin=std::max(busy_until,relative(time+(planner_lock ? ms : 0))/1000);
                        const auto service=time_joint ? target.service : std::max(target.service,busy_service_us);
                        const Ns delta=candidate_cost-(was_enabled ? target.cost : 0)-(direct ? 0 : donor.cost)+
                                       (keep_donor ? donor_new_cost : 0);
                        const auto booked=[&](std::size_t i){
                            const auto& w=jobs[i];
                            if ((!direct && !keep_donor && i==d) ||
                                (i!=t.receiver && (!w.active || w.retired || w.dispatched)))
                                return slot(i,0);
                            const int cost=edit_model && i==t.receiver ? candidate_service :
                                           keep_donor && i==d ? donor_new_service :
                                           time_joint ? w.service : std::max(w.service,service);
                            auto q=slot(i,cost);
                            if (ready[w.owner]==&w) {
                                q.ready=std::max(q.ready,relative(w.ready)/1000);
                                q.due=std::min(q.due,relative(w.cutoff)/1000-6000);
                            }
                            return q;
                        };
                        std::vector<CalendarTime> local_changes;
                        auto& changes=planner_lock ? local_changes : rebuild;
                        fleet24::Check result{};
                        bool revision_ok=true;
                        if (planner_lock) {
                            const auto limit=std::min(jobs.size(),from+256-total_checked);
                            std::vector<fleet24::Slot> copy;
                            std::vector<CalendarTime> prefix;
                            copy.reserve(limit-from); prefix.reserve(limit-from);
                            for (auto i=from;i<limit;++i) {
                                copy.push_back(booked(i));
                                prefix.push_back(ends[i]);
                            }
                            const auto revision=calendar_revision;
                            const auto unlocked=now();
                            planner_lock->unlock();
                            result=fleet24::check(prefix,0,last-from,begin,[&](std::size_t i){return copy[i];},changes);
                            const auto before_lock=now();
                            planner_lock->lock();
                            const auto relocked=now();
                            unlocked_time+=relocked-unlocked;
                            relock_wait+=relocked-before_lock;
                            result.end+=from;
                            if (last>=limit || (result.end==limit && limit<jobs.size() &&
                                    (!result.fits || result.finish>prefix.back()))) result.fits=false;
                            revision_ok=revision==calendar_revision && cursor==from && busy_until<=begin &&
                                changes.size()<=copy.size();
                            if (revision_ok && result.fits) {
                                for (auto i=from;i<result.end;++i) {
                                    const auto a=copy[i-from], b=booked(i);
                                    if (a.ready!=b.ready || a.due!=b.due || a.service!=b.service) {
                                        revision_ok=false;
                                        break;
                                    }
                                }
                            }
                        } else {
                            result=fleet24::check(ends,from,last,begin,[&](std::size_t i){
                                if (i-from>=256 || (time_joint && total_checked+i-from>=256))
                                    return fleet24::Slot{0,0,1};
                                return booked(i);
                            },changes);
                        }
                        const hetero::Charge add{release_millis(target),
                            (edit_model ? candidate_service : target.service)-(was_enabled ? target.service : 0)};
                        const hetero::Charge remove{release_millis(donor),direct ? 0 : donor_new_service-donor.service};
                        bool within_window=true;
                        if (device_windows && result.fits && revision_ok) {
                            std::vector<hetero::Charge> carry;
                            const auto time_us=relative(now())/1000;
                            if (busy_until>time_us) carry.push_back({running_release_ms,busy_until-time_us});
                            for (const auto* pending:ready) if(pending && !pending->dispatched)
                                carry.push_back({release_millis(*pending),pending->service});
                            within_window=device_windows->allows(add,remove,int(time_us/1000),carry);
                        }
                        log["checked"]=changes.size();
                        log["range_first_tag"]=from+1;
                        log["range_end_tag"]=result.end;
                        log["begin_us"]=begin;
                        log["service_us"]=service;
                        log["delta_api_us"]=delta;
                        log["first_failed_tag"]=result.fits ? 0 : result.end+1;
                        log["end_us"]=result.finish;
                        total_checked+=unsigned(changes.size());
                        reason=result.fits ? "commit_expired" : "calendar_rejected";
                        const bool afford=time_joint ? live_api+delta<=edited_api_cap && required+delta<=edited_api_cap :
                                                      required+delta<=budget;
                        if (result.fits && !afford) reason="api_budget";
                        if (!within_window) reason="rolling_service";
                        if (!revision_ok) reason="stale_snapshot";
                        if (direct && (!result.fits || !afford || !within_window)) needed_donor=true;
                        if (result.fits && revision_ok && can_commit(now()) && afford && within_window && transfer_shadow) {
                            log["reason"]="shadow_feasible";
                            journal.push_back(std::move(log));
                            shadowed=true;
                            return;
                        }
                        if (result.fits && revision_ok && can_commit(now()) && afford && within_window) {
                            const auto committed=relative(now());
                            std::copy(changes.begin(),changes.end(),ends.begin()+from);
                            ++calendar_revision;
                            if (device_windows) {device_windows->apply(add); device_windows->apply(remove);}
                            required+=delta; live_api+=delta;
                            if (!direct && !keep_donor) donor.active=false;
                            target.active=true;
                            transferred[d]=transferred[t.receiver]=true;
                            if (keep_donor) {
                                donor.log["time_joint_model"]={{"before",donor.model},{"after",donor_model},
                                    {"was_enabled",true},{"delta_us",donor_new_cost-donor.cost},
                                    {"direct",true},{"pair_target",target.tag},{"committed_ns",committed}};
                                donor.log["model"]=donor_model;
                                donor.model=donor_model; donor.cost=donor_new_cost; donor.service=donor_new_service;
                            } else if (!direct) {
                                waiting_for_recovery[donor.owner]=donor.successor;
                                donor.log["transfer_to"]=target.tag;
                                donor.log["transfer_held_early_ns"]=relative(old);
                                donor.log["transfer_successor_ms"]=relative(donor.successor)/ms;
                                target.log["transfer_from"]=donor.tag;
                            }
                            if (edit_model) {
                                target.model=model; target.cost=candidate_cost; target.service=candidate_service;
                                target.log["model"]=model;
                                target.log["time_joint_model"]={{"before",old_model},{"after",model},
                                    {"was_enabled",was_enabled},{"delta_us",delta},{"direct",direct || keep_donor},
                                    {"pair_donor",keep_donor ? donor.tag : 0},
                                    {"committed_ns",committed}};
                            }
                            reason="installed";
                            chosen=int(d);
                        }
                    }
                }
            }
            log["reason"]=reason;
            journal.push_back(std::move(log));
        };
        if (base19) {
            std::vector<int> models;
            const bool combined_first=!was_enabled && model_useful && rz.m<.30;
            if (!was_enabled && !combined_first) models.push_back(old_model);
            for (auto m:t.upgrades) if (m!=old_model) models.push_back(m);
            if (combined_first) models.push_back(old_model);
            if (models.empty()) journal.push_back({{"reason","no_supported_action"}});
            for (const auto m:models) {
                if (chosen>=0 || shadowed || now()>=started+ms || total_checked>=256) break;
                attempt(0,m,true);
            }
            // Direct changes use the available budget first. Only examine a
            // donor after a qualified direct candidate needs time or budget.
            if (chosen<0 && !shadowed && needed_donor && !models.empty()) {
                auto ordered=t.members;
                std::stable_sort(ordered.begin()+1,ordered.end(),[&](unsigned a,unsigned b){
                    return (jobs[a].model!=19)>(jobs[b].model!=19);
                });
                for (auto d=ordered.begin()+1;d!=ordered.end();++d) {
                    if (chosen>=0 || shadowed || now()>=started+ms || total_checked>=256) break;
                    const auto member=std::find(t.members.begin()+1,t.members.end(),*d)-t.members.begin();
                    attempt(unsigned(member),models.front(),true);
                }
            }
        } else {
            for (unsigned m=t.model && !t.require_donor ? 0 : 1;m<t.members.size();++m) {
                attempt(m,t.model ? t.model : old_model,t.model!=0);
                if (chosen>=0 || now()>=started+ms) break;
            }
        }
        target.log["admission_transfer"]={{"receiver",note(0,rz)},{"donors",std::move(journal)},
            {"fixture",force},{"freeze_ns",relative(t.freeze)},{"lock_acquired_ns",relative(started)},
            {"lock_wait_us",(started-locked_at+relock_wait)/1000},{"lock_us",0},
            {"snapshot_outside_us",(unlocked_time-relock_wait)/1000},
            {"total_us",(now()-t.freeze)/1000},{"clock_width_ns",clock.high-clock.low},
            {"checked",total_checked},{"owners",t.members.size()},{"installed",chosen>=0}};
        const auto lock_us=(now()-started-unlocked_time)/1000;
        target.log["admission_transfer"]["lock_us"]=lock_us;
        return lock_us;
    };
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
    struct RiskOption {
        unsigned first, mid, second;
        int gate;
        gate_risk::Frame frame;
        std::string key;
        Sample sample{};
        Ns visible=0;
        std::vector<unsigned> timing_slots;
        unsigned selected=0;
        int nominal_ms=0, gate_ms=0;
        bool block=false;
        bool other_on=false;
    };
    struct RiskBatch {
        Ns freeze=0;
        bool decided=false;
        std::vector<unsigned> indices;
    };
    std::vector<RiskOption> risk_options;
    std::vector<RiskBatch> risk_batches;
    std::vector<unsigned> risk_membership;
    std::map<unsigned,unsigned> block_batches;
    std::vector<double> current_risk(names.size(),1e6);
    std::vector<Ns> current_risk_until(names.size(),0);
    const auto risk_enabled=risk_spec.value("enable",false);
    const auto risk_order=risk_spec.value("dispatch",false);
    const auto risk_method=risk_spec.value("method",std::string("current"));
    const auto risk_pad=risk_spec.value("pad_m",0.);
    const auto risk_threshold=risk_spec.value("threshold_m",-1.);
    const auto risk_effects=risk_spec.value("effects",Json::object());
    const auto risk_coeff=risk_spec.value("coefficients",Json::object());
    const auto triple=[](const Json& value) {
        return std::array<double,3>{{value.at(0),value.at(1),value.at(2)}};
    };
    if (risk) for (unsigned i=0;i<table.size();++i) {
        const auto& row=table[i];
        if (!row.count("risk_window")) continue;
        const auto& opt=row.at("risk_window");
        const unsigned mid=opt.at("mid"), second=opt.at("second");
        const auto positions=opt.value("timing_slots",std::vector<unsigned>{});
        const bool timing=!positions.empty();
        const bool block=opt.value("block",false);
        const int gate=opt.at("gate");
        auto& w=jobs[i];
        require(risk_enabled && i<mid && mid<second && second<jobs.size() &&
                (block || timing || jobs[mid].optional) && !w.optional && (block || !jobs[second].optional) &&
                w.model==16 && (timing || jobs[mid].model==16) && jobs[second].model==16 &&
                w.owner==jobs[mid].owner && w.owner==jobs[second].owner &&
                (timing || jobs[mid].release==w.release+90*ms) &&
                jobs[second].release==w.release+(block?270:180)*ms &&
                gate>=1 && gate<=3,"invalid gate risk edit");
        gate_risk::Frame frame{triple(opt.at("center")),opt.at("nx"),opt.at("ny"),opt.at("half_width"),
                               opt.at("half_height"),opt.at("body")};
        w.risk_index=int(risk_options.size());
        risk_options.push_back({i,mid,second,gate,frame,opt.at("key").get<std::string>(),{},0,{},0,0,0,
                                block,opt.value("other_on",false)});
        if (block) {
            require(gate==3 && !timing && jobs[second].model==16 &&
                    jobs[mid].active==jobs[second].active && w.release+360*ms<horizon+origin,
                    "invalid two-update block");
            const auto& lane=per_plane[w.owner];
            for (int offset:{180,360}) {
                require(std::any_of(lane.begin(),lane.end(),[&](unsigned k){
                    return jobs[k].release==w.release+offset*ms && jobs[k].active && !jobs[k].optional;
                }),"block must retain both mandatory neighbors");
            }
            const unsigned group=opt.at("block_group");
            const auto entry=block_batches.emplace(group,risk_batches.size());
            if (entry.second) risk_batches.push_back({w.release-55*ms,false,{}});
            const unsigned b=entry.first->second;
            require(w.release-55*ms-risk_batches[b].freeze<=24*ms && risk_batches[b].indices.size()<8,
                    "invalid block matching group");
            risk_membership.push_back(b);
            risk_batches[b].indices.push_back(w.risk_index);
            continue;
        }
        if (timing) {
            auto& option=risk_options.back();
            option.timing_slots=positions;
            option.nominal_ms=opt.at("nominal_ms");
            option.gate_ms=opt.at("nominal_gate_ms");
            unsigned active=0;
            require(positions.size()<=3 && std::is_sorted(positions.begin(),positions.end()),
                    "invalid timing positions");
            for (const auto k:positions) {
                require(i<k && k<second && jobs[k].owner==w.owner &&
                        jobs[k].release>=w.release+60*ms && jobs[k].release<=jobs[second].release-60*ms,
                        "timing slot violates neighboring mandatory updates");
                if (jobs[k].active) { option.selected=k; ++active; }
                else require(jobs[k].model==16,"timing alternative must use model 16");
            }
            require(active==1 && option.selected==mid,"expected one committed timing slot");
        }
        if (risk_batches.empty() ||
            w.release-55*ms-risk_batches.back().freeze>=(timing?1:24*ms))
            risk_batches.push_back({w.release-55*ms,false,{}});
        risk_membership.push_back(risk_batches.size()-1);
        risk_batches.back().indices.push_back(w.risk_index);
    }
    const auto resolve_risk=[&](RiskBatch& batch) {
        batch.decided=true;
        const auto started=now();
        struct Candidate {unsigned index; gate_risk::Forecast estimate;};
        std::vector<Candidate> targets;
        for (const auto i:batch.indices) {
            auto& r=risk_options[i];
            auto& first=jobs[r.first];
            auto& audit=first.log["risk_decision"];
            audit["decision_ns"]=relative(started);
            audit["freeze_ns"]=relative(batch.freeze);
            audit["status"]="missing_or_stale";
            if (r.block) audit["block"]=true;
            const auto& s=r.sample;
            const auto valid=[&] {
                return !aborted && r.visible && r.visible<=batch.freeze &&
                    clock.latest(s.stamp)<=batch.freeze && started-clock.earliest(s.stamp)<=freshness &&
                    s.id==matched_versions[first.owner] && first.release+55*ms<=clock.earliest(s.adopted)+250*ms;
            };
            if (!valid()) continue;
            const auto t=(s.position[0]-start_x[first.owner])/forward[first.owner];
            const auto ref=guides[first.owner].evaluate(t);
            const std::array<double,3> direct{{1.,0.,0.}};
            const std::array<double,3> coast{{1.,1.,0.}};
            auto cy=risk_method=="coast" ? coast : direct;
            auto cz=cy;
            auto z=gate_risk::predict(r.frame,s.position,s.velocity,ref.position,ref.velocity,forward[first.owner],cy,cz,risk_pad);
            if (risk_method=="fit" && z.tau>0. && z.tau<=1.8) {
                const auto& coeff=risk_coeff.at(z.tau<=.36 ? "0" : z.tau<=.72 ? "1" : "2");
                cy=triple(coeff.at("y")); cz=triple(coeff.at("z"));
                z=gate_risk::predict(r.frame,s.position,s.velocity,ref.position,ref.velocity,forward[first.owner],cy,cz,risk_pad);
            }
            const double lead=z.tau-double(started-clock.earliest(s.stamp))/1e9;
            audit=Json{{"decision_ns",relative(started)},{"freeze_ns",relative(batch.freeze)},
                {"state_tag",s.id},{"sample_ns",relative(clock.earliest(s.stamp))},
                {"sample_latest_ns",relative(clock.latest(s.stamp))},{"visible_ns",relative(r.visible)},
                {"adopted_ns",relative(clock.earliest(s.adopted))},{"position",s.position},{"velocity",s.velocity},
                {"quaternion",s.quaternion},{"gate",r.gate},{"tau_s",z.tau},{"lead_s",lead},
                {"y_m",z.y},{"z_m",z.z},{"ey_m",z.ey},{"vy_mps",z.vy},{"margin_m",z.margin},
                {"threshold_m",risk_threshold},{"cost_before_us",required},{"mid_tag",jobs[r.mid].tag},
                {"second_tag",jobs[r.second].tag}};
            if (r.block) {
                audit["block"]=true;
                audit["block_active"]=jobs[r.mid].active;
                audit["other_on"]=r.other_on;
                audit["effect_key"]=r.key;
                audit["status"]="block_observed";
                targets.push_back({i,z});
                continue;
            }
            if (!r.timing_slots.empty()) {
                const auto progress=(s.position[0]-start_x[first.owner])/forward[first.owner];
                const double sample_ms=double(relative(clock.earliest(s.stamp)))/ms;
                const double progress_error=sample_ms-1000.*progress;
                const double normal_error=sample_ms+1000.*z.tau-r.gate_ms;
                const auto timing_mode=risk_spec.value("timing_mode",std::string("observe"));
                const double error=risk_spec.value("error_method",std::string("progress"))=="normal"
                    ? normal_error : progress_error;
                audit["timing"]={{"nominal_ms",r.nominal_ms},{"original_tag",jobs[r.selected].tag},
                    {"progress_error_ms",progress_error},{"normal_error_ms",normal_error},{"error_ms",error}};
                audit["status"]="timing_observed";
                if (timing_mode=="observe") continue;
                audit["status"]="timing_no_supported_action";
                const auto effects=risk_effects.value(r.key,Json::array());
                if (effects.empty()) continue;
                audit["status"]="timing_candidate_cap";
                targets.push_back({i,z});
                continue;
            }
            audit["status"]="outside_prediction_range";
            if (z.tau>1.8 || lead<.20) continue;
            current_risk[first.owner]=z.margin;
            current_risk_until[first.owner]=started+Ns(lead*1e9);
            audit["status"]="above_risk_threshold";
            if (z.margin>risk_threshold) continue;
            audit["status"]="candidate_cap";
            targets.push_back({i,z});
        }
        if (risk_options[batch.indices.front()].block) {
            const auto mode=risk_spec.value("block_mode",std::string("observe"));
            auto& journal=jobs[risk_options[batch.indices.front()].first].log;
            const double noise=risk_spec.value("block_h_cm",1.);
            const double floor=risk_spec.value("block_floor_cm",0.);
            struct Move {unsigned donor,receiver; double score,low,high,donor_margin,receiver_margin;};
            std::vector<Move> moves;
            auto attempts=Json::array();
            const unsigned none=risk_options.size();
            const auto effect=[&](const Candidate& candidate, double& lo,double& hi,double& margin) {
                const auto& r=risk_options[candidate.index];
                const auto& z=candidate.estimate;
                if (z.tau<=.12 || z.tau>1.6) return false;
                const char* trend=std::abs(z.vy)<.025 ? "steady" : z.ey*z.vy>0 ? "outward" : "return";
                const auto parent=r.key+(r.other_on?"/1":"/0");
                const auto key=parent+"/"+trend;
                const auto& e=risk_effects.count(key) ? risk_effects.at(key) : risk_effects.value(parent,Json::object());
                if (e.empty()) return false;
                const double nominal=e.at("margin_cm");
                margin=nominal-100.*std::abs(z.ey)-e.value("motion_weight",0.)*100.*std::max(0.,z.ey*z.vy>0. ? std::abs(z.vy)*z.tau : 0.);
                lo=e.at("low_cm"); hi=e.at("high_cm");
                if (jobs[r.mid].active) margin+=e.value("gain_cm",0.);
                return true;
            };
            unsigned compared=0;
            for (const auto& a:targets) {
                auto& d=risk_options[a.index];
                if (!jobs[d.mid].active || mode=="observe") continue;
                if (mode=="save") {
                    double dl=0.,dh=0.,dm=0.;
                    if (effect(a,dl,dh,dm) && dh<=noise && dm-std::max(0.,dh)>=floor)
                        moves.push_back({a.index,none,noise-dh,0.,dh,dm,0.});
                    continue;
                }
                for (const auto& b:targets) {
                    auto& r=risk_options[b.index];
                    if (jobs[r.mid].active || jobs[d.first].owner==jobs[r.first].owner || compared==4) continue;
                    ++compared;
                    double dl=0.,dh=0.,dm=0.,rl=0.,rh=0.,rm=0.;
                    bool available=effect(a,dl,dh,dm) && effect(b,rl,rh,rm);
                    const double gain=std::min(dm-std::max(0.,dh),rm+std::max(0.,rl))-std::min(dm,rm);
                    attempts.push_back({{"donor",jobs[d.first].tag},{"receiver",jobs[r.first].tag},
                        {"supported",available},{"score_cm",gain},{"donor_margin_cm",dm},{"receiver_margin_cm",rm},
                        {"receiver_gain_cm",rl},{"donor_loss_cm",dh}});
                    if (mode=="force" || (available && rl>0. && gain>noise &&
                        dm-std::max(0.,dh)>=floor && rm+rl>=floor))
                        moves.push_back({a.index,b.index,mode=="force"?1.:gain,rl,dh,dm,rm});
                }
            }
            std::sort(moves.begin(),moves.end(),[](const Move& a,const Move& b){return a.score>b.score;});
            for (const auto& move:moves) {
                auto& d=risk_options[move.donor];
                auto* r=move.receiver==none ? nullptr : &risk_options[move.receiver];
                const auto& donor=jobs[d.first];
                const std::vector<unsigned> off{d.mid,d.second};
                const auto on=r ? std::vector<unsigned>{r->mid,r->second} : std::vector<unsigned>{};
                const auto has=[](const std::vector<unsigned>& v,std::size_t k){
                    return std::find(v.begin(),v.end(),k)!=v.end();
                };
                const auto last=r ? std::max(d.second,r->second) : d.second;
                const auto min_edit=r ? std::min(d.mid,r->mid) : d.mid;
                const auto alive=[&](const RiskOption& opt,Ns t,bool active) {
                    const auto& first=jobs[opt.first];
                    if (gate_used[first.owner][opt.gate] || t+ms>=first.release ||
                        opt.sample.id!=matched_versions[first.owner] ||
                        t-clock.earliest(opt.sample.stamp)>freshness) return false;
                    for (auto k:{opt.mid,opt.second}) {
                        const auto& w=jobs[k];
                        if (w.active!=active || w.ready || w.dispatched || w.retired) return false;
                    }
                    return true;
                };
                const auto at=now();
                const auto from=cursor;
                const auto begin=std::max(busy_until,relative(at)/1000);
                const auto delta=r ? 0 : -(jobs[d.mid].cost+jobs[d.second].cost);
                const auto still_current=[&](Ns time) {
                    return !aborted && time-started<ms && min_edit>=from && alive(d,time,true)
                        && (!r || alive(*r,time,false)) && required+delta<=budget;
                };
                Json record={{"donor_anchor",donor.tag},{"receiver_anchor",r?jobs[r->first].tag:0},
                    {"off_tags",{d.mid+1,d.second+1}},{"on_tags",Json::array()},
                    {"score_cm",move.score},{"cost_before_us",required},{"delta_us",delta},
                    {"cursor",from+1},{"begin_us",begin},{"last_edit",last+1}};
                for (auto k:on) record["on_tags"].push_back(k+1);
                if (!still_current(at) || last-from>=256) {
                    record["status"]=last>=from+256?"block_scan_limit":"block_stale";
                    attempts.push_back(std::move(record));
                    continue;
                }
                const auto checked=fleet24::check(ends,from,last,begin,[&](std::size_t k) {
                    if (k-from==256) return fleet24::Slot{0,0,1};
                    return slot(k,has(on,k) || (jobs[k].active && !has(off,k) && !jobs[k].dispatched)
                        ? jobs[k].service : 0);
                },rebuild);
                const auto commit=now();
                record["checked"]=rebuild.size();
                record["status"]=!checked.fits ? "block_calendar" : !still_current(commit) ? "block_stale" :
                                 mode=="shadow" ? "block_shadow" : "block_installed";
                if (record["status"]!="block_installed") {
                    attempts.push_back(std::move(record));
                    continue;
                }
                std::copy(rebuild.begin(),rebuild.end(),ends.begin()+from);
                for (auto k:off) {
                    jobs[k].active=false;
                    jobs[k].log["block_removed"]=donor.tag;
                }
                for (auto k:on) {
                    jobs[k].active=true;
                    jobs[k].log["block_application"]=donor.tag;
                }
                required+=delta;
                gate_used[donor.owner][3]=true;
                if (r) gate_used[jobs[r->first].owner][3]=true;
                record["commit_ns"]=relative(commit);
                record["cost_after_us"]=required;
                attempts.push_back(std::move(record));
                break;
            }
            journal["block_attempts"]=std::move(attempts);
            journal["risk_batch_us"]=(now()-started)/1000;
            return;
        }
        std::sort(targets.begin(),targets.end(),[&](const Candidate& a,const Candidate& b){
            const auto& x=jobs[risk_options[a.index].first]; const auto& y=jobs[risk_options[b.index].first];
            return std::tie(a.estimate.margin,x.release,x.owner)<std::tie(b.estimate.margin,y.release,y.owner);
        });
        if (targets.size()>2) targets.resize(2);
        bool installed=false;
        for (const auto& target:targets) {
            auto& r=risk_options[target.index];
            auto& first=jobs[r.first]; auto& mid=jobs[r.mid]; auto& second=jobs[r.second];
            auto& audit=first.log["risk_decision"];
            if (!r.timing_slots.empty()) {
                const auto mode=risk_spec.value("timing_mode",std::string("observe"));
                const double error=audit["timing"]["error_ms"];
                const auto effects=risk_effects.at(r.key);
                const auto old=r.selected;
                const int prior=int(relative(jobs[old].release)/ms)-r.nominal_ms;
                audit["status"]="timing_retain_no_gain";
                double best=0.;
                unsigned replacement=old;
                for (const auto& effect:effects) {
                    if (effect.at("prior_ms").get<int>()!=prior ||
                        error<effect.at("min_error_ms").get<double>() ||
                        error>effect.at("max_error_ms").get<double>()) continue;
                    const auto shift=effect.at("shift_ms").get<int>();
                    const auto gain=effect.at("gain_cm").get<double>();
                    for (const auto k:r.timing_slots)
                        if (int(relative(jobs[k].release)/ms)==r.nominal_ms+shift && k!=old && gain>best) {
                            best=gain;
                            replacement=k;
                        }
                }
                if (replacement==old) continue;
                audit["timing"]["proposed_tag"]=jobs[replacement].tag;
                audit["timing"]["gain_cm"]=best;
                if (mode=="shadow") {audit["status"]="timing_shadow"; continue;}
                const auto from=cursor;
                const auto last=std::max(old,replacement);
                const auto begin=std::max(busy_until,relative(now())/1000);
                const auto alive=[&](Ns t) {
                    return !aborted && r.sample.id==matched_versions[first.owner] &&
                        t-clock.earliest(r.sample.stamp)<=freshness && t+ms<first.release && t-started<ms &&
                        !jobs[old].ready && !jobs[old].dispatched && !jobs[old].retired &&
                        !jobs[replacement].ready && !jobs[replacement].dispatched && !jobs[replacement].retired;
                };
                if (installed || gate_used[first.owner][r.gate]) {audit["status"]="timing_already_edited";continue;}
                if (!alive(now()) || std::min(old,replacement)<from) {audit["status"]="timing_frozen";continue;}
                if (last-from>=128) {audit["status"]="timing_scan_limit";continue;}
                require(jobs[old].active && !jobs[replacement].active &&
                        jobs[old].cost==jobs[replacement].cost && jobs[old].model==jobs[replacement].model,
                        "timing switch must preserve model and reservation");
                const auto checked=fleet24::check(ends,from,last,begin,[&](std::size_t k) {
                    if (k-from==128) return fleet24::Slot{0,0,1};
                    return slot(k,k==replacement || (k!=old && jobs[k].active && !jobs[k].dispatched)
                        ? jobs[k].service : 0);
                },rebuild);
                const auto commit=now();
                audit["local_check"]={{"cursor",from+1},{"last_edit",last+1},{"begin_us",begin},
                    {"checked",rebuild.size()},{"end",checked.end+1},{"fits",checked.fits}};
                if (!checked.fits || !alive(commit)) {
                    audit["status"]=!checked.fits ? (checked.end-from==128 ? "timing_scan_limit" : "timing_calendar") : "timing_frozen";
                    continue;
                }
                std::copy(rebuild.begin(),rebuild.end(),ends.begin()+from);
                jobs[old].active=false;
                jobs[replacement].active=true;
                jobs[replacement].log["timing_application"]=first.tag;
                r.selected=replacement;
                gate_used[first.owner][r.gate]=true;
                installed=true;
                audit["timing"]["selected_tag"]=jobs[replacement].tag;
                audit["commit_ns"]=relative(commit);
                audit["cost_after_us"]=required;
                audit["status"]="timing_installed";
                continue;
            }
            audit["status"]="no_applicable_effect";
            auto candidates=Json::array();
            std::vector<gate_risk::Benefit> moves;
            const auto& z=target.estimate;
            const auto effects=risk_effects.value(r.key,Json::array());
            for (const auto& e:effects) {
                const int action=e.at("action");
                const bool insert=action==1 || action==4 || action==5;
                const int model=action==2 || action==4 ? 3 : action==3 || action==5 ? 7 : 16;
                const auto& cost=costs.at(std::to_string(model));
                const int api=cost.at("api_us");
                const int delta=2*api-first.cost-second.cost+(insert?api:0);
                const double gain=e.at("gain_cm"), tracking=e.at("bend_gain_cm");
                const bool supported=z.tau>=e.at("tau_min").get<double>() && z.tau<=e.at("tau_max").get<double>() &&
                    std::abs(z.ey)<=e.at("max_abs_ey").get<double>() &&
                    std::abs(z.vy)<=e.at("max_abs_vy").get<double>();
                candidates.push_back({{"action",action},{"model",model},{"delta_us",delta},{"gain_cm",gain},
                                      {"bend_gain_cm",tracking},{"supported",supported}});
                if (supported && gain>0. && model<=18 && trial_models[model])
                    moves.push_back({action,gain,tracking,delta,true});
            }
            std::sort(moves.begin(),moves.end(),gate_risk::better);
            audit["alternatives"]=std::move(candidates);
            auto attempts=Json::array();
            for (const auto& m:moves) {
                const auto at=now();
                const auto from=cursor;
                const bool insert=m.action==1 || m.action==4 || m.action==5;
                const int model=m.action==2 || m.action==4 ? 3 : m.action==3 || m.action==5 ? 7 : 16;
                const auto& cost=costs.at(std::to_string(model));
                const int api=cost.at("api_us"), service=cost.at("service_us").get<int>()+80;
                const auto last=model==16 ? r.mid : r.second;
                const auto begin=std::max(busy_until,relative(at)/1000);
                const auto alive=[&](Ns t){
                    return !aborted && r.sample.id==matched_versions[first.owner] &&
                        t-clock.earliest(r.sample.stamp)<=freshness && t+ms<first.release && t-started<ms;
                };
                const char* status="pending";
                if (installed) status="one_per_batch";
                else if (gate_used[first.owner][r.gate] || first.model!=16 || second.model!=16 || mid.active)
                    status="already_edited";
                else if (!alive(at) || r.first<from) status="expired_before_install";
                else if (required+m.cost>budget) status="budget";
                else if (last-from>=128) status="scan_limit";
                else {
                    const auto result=fleet24::check(ends,from,last,begin,[&](std::size_t k){
                        if (k-from==128) return fleet24::Slot{0,0,1};
                        if ((k==r.mid && insert) || (model!=16 && (k==r.first || k==r.second)))
                            return slot(k,service);
                        return slot(k,jobs[k].active && !jobs[k].dispatched ? jobs[k].service : 0);
                    },rebuild);
                    const auto commit=now();
                    status=!result.fits ? (result.end-from==128 ? "scan_limit" : "calendar_rejected") : "late_recheck";
                    if (result.fits && alive(commit)) {
                        std::copy(rebuild.begin(),rebuild.end(),ends.begin()+from);
                        const auto change=[&](Work& w){
                            w.model=model; w.cost=api; w.service=service; w.active=true;
                            w.log["model"]=model; w.log["risk_application"]=first.tag;
                        };
                        if (model!=16) { change(first); change(second); }
                        if (insert) { change(mid); mid.log["period_ms"]=90; }
                        required+=m.cost;
                        gate_used[first.owner][r.gate]=true;
                        installed=true;
                        audit["selected_action"]=m.action;
                        audit["selected_model"]=model;
                        audit["commit_ns"]=relative(commit);
                        audit["cost_after_us"]=required;
                        status="installed";
                    }
                    audit["local_check"]={{"cursor",from+1},{"last_edit",last+1},{"begin_us",begin},
                        {"scan",rebuild.size()},{"end",result.end+1},{"fits",result.fits},{"at_ns",relative(at)}};
                }
                attempts.push_back({{"action",m.action},{"status",status}});
                audit["status"]=status;
                if (installed) break;
            }
            audit["attempts"]=std::move(attempts);
        }
        jobs[risk_options[batch.indices.front()].first].log["risk_batch_us"]=(now()-started)/1000;
    };
    std::vector<std::thread> workers;
    for (std::size_t plane=0;plane<layouts.size();++plane) workers.emplace_back([&,plane]{
        auto& link=*links[plane];
        std::uint64_t version=0, unconfirmed=0;
        Ns held=0;
        unsigned last_adopted_index=0;
        unsigned last_adopted_base=0;
        unsigned previous=0;
        bool feedback_active=false;
        const auto record_receipt=[&](Work& job,const Sample& s) {
            job.log["adopt_server_ns"]=s.adopted;
            job.log["adoption_upper_ns"]=relative(clock.latest(s.adopted));
            job.log["receipt_ns"]=relative(now());
            job.log["status"]=clock.latest(s.adopted)<=job.cutoff ? "adopted" : "adopted_late";
            version=s.id; held=s.adopted; unconfirmed=0;
            last_adopted_index=job.lane_index;
            last_adopted_base=job.base_before+unsigned(!job.frequency_extra);
            if (elastic || risk || recovery_enabled || next2_trial) {
                std::lock_guard<std::mutex> lock(mutex);
                matched_versions[plane]=s.id;
                if (next2_trial) {
                    auto& st=next2_states[plane];
                    st.hold=clock.earliest(s.adopted)+250*ms;
                    st.version=unsigned(s.id); st.misses=0; st.pending=false;
                    if (job.tag==st.b1) st.b1=0;
                    if (job.tag==st.b2) st.b1=st.b2=0;
                    ++next2_revision;
                }
                if (limit_planning) recent_state[plane]={s,now(),0};
                if (waiting_for_recovery[plane] && job.release>=waiting_for_recovery[plane] &&
                    !job.recovery_extra && job.log["status"]=="adopted")
                    waiting_for_recovery[plane]=0;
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
            if (fleet48=="online" && table[index].count("feedback_edge")) {
                // Every edge is included in the admitted worst-case calendar.
                // Selecting it consumes its own position, never a peer's base update.
                const int edge=table[index].at("feedback_edge");
                require(edge>=0 && edge<=3 && w.frequency_extra,"invalid frequency edge");
                until(w.release-8*ms);
                const auto began=now();
                Sample s{};
                bool seen=false;
                if (version && !unconfirmed && began<w.release-2*ms) try {
                    seen=read_owned(link,names[plane],version,s);
                } catch (const std::exception&) {}
                if (!seen && version && !unconfirmed && now()<w.release-4*ms) try {
                    seen=read_owned(link,names[plane],version,s);
                } catch (const std::exception&) {}
                const auto observed=now();
                const bool valid=seen && s.id==version && s.adopted==held &&
                    clock.latest(s.stamp)<=observed && observed-clock.earliest(s.stamp)<=freshness;
                fleet48_feedback::Observation o{0.,0.,0.,0.,0.,false};
                if (valid) {
                    const auto& g=settings.at("fleet48_gates").at(plane);
                    const auto eta=[&](const Json& x){
                        const double dx=s.position[0]-x.at(0).get<double>(), dy=s.position[1]-x.at(1).get<double>();
                        const double nx=x.at(2),ny=x.at(3);
                        return -(dx*nx+dy*ny)/std::max(.3,s.velocity[0]*nx+s.velocity[1]*ny);
                    };
                    o.eta2=eta(g.at(0)); o.eta3=eta(g.at(1));
                    const auto& x=g.at(1);
                    const double dx=s.position[0]-x.at(0).get<double>(),dy=s.position[1]-x.at(1).get<double>();
                    const double nx=x.at(2),ny=x.at(3);
                    const double h=std::max(0.,std::min(.25,o.eta3));
                    o.projected=-ny*(dx+h*s.velocity[0])+nx*(dy+h*s.velocity[1]);
                    const auto ref=guides[plane].evaluate(std::max(0.,(s.position[0]-start_x[plane])/forward[plane]));
                    o.ey=s.position[1]-ref.position[1];
                    o.slope=s.velocity[1]-ref.velocity[1]*s.velocity[0]/forward[plane]; o.valid=true;
                }
                bool wanted=fleet48_feedback::choose(edge,o,continuity.value("half_width_m",.5),feedback_active);
                const auto lock_begin=now();
                std::unique_lock<std::mutex> lock(mutex);
                const auto checked=now();
                const auto first=cursor;
                std::size_t scanned=0;
                bool fits=false;
                const bool protected_fallback=edge==1 || edge==2;
                if (wanted && valid && !aborted && matched_versions[plane]==version && checked+ms<w.release &&
                    index>=first && index-first<256 && held && clock.earliest(held)+250*ms>w.release+55*ms) {
                    // Check the current backlog against the full admitted envelope until its completion re-joins.
                    const auto result=fleet24::check(ends,first,index,std::max(busy_until,relative(checked)/1000),[&](std::size_t i){
                        if (i-first>=256) return fleet24::Slot{0,0,1};
                        const auto& x=jobs[i];
                        return slot(i,x.active && !x.retired && !x.dispatched ? x.service:0);
                    },rebuild);
                    scanned=rebuild.size(); fits=result.fits && now()+ms<w.release;
                }
                const bool keep=wanted && (fits || (!valid && protected_fallback && checked<w.release));
                feedback_active=keep;
                if (!keep) {w.active=false; w.retired=true; ++completed; w.log["status"]="fleet48_not_committed";}
                const auto committed=now();
                lock.unlock(); cv.notify_all();
                w.log["fleet48_feedback"]={{"edge",edge},{"valid",valid},{"version",version},{"seen_ns",relative(observed)},
                    {"sample_server_ns",valid?s.stamp:0},{"eta2_s",o.eta2},{"eta3_s",o.eta3},{"ey_m",o.ey},{"slope_mps",o.slope},
                    {"projected_gate3_m",o.projected},{"wanted",wanted},{"fits",fits},{"kept",keep},{"scanned",scanned},
                    {"at_ns",relative(began)},{"commit_ns",relative(committed)},{"cpu_us",(committed-observed)/1000},
                    {"lock_us",(committed-checked)/1000},{"lock_wait_us",(checked-lock_begin)/1000}};
                if (!keep) continue;
            }
            for (const auto pair:transfer_events[index]) {
                auto& group=transfers[pair.first];
                const auto member=pair.second;
                until(group.freeze-7*ms);
                const auto began=now();
                if (limit_planning) {
                    std::unique_lock<std::mutex> lock(mutex);
                    const auto entry_locked=now();
                    const auto missing_urgency=[&] {
                        for (const auto* q:ready) if (q && !q->recovery_extra &&
                            q->cutoff<=now()+delivery_ns+(q->service+2000)*1000) return true;
                        return false;
                    };
                    const auto matches=[&](const TransferState& s,std::size_t owner,Ns at) {
                        return s.visible && s.state.adopted && s.state.id==matched_versions[owner] &&
                            at-clock.earliest(s.state.stamp)<=freshness;
                    };
                    const char* skip=nullptr;
                    Ns screening_lock_us=0,screening_cpu_us=0;
                    if (lite) {
                        std::array<std::pair<unsigned,LiteState>,96> candidates{};
                        unsigned n=0;
                        const auto own=lite_state(recent_state[plane],plane);
                        for (const auto peer:lite_peers[pair.first]) {
                            const auto& t=transfers[peer];
                            const auto owner=jobs[t.receiver].owner;
                            if (!t.decided && !lite_installed[owner] && began<t.freeze)
                                candidates[n++]={peer,lite_state(recent_state[owner],owner)};
                        }
                        screening_lock_us=(now()-entry_locked)/1000;
                        lock.unlock();
                        const auto screened=now();
                        const auto z=lite_estimate(own,w,began);
                        const auto order=[](Estimate risk,Ns freeze) {
                            return std::make_tuple(std::floor(risk.m/.015),-std::abs(risk.slope),freeze);
                        };
                        const auto rank=order(z,group.freeze);
                        unsigned better=0;
                        for (unsigned j=0;j<n;++j) {
                            const auto& peer=transfers[candidates[j].first];
                            const auto risk=lite_estimate(candidates[j].second,jobs[peer.receiver],began);
                            better+=lite_eligible(risk) && order(risk,peer.freeze)<rank;
                        }
                        screening_cpu_us=(now()-screened)/1000;
                        lock.lock();
                        if (lite_installed[plane]) skip="aircraft_already_served";
                        else if (!z.valid) skip="screen_missing_state";
                        else if (!lite_eligible(z)) skip="screen_no_response";
                        else if (better>=2) skip="screen_rank";
                        w.log["risk_lite"]={{"rank",better+1},{"peers",n},{"margin_m",z.m},
                            {"lead_s",z.lead},{"outward_mps",z.e*z.slope>0. ? std::abs(z.slope) : 0.},
                            {"state_age_us",own.visible ? (began-own.stamp)/1000 : -1},
                            {"state_visible_ns",own.visible ? relative(own.visible) : 0},
                            {"state_version_matched",own.matches},
                            {"cpu_us",screening_cpu_us},{"lock_us",screening_lock_us},
                            {"model20_22_shadow",lite_eligible(z) && std::abs(z.e)>=.08 && std::abs(z.slope)>=.08}};
                    }
                    const char* limit_reason=nullptr;
                    if (skip) {}
                    else if (!version || unconfirmed || now()>=group.freeze) skip="unavailable_version";
                    else if (missing_urgency()) skip="basis_first";
                    else {
                        const auto t=relative(now())/1000;
                        limit_reason=planner.reject(t);
                        if (limit_reason) skip="planning_window";
                        else planner.acquire(t);
                    }
                    if (skip) {
                        group.decided=true;
                        w.log["plan_start"]={{"status",skip},{"at_ns",relative(began)}};
                        if (limit_reason) w.log["plan_start"]["limit_reason"]=limit_reason;
                        continue;
                    }
                    auto cached=recent_state[plane];
                    // The cached state must survive the upcoming freeze, not
                    // only be fresh at the beginning of this prefetch window.
                    const bool fetch=!matches(cached,plane,group.freeze+ms);
                    lock.unlock();
                    Sample sample{};
                    bool observed=false;
                    if (fetch) {
                        try {observed=read_owned(link,names[plane],version,sample);}
                        catch (const std::exception&) {}
                        if (observed) cached={sample,now(),began};
                    }
                    until(group.freeze);
                    const auto lock_wait=now();
                    lock.lock();
                    if (cached.visible<=group.freeze && matches(cached,plane,now())) group.states[0]=cached;
                    for (unsigned m=1;m<group.members.size();++m) {
                        const auto peer=jobs[group.members[m]].owner;
                        if (recent_state[peer].visible<=group.freeze && matches(recent_state[peer],peer,now()))
                            group.states[m]=recent_state[peer];
                    }
                    const bool protect=missing_urgency();
                    Ns held_us=0;
                    if (!protect && group.states[0].visible) held_us=resolve_transfer(group,lock_wait,&lock);
                    else group.decided=true;
                    if (lite && w.active) lite_installed[plane]=1;
                    planner.release(relative(now())/1000,held_us+screening_lock_us);
                    lock.unlock();
                    w.log["plan_start"]={{"status",protect ? "basis_first" :
                        group.states[0].visible ? "checked" : "no_matching_state"},
                        {"at_ns",relative(began)},{"target_extra_rpc",fetch},{"extra_rpc_matched",observed}};
                    continue;
                }
                Sample sample{};
                if (version && !unconfirmed && began<group.freeze &&
                    read_owned(link,names[plane],version,sample)) {
                    const auto visible=now();
                    std::lock_guard<std::mutex> lock(mutex);
                    if (!group.decided && visible<=group.freeze)
                        group.states[member]={sample,visible,began};
                }
                until(group.freeze);
                const auto lock_wait=now();
                std::lock_guard<std::mutex> lock(mutex);
                if (!group.decided) resolve_transfer(group,lock_wait);
            }
            const bool probe=patch && names[plane]==gate_patch.at("vehicle").get<std::string>() &&
                             relative(w.release)/ms==gate_patch.at("probe_ms").get<Ns>();
            if (probe) w.log["gate_decision"]={{"status","missing_matched_receipt"}};
            if (w.risk_index>=0) {
                auto& option=risk_options[w.risk_index];
                auto& batch=risk_batches[risk_membership[w.risk_index]];
                until(batch.freeze-8*ms);
                Sample observation{};
                bool observed=false;
                if (version && !unconfirmed && now()<batch.freeze) try {
                    observed=read_owned(link,names[plane],version,observation);
                } catch (const std::exception&) {}
                if (observed) {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (!batch.decided) {option.sample=observation; option.visible=now();}
                }
                until(batch.freeze);
                std::lock_guard<std::mutex> lock(mutex);
                if (!batch.decided) resolve_risk(batch);
            }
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
            if (recovery_enabled && recovery_admit && w.active && w.recovery_extra && !transferred[index]) {
                until(w.release-12*ms);
                std::lock_guard<std::mutex> lock(mutex);
                const auto started=now();
                const auto from=cursor;
                const recovery_slack::Request current{0,w.service,held ? clock.earliest(held)/1000 : 0,
                                                       w.successor/1000,unsigned(w.tag),true};
                const bool confirmed=held && !unconfirmed && version==matched_versions[plane];
                const bool fixture=test_action=="withdraw" && plane==0 && !waiting_for_recovery[plane] &&
                                   relative(w.release)/ms==continuity.value("test_release_ms",-1);
                const auto begin=std::max(busy_until,relative(started)/1000);
                const int observed=time_joint ? w.service : std::max(w.service,busy_service_us);
                // A conservative early look for work that cannot finish in the next 180 ms.
                bool pressure=false;
                auto estimate=begin;
                const auto last=std::min(jobs.size(),from+256);
                for (auto i=from;i<last && jobs[i].release<=w.release+180*ms;++i) {
                    if (!jobs[i].active || jobs[i].dispatched || jobs[i].retired) continue;
                    const auto q=slot(i,time_joint ? jobs[i].service : observed);
                    estimate=std::max(estimate,q.ready)+q.service;
                    if (estimate>=q.due && !jobs[i].recovery_extra) {pressure=true;break;}
                }
                const auto still_valid=[&](Ns t) {
                    return !aborted && confirmed && version==matched_versions[plane] &&
                           t+ms<w.release && t<started+ms && from<=index && index-from<256 &&
                           !w.ready && !w.dispatched && !w.retired &&
                           recovery_slack::can_withdraw(current,confirmed,waiting_for_recovery[plane]!=0);
                };
                if (pressure || fixture) {
                    const char* status="protected_or_stale";
                    unsigned checked=0;
                    if (still_valid(started)) {
                        const auto result=fleet24::check(ends,from,index,begin,[&](std::size_t i){
                            if (i-from==256) return fleet24::Slot{0,0,1};
                            const auto& candidate=jobs[i];
                            return slot(i,i!=index && candidate.active && !candidate.dispatched && !candidate.retired
                                                 ? candidate.service : 0);
                        },rebuild);
                        checked=unsigned(rebuild.size());
                        status=!result.fits ? "calendar_rejected" : "expired";
                        if (result.fits && still_valid(now())) {
                            std::copy(rebuild.begin(),rebuild.end(),ends.begin()+from);
                            w.active=false; w.recovery_withdrawn=true; required-=w.cost;
                            live_api-=w.cost;
                            waiting_for_recovery[plane]=w.successor;
                            status="withdrawn";
                        }
                    }
                    w.log["recovery_admission"]={{"status",status},{"fixture",fixture},{"at_ns",relative(started)},
                        {"cost_after_us",required},{"successor_ms",relative(w.successor)/ms},{"from",from+1},
                        {"held_early_ns",held?relative(clock.earliest(held)):0},{"version",version},{"begin_us",begin},
                        {"slack_us",recovery_slack::slack(current)},{"checked",checked},{"observed_us",observed},
                        {"duration_us",(now()-started)/1000}};
                }
            }
            if (screen_extra && w.frequency_extra) {
                using namespace admission_next2;
                until(w.release-4*admission_next2::ms);
                const auto begin=now();
                std::unique_lock<std::mutex> lock(mutex);
                auto at=now();
                auto revision=next2_revision;
                Ns available=at, cpu=0, locked=0;
                unsigned count=0;
                Verdict result;
                result.reason=deadline;
                if (!version || unconfirmed || (held && clock.earliest(held)+250*admission_next2::ms<=at)) result.reason=no_state;
                else if (next2_planning) result.reason=already_planning;
                else if (!aborted && at+200000<w.release) {
                    next2_planning=true;
                    for (unsigned retry=0;retry<2;++retry) {
                        at=now(); revision=next2_revision;
                        const auto snapshot=window_snapshot(at,w,0);
                        count=unsigned(snapshot.jobs.size()); available=snapshot.available;
                        auto split=now();
                        locked+=split-at;
                        lock.unlock();
                        result=compare(snapshot,next2_profile,{Move::insert,unsigned(w.tag)});
                        if (result.reason==accepted)
                            result=compare(snapshot,next2_profile,{Move::insert,unsigned(w.tag)},true);
                        cpu+=now()-split;
                        lock.lock();
                        if (now()>=w.release || now()-begin>2*admission_next2::ms) {result.reason=deadline; break;}
                        if (result.reason!=accepted || revision==next2_revision) break;
                        result.reason=stale;
                    }
                    next2_planning=false;
                }
                if (result.reason==accepted && !aborted) {
                    w.frequency_enabled=true;
                    w.log["frequency_admitted"]=true;
                    ++next2_revision;
                } else {
                    w.retired=true;
                    ++completed;
                    w.log["status"]="frequency_not_admitted";
                    w.log["retired_ns"]=relative(now());
                }
                next2_events.push_back({relative(at),relative(available),cpu,locked,unsigned(w.tag),0,
                    unsigned(version),count,revision,result,0,0,relative(now())});
                lock.unlock();
                cv.notify_all();
                if (!w.frequency_enabled) continue;
            }
            bool active;
            if (editable_at_release[index]) {
                // The donor may have started waiting before the target commits.
                // Read the reservation under the same lock as the final edit,
                // once its publication guard has closed.
                until(w.release);
                std::lock_guard<std::mutex> lock(mutex);
                active=w.active;
            } else {
                active=w.active;
            }
            if (!active && !best_effort) {
                w.log["status"]=w.recovery_withdrawn ? "recovery_withdrawn" :
                                transferred[index] ? "recovery_transferred" : "unused_opportunity";
                {std::lock_guard<std::mutex> lock(mutex); w.retired=true; ++completed;}
                cv.notify_all();
                continue;
            }
            std::string phase="input";
            try {
                until(w.release);
                w.log["input_begin_ns"]=relative(now());
                unsigned reads=0;
                unsigned failures[4]={0,0,0,0};
                std::uint64_t returned=0;
                const Ns input_limit=w.release+24*ms;
                while (now()<input_limit) {
                    ++reads;
                    SampleRead diagnostic{};
                    const bool got=read_owned(link,names[plane],version,w.input,unconfirmed,
                                               recovery_enabled ? &diagnostic : nullptr);
                    if (recovery_enabled) {
                        ++failures[diagnostic.result];
                        if (diagnostic.result>=SampleRead::other) returned=diagnostic.returned;
                    }
                    if (got) {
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
                    if (recovery_enabled) w.log["recovery_sample"]={{"empty",failures[0]},{"timeout",failures[1]},
                        {"other_version",failures[2]},{"matching",failures[3]},{"last_returned",returned},
                        {"expected",version},{"pending",unconfirmed},{"held_early_ns",held?relative(clock.earliest(held)):0}};
                } else {
                    w.previous_adopted=held ? clock.earliest(held) : 0;
                    if (continuity_trial && held) {
                        w.misses=screen_extra ? w.base_before-last_adopted_base : w.lane_index-last_adopted_index-1;
                        w.log["hold_limit_ns"]=relative(w.previous_adopted+250*ms);
                        w.log["misses_since_adoption"]=w.misses;
                    }
                    const auto following=screen_extra && w.next_base ? jobs[w.next_base-1].release : w.successor;
                    if (continuity_trial && following)
                        w.log["next_release_ns"]=relative(following);
                    w.cutoff=std::min(w.release+55*ms,clock.earliest(w.input.stamp)+freshness);
                    if (held) w.cutoff=std::min(w.cutoff,clock.earliest(held)+250*ms);
                    // Leave the existing eight-ms receipt window before the
                    // next protected release on this aircraft.
                    if (best_effort && w.optional && w.successor)
                        w.cutoff=std::min(w.cutoff,w.successor-8*ms);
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
                            if (next2_trial) ++next2_revision;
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
                            accepted=link.call("falconFeatureCommand",names[plane],wire(w.tag),wire(w.input.id),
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
                                if (read_owned(link,names[plane],w.tag,s) && s.adopted) {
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
                if (next2_trial) {
                    auto& st=next2_states[plane];
                    w.log["retired_ns"]=relative(now());
                    st.pending=unconfirmed!=0;
                    st.misses=w.base_before+unsigned(!w.frequency_extra)-last_adopted_base;
                    if (w.tag==st.b2) st.b1=st.b2=0;
                    ++next2_revision;
                }
            }
            cv.notify_all();
        }
    });
    const auto infer_whole=[&](Work& w){
    if (now()+delivery_ns+w.service*1000>=w.cutoff || spent+w.cost>budget)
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
    };
    std::exception_ptr failure;
    try {
        std::unique_lock<std::mutex> lock(mutex);
        bool skip_expensive_once=false;
        while (completed<jobs.size()) {
            const bool skip_expensive=skip_expensive_once;
            skip_expensive_once=false;
            const auto locked_at=continuity_trial ? now() : Ns(0);
            Work** next=nullptr;
            for (auto& w:ready) if (w) {
                if (!next || (policy!="fifo" ? std::tie(w->cutoff,w->ready,w->tag)<std::tie((*next)->cutoff,(*next)->ready,(*next)->tag)
                                           : std::tie(w->ready,w->tag)<std::tie((*next)->ready,(*next)->tag))) next=&w;
            }
            if (calendar) {
                while (cursor<jobs.size() && ((best_effort && jobs[cursor].optional) ||
                       jobs[cursor].retired || ((risk || recovery_enabled) && jobs[cursor].dispatched))) {
                    if (best_effort && jobs[cursor].active) protected_api-=jobs[cursor].cost;
                    ++cursor;
                }
                next=nullptr;
                if (cursor<jobs.size()) for (auto& w:ready) if (w==&jobs[cursor]) next=&w;
            }
            continuity_dispatch::Choice continuity_choice;
            admission_next2::Verdict promised;
            std::array<continuity_dispatch::Job,continuity_dispatch::max_visible> visible{};
            std::size_t visible_count=0;
            unsigned continuity_head=0;
            Ns decision_epoch=0, search_ns=0, decision_unlocked=0;
            if (continuity_trial) {
                if (cursor<jobs.size()) continuity_head=unsigned(jobs[cursor].tag);
                // The worker holds on this request until computed. Its
                // published input/version snapshot cannot change under us.
                for (auto& w:ready) if (w) {
                    visible[visible_count++]={unsigned(w->tag),w->ready,w->cutoff,w->service*1000,
                        w->previous_adopted ? w->previous_adopted+250*ms : 0,
                        screen_extra ? (w->next_base ? jobs[w->next_base-1].release : 0) : w->successor,w->misses};
                }
                decision_epoch=now();
                if (ready_edf) {
                    next=nullptr;
                    bool rejected=false;
                    for (auto& w:ready) if (w && (decision_epoch+delivery_ns+w->service*1000>=w->cutoff ||
                            w->input.id!=matched_versions[w->owner] || spent+w->cost>budget)) {
                        w->log["status"]=spent+w->cost>budget ? "dpu_budget_exhausted" :
                            w->input.id!=matched_versions[w->owner] ? "stale_before_dpu" : "late_before_dpu";
                        w->log["dispatch_guard_ns"]=relative(decision_epoch);
                        w->dispatched=true;
                        w->computed=true;
                        w=nullptr;
                        rejected=true;
                    }
                    if (rejected) {
                        if (next2_trial) ++next2_revision;
                        cv.notify_all();
                        continue;
                    }
                    continuity_choice=continuity_dispatch::choose(visible,visible_count,decision_epoch,
                                                                  origin+route_finish,protect);
                    auto chosen=continuity_choice.selected;
                    if (next2 && continuity_choice.reason==1 && chosen) {
                        using namespace admission_next2;
                        const auto& target=jobs[chosen-1];
                        auto at=now();
                        const auto revision=next2_revision;
                        Verdict result;
                        result.reason=unsafe_donor;
                        if (skip_expensive || next2_planning) result.reason=already_planning;
                        Ns cpu=0, locked=0;
                        unsigned count=0;
                        if (!target.frequency_extra && !skip_expensive && !next2_planning) {
                            next2_planning=true;
                            const auto snapshot=window_snapshot(at,target,continuity_choice.displaced);
                            count=unsigned(snapshot.jobs.size());
                            const auto split=now();
                            locked=split-at;
                            lock.unlock();
                            result=compare(snapshot,next2_profile,{Move::promote,chosen});
                            if (result.reason==accepted)
                                result=compare(snapshot,next2_profile,{Move::promote,chosen},true);
                            cpu=now()-split;
                            lock.lock();
                            decision_unlocked+=now()-split;
                            next2_planning=false;
                            if (now()-at>700000) result.reason=deadline;
                            if (next2_revision!=revision) result.reason=stale;
                        }
                        next2_events.push_back({relative(at),relative(at),cpu,locked,chosen,1,
                            unsigned(target.input.id),count,revision,result,continuity_choice.edf,
                            continuity_choice.displaced,relative(now())});
                        if (result.reason==stale) {
                            skip_expensive_once=true;
                            continue;
                        }
                        if (result.reason!=accepted || now()+delivery_ns+target.service*1000>=target.cutoff) {
                            chosen=continuity_choice.edf;
                            continuity_choice.reason=4;
                        } else {
                            continuity_choice.displaced=result.donor;
                            promised=result;
                        }
                    }
                    if (screen_extra && chosen && jobs[chosen-1].frequency_extra && visible_count>1 &&
                            !skip_expensive && !next2_planning) {
                        using namespace admission_next2;
                        auto& target=jobs[chosen-1];
                        // An extra may itself be the sole remaining update before
                        // the last confirmed command expires. Keep the ordinary
                        // EDF/hard-check path for that case and log it separately.
                        const auto hold=next2_states[target.owner].hold;
                        const bool sole=hold && target.next_base && jobs[target.next_base-1].release>=hold;
                        const auto at=now();
                        const auto revision=next2_revision;
                        if (!sole) {
                            next2_planning=true;
                            const auto snapshot=window_snapshot(at,target,0);
                            const auto split=now();
                            lock.unlock();
                            auto result=compare(snapshot,next2_profile,{Move::commit,chosen});
                            const auto cpu=now()-split;
                            lock.lock();
                            decision_unlocked+=now()-split;
                            next2_planning=false;
                            if (next2_revision!=revision) result.reason=stale;
                            else if (now()-at>700000) result.reason=deadline;
                            next2_events.push_back({relative(at),relative(at),cpu,split-at,chosen,2,
                                unsigned(target.input.id),unsigned(snapshot.jobs.size()),revision,result,continuity_choice.edf,0,relative(now())});
                            if (result.reason==stale || result.reason==deadline) {
                                skip_expensive_once=true;
                                continue;
                            }
                            if (result.reason!=accepted) {
                                target.frequency_enabled=false;
                                target.dispatched=true;
                                target.computed=true;
                                target.log["status"]="frequency_withdrawn_ready";
                                target.log["dispatch_guard_ns"]=relative(now());
                                ready[target.owner]=nullptr;
                                ++next2_revision;
                                cv.notify_all();
                                continue;
                            }
                        } else {
                            Verdict result;
                            result.reason=accepted;
                            next2_events.push_back({relative(at),relative(at),0,0,chosen,3,
                                unsigned(target.input.id),0,revision,result,continuity_choice.edf,0,relative(now())});
                        }
                    }
                    if (chosen && now()+delivery_ns+jobs[chosen-1].service*1000>=jobs[chosen-1].cutoff) {
                        chosen=continuity_choice.edf;
                        continuity_choice.reason=3;
                    }
                    if (chosen) next=&ready[jobs[chosen-1].owner];
                }
                search_ns=now()-decision_epoch;
            }
            if (best_effort && !next) {
                for (auto& w:ready) if (w && w->optional &&
                    (!next || std::tie(w->cutoff,w->ready,w->tag)<std::tie((*next)->cutoff,(*next)->ready,(*next)->tag)))
                    next=&w;
                if (next) {
                    auto& candidate=**next;
                    const auto finish=relative(now())/1000+candidate.service;
                    const char* rejected=spent+protected_api+candidate.cost>budget ? "optional_api_reserved" :
                        finish>=relative(candidate.cutoff-delivery_ns)/1000 ? "late_before_dpu" :
                        finish>protected_start[cursor] ? "optional_protected_suffix" : nullptr;
                    if (rejected) {
                        candidate.log["status"]=rejected;
                        candidate.log["protected_api_remaining_us"]=protected_api;
                        *next=nullptr;
                        candidate.computed=true;
                        cv.notify_all();
                        continue;
                    }
                }
            }
            if (!next) { cv.wait(lock); continue; }
            std::array<joint_policy::Ready,3> group{};
            std::array<std::uint64_t,3> tags{};
            std::array<Ns,3> cutoffs{}, readiness{};
            int count=0;
            Ns decision_start=0;
            std::uint64_t edf_tag=0;
            if (ready_edf) {
                count=int(visible_count);
                edf_tag=continuity_choice.edf;
                decision_start=decision_epoch;
            } else if (restricted) {
                std::vector<joint_policy::Ready> full;
                full.reserve(ready.size());
                for (std::size_t owner=0;owner<ready.size();++owner) if (ready[owner]) {
                    const auto& job=*ready[owner];
                    full.push_back({int(owner),job.service,job.cutoff/1000,job.ready/1000,job.weight});
                }
                count=int(full.size());
                const auto earliest=std::min_element(full.begin(),full.end(),[&](const auto& a,const auto& b){
                    const auto& x=*ready[a.owner];
                    const auto& y=*ready[b.owner];
                    return std::tie(x.cutoff,x.ready,x.tag)<std::tie(y.cutoff,y.ready,y.tag);
                });
                edf_tag=recovery_enabled ? ready[earliest->owner]->tag : (*next)->tag;
                decision_start=now();
                if (time_joint && count>1 && continuity.count("gate3_time_s")) {
                    auto& first=**next;
                    auto peer=cursor+1;
                    while (peer<jobs.size() && peer-cursor<256 &&
                           (!jobs[peer].active || jobs[peer].retired || jobs[peer].dispatched)) ++peer;
                    if (peer<jobs.size() && peer-cursor<256 &&
                        ready[jobs[peer].owner]==&jobs[peer]) {
                        auto& other=jobs[peer];
                        const auto now_us=now()/1000;
                        const int delivery=6000;
                        const auto feasible=[&](const Work& a,const Work& b,Ns begin,int guard=0){
                            const auto ea=begin+a.service;
                            const auto eb=ea+b.service;
                            return ea+delivery+guard<a.cutoff/1000 && eb+delivery+guard<b.cutoff/1000 &&
                                   eb-origin/1000+guard<=ends[peer];
                        };
                        const int guard=seven_models ? continuity.value("dispatch_guard_us",0) : 0;
                        const bool original=feasible(first,other,now_us), reverse=feasible(other,first,now_us,guard);
                        const double x=dispatch_weight(first),y=dispatch_weight(other);
                        const double gain=y*first.service-x*other.service;
                        const bool versions=first.input.id==matched_versions[first.owner] &&
                                            other.input.id==matched_versions[other.owner];
                        const bool edf=base19 && continuity.value("local_edf",false);
                        const bool useful=edf ? other.tag==edf_tag : ((test_action=="time_sigma" || gain>300.) &&
                            (base19 || first.service>=2000));
                        const bool change=(edf || time_joint_order) && !first.time_joint_yielded && versions && reverse &&
                            (!original || useful) &&
                            now()-decision_start<ms && feasible(other,first,now()/1000,guard);
                        auto& chosen=change ? other : first;
                        chosen.log["time_joint_dispatch"]={{"head",first.tag},{"peer",other.tag},{"at_ns",relative(decision_start)},
                            {"selected",chosen.tag},{"original_fits",original},{"reverse_fits",reverse},
                            {"edf",edf_tag},{"spt",first.service<=other.service ? first.tag:other.tag},
                            {"head_service_us",first.service},{"peer_service_us",other.service},
                            {"head_weight",x},{"peer_weight",y},{"score_gain_us",gain},
                            {"head_cutoff_ns",relative(first.cutoff)},{"peer_cutoff_ns",relative(other.cutoff)},
                            {"swapped",change},{"local_edf",edf},
                            {"already_yielded",first.time_joint_yielded},{"versions",versions}};
                        if (change) {
                            first.time_joint_yielded=true;
                            next=&ready[other.owner];
                        }
                    }
                }
                if (recovery_enabled && !time_joint && count>1) {
                    const auto head=cursor;
                    auto peer=head+1;
                    while (peer<jobs.size() && peer-head<256 &&
                           (!jobs[peer].active || jobs[peer].retired || jobs[peer].dispatched)) ++peer;
                    auto& first=jobs[head];
                    if (peer<jobs.size() && peer-head<256) {
                        auto& alternate=jobs[peer];
                        if (ready[alternate.owner]==&alternate) {
                            const auto request=[](const Work& x) {
                                return recovery_slack::Request{x.cutoff/1000,x.service,x.previous_adopted/1000,
                                                               x.successor/1000,unsigned(x.tag),x.recovery_extra};
                            };
                            const auto a=request(first), b=request(alternate);
                            const auto started=now();
                            const auto finish=relative(started)/1000+a.service+b.service;
                            const bool joint_fit=recovery_slack::exchange(started/1000,a,b,delivery_ns/1000,
                                                                          recovery_rank,test_action=="swap");
                            const bool versions=first.input.id==matched_versions[first.owner] &&
                                                alternate.input.id==matched_versions[alternate.owner];
                            const bool suffix=finish<=ends[peer];
                            const bool commit=recovery_exchange && joint_fit && versions && suffix &&
                                now()-decision_start<ms && recovery_slack::fits(now()/1000+a.service,b,delivery_ns/1000)==false &&
                                recovery_slack::fits(now()/1000+b.service,a,delivery_ns/1000);
                            const bool fixture=recovery_exchange && test_action=="swap" && joint_fit && versions && suffix &&
                                now()-decision_start<ms && recovery_slack::fits(now()/1000+b.service,a,delivery_ns/1000);
                            if (commit || fixture) next=&ready[alternate.owner];
                            first.log["recovery_choice"]={{"status",commit || fixture ? "swapped" : "retained"},
                                {"fixture",fixture},{"own",first.tag},{"peer",alternate.tag},{"edf",edf_tag},
                                {"a_slack_us",recovery_slack::slack(a)},{"b_slack_us",recovery_slack::slack(b)},
                                {"base_rank_peer",recovery_slack::prefer(b,a,false)},
                                {"slack_rank_peer",recovery_slack::prefer(b,a,true)},{"eligible",joint_fit},
                                {"suffix_safe",suffix},{"versions_match",versions},{"at_ns",relative(started)},
                                {"duration_us",(now()-decision_start)/1000}};
                        }
                    }
                }
                if (joint && !calendar && dispatch_mode=="sigma" && count>1)
                    next=&ready[joint_policy::dispatch_bounded(full,decision_start/1000)];
                if (risk_order && count>1) {
                    auto& original=**next;
                    auto other=cursor+1;
                    while (other<jobs.size() && !jobs[other].active) ++other;
                    if (other<jobs.size()) {
                        auto& alternate=jobs[other];
                        const auto checked=now();
                        const auto at=relative(checked)/1000;
                        const int delivery=6000;
                        const int resolution=risk_spec.value("dispatch_resolution_us",3000);
                        bool fits=false;
                        const char* reason="adjacent_not_ready";
                        if (ready[alternate.owner]==&alternate && !alternate.dispatched) {
                            reason="no_resolvable_adoption_crossing";
                            if (current_risk_until[alternate.owner]>=checked &&
                                current_risk[alternate.owner]<=risk_threshold &&
                                gate_risk::useful_swap(checked/1000,original.service,alternate.service,
                                                       original.cutoff/1000,alternate.cutoff/1000,delivery,resolution)) {
                                // The swapped pair must rejoin the admitted suffix at its previous end.
                                const auto finish=at+original.service+alternate.service;
                                fits=finish<=ends[other];
                                reason=fits ? "swap" : "suffix";
                            }
                        }
                        original.log["risk_dispatch"]={{"status",reason},{"at_ns",relative(checked)},
                            {"alternative",alternate.tag},{"default",original.tag},
                            {"finish_us",at+original.service+alternate.service},{"suffix_us",ends[other]},
                            {"delivery_us",delivery},{"resolution_us",resolution}};
                        if (fits) next=&ready[alternate.owner];
                    }
                }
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
#ifdef FALCON_SEVEN_SEGMENTS
            std::size_t split_peer=jobs.size();
            SplitChoice* split=nullptr;
            const int segment_guard=continuity.value("segment_guard_us",350);
            if ((segment_mode!="whole" || segment_shadow || segment_mechanism) &&
                calendar && cursor+1<jobs.size() && *next==&jobs[cursor] &&
                !(**next).time_joint_yielded) {
                auto& lead=**next;
                auto peer=cursor+1;
                while (peer<jobs.size() && peer-cursor<256 &&
                       (!jobs[peer].active || jobs[peer].retired || jobs[peer].dispatched)) ++peer;
                const auto begin=now();
                const auto predicted=peer<jobs.size() ? jobs[peer].release+segment_ready_us*1000 : 0;
                const auto begin_us=relative(begin)/1000;
                const bool observed=base19 && (lead.model==16 || lead.model==22) &&
                                    segment_first_us<=begin_us && begin_us<=segment_last_us &&
                                    peer<jobs.size() && peer-cursor<256 && lead.owner!=jobs[peer].owner;
                const auto predicted_in_window=predicted>=begin-400000 && predicted<=begin+1500000;
                if (observed) {
                    const auto& candidate=jobs[peer];
                    lead.log["segment_probe"]={{"peer",candidate.tag},{"at_ns",relative(begin)},
                        {"predicted_ns",relative(predicted)},{"one_ready",count==1},
                        {"already_ready",ready[candidate.owner]==&candidate},{"prediction",predicted_in_window},
                        {"long_weight",dispatch_weight(lead)},{"mechanism",segment_mechanism}};
                }
                if (count==1 && segment_mode!="whole" && (!base19 || observed) &&
                    peer<jobs.size() && peer-cursor<256 && lead.owner!=jobs[peer].owner &&
                    predicted_in_window) {
                    auto& alternate=jobs[peer];
                    if (segment_mode=="wait") {
                        const auto limit=std::min({begin+1200000,
                            lead.cutoff-delivery_ns-(lead.service+alternate.service+segment_guard)*1000,
                            origin+(ends[peer]-lead.service-alternate.service-segment_guard)*1000});
                        if (limit>begin) {
                            cv.wait_until(lock,Clock::time_point(std::chrono::nanoseconds(limit)),[&] {
                                return aborted || ready[alternate.owner]==&alternate;
                            });
                            const auto after=now();
                            const auto alt_end=after+(alternate.service+segment_guard)*1000;
                            const auto long_end=alt_end+lead.service*1000;
                            const bool first=ready[alternate.owner]==&alternate && !aborted &&
                                alt_end+delivery_ns<alternate.cutoff && long_end+delivery_ns<lead.cutoff &&
                                relative(long_end)/1000<=ends[peer] &&
                                alternate.input.id==matched_versions[alternate.owner];
                            lead.log["segment_wait"]={{"begin_ns",relative(begin)},{"end_ns",relative(after)},
                                                       {"peer",alternate.tag},{"peer_first",first}};
                            if (first) {
                                lead.time_joint_yielded=true;
                                next=&ready[alternate.owner];
                            }
                        }
                    } else {
                        auto& offer=split_models[lead.model];
                        const auto cost=offer.api-lead.cost;
                        const int service=offer.front+offer.resumed;
                        if (offer.engine && begin+delivery_ns+(service+segment_guard)*1000<lead.cutoff &&
                            relative(begin)/1000+service+segment_guard<=ends[cursor] &&
                            required+cost<=edited_api_cap && live_api+cost<=edited_api_cap && spent+offer.api<=budget) {
                            split_peer=peer;
                            split=&offer;
                            required+=cost;
                            live_api+=cost;
                            lead.cost=offer.api;
                            lead.service=service;
                        }
                    }
                }
            }
#endif
            const auto decision_cost=dispatch_audit ? now()-decision_start : 0;
            auto& w=**next;
            bool segmented=false;
            *next=nullptr;
            if (next2_trial) {
                w.dispatched=true;
                next2_busy_start=now();
                next2_states[w.owner].pending=true;
                if (continuity_choice.reason==1 && promised.donor) {
                    auto& st=next2_states[jobs[promised.donor-1].owner];
                    st.b1=promised.b1; st.b2=promised.b2;
                }
                ++next2_revision;
            }
            if (calendar) {
                if (cursor<jobs.size() && &w==&jobs[cursor]) {
                    if (best_effort) protected_api-=w.cost;
                    ++cursor;
                }
                if (risk || recovery_enabled) w.dispatched=true;
                if (window_guard) running_release_ms=release_millis(w);
                busy_until=relative(now())/1000+w.service;
            }
            if (continuity_trial) {
                const auto end=now();
                continuity_events.push_back({relative(decision_epoch),end-locked_at-decision_unlocked,next2_trial ? end-decision_epoch :
                    ready_edf ? search_ns : end-decision_epoch,
                    continuity_head,unsigned(edf_tag),
                    unsigned(w.tag),continuity_choice.critical,continuity_choice.displaced,continuity_choice.reason,
                    continuity_choice.boundary,unsigned(continuity_tags.size()),unsigned(visible_count)});
                for (std::size_t i=0;i<visible_count;++i) continuity_tags.push_back(std::uint16_t(visible[i].tag));
            }
            lock.unlock();
            w.log["dispatch_ns"]=relative(now());
            if (joint || restricted) {
                w.log["ready_count"]=count;
                w.log["edf_first_tag"]=edf_tag;
            }
            if (dispatch_audit) {
                w.dispatch_choice=decision_cost;
                if (count>1 && !restricted) {
                    w.dispatch_start=decision_start;
                    w.dispatch_count=count;
                    for (int i=0;i<count;++i)
                        w.dispatch_jobs.push_back({tags[i],cutoffs[i],readiness[i],group[i]});
                }
            }
#ifdef FALCON_SEVEN_SEGMENTS
            if (split) {
                segmented=true;
                segment::ActivationSlot activation;
                const auto sample_time=clock.earliest(w.input.stamp);
                const segment::Key key{wire_base,w.owner+1,wire(w.tag),w.input.id,w.input.id,
                    segment::Ns(sample_time),segment::Ns(w.cutoff-delivery_ns),w.model,split->engine->spec().cut};
                segment::Time front{},tail{};
                segment::Codes codes{};
                segment::Physical values{};
                w.log["dpu_start_ns"]=relative(now());
                auto result=segment::Status::missing;
                const auto attempt_segment=[&](auto run,segment::Time& logged){
                    try { return run(); }
                    catch (const std::exception& e) {
                        w.log["segment_error"]=e.what();
                        if(logged.api_begin && !logged.api_end) logged.api_end=now();
                        return segment::Status::missing;
                    }
                };
                result=attempt_segment([&]{return split->engine->start(key,w.input.raw,activation,front);},front);
                Work* yielded=nullptr;
                if (result==segment::Status::ok && segment_mode=="yield") {
                    lock.lock();
                    auto& peer=jobs[split_peer];
                    const auto at=now();
                    if (ready[peer.owner]==&peer && !peer.dispatched && !peer.retired &&
                        peer.input.id==matched_versions[peer.owner] && w.input.id==matched_versions[w.owner]) {
                        const auto visible=peer.log.value("visible_ns",relative(peer.ready))+origin;
                        const segment::TailChoice inputs{at/1000,peer.service,split->tail,split->resumed,
                            (w.cutoff-delivery_ns)/1000,(peer.cutoff-delivery_ns)/1000,
                            origin/1000+ends[split_peer],segment_guard,visible/1000,
                            Ns(front.api_begin/1000),Ns(front.api_end/1000),dispatch_weight(w),dispatch_weight(peer)};
                        const auto decision=segment::decide_tail(inputs,300.);
                        bool allow=decision.yield;
                        w.log["segment_yield_check"]={{"peer",peer.tag},{"boundary_ns",relative(at)},
                            {"new_during_prefix",decision.new_during_prefix},{"continue_fits",decision.continuation_fits},
                            {"insert_fits",decision.insertion_fits},{"benefit_us",decision.benefit_us},
                            {"long_weight",inputs.long_weight},{"peer_weight",inputs.peer_weight},
                            {"peer_visible_ns",relative(visible)}};
                        if (phase_segment) {
                            // Forecast from the last known adoption, which is a noisy take-phase witness.
                            // The phase gate never relaxes original freshness or device cutoffs.
                            const auto crosses=[&](const Work& item, double early, double late) {
                                if (!item.input.adopted) return 0.;
                                const auto lo=clock.earliest(item.input.adopted)/1000.;
                                const auto hi=clock.latest(item.input.adopted)/1000.;
                                const auto drift=std::max(0.,late-lo)/phase_step*phase_drift;
                                return segment::phase_crossing(early+phase_delivery,late+phase_delivery,
                                        lo-phase_error-drift,hi+phase_error+drift,phase_step);
                            };
                            const auto continued_long=inputs.now_us+inputs.tail_us;
                            const auto continued_peer=continued_long+inputs.peer_service_us;
                            const auto inserted_peer=inputs.now_us+inputs.peer_service_us;
                            const auto inserted_long=inserted_peer+inputs.resumed_tail_us;
                            const auto peer_p=crosses(peer,inserted_peer,continued_peer);
                            const auto long_p=crosses(w,continued_long,inserted_long);
                            // Reject if another known ready job can change the queue ahead of this pair.
                            // After the peer, force rejoin with the admitted calendar, including its successors.
                            bool other_ready=false;
                            for (const auto* r:ready) if (r && r!=&peer) other_ready=true;
                            const auto lookahead=[&](const Work& item) {
                                unsigned n=0;
                                const auto& lane=per_plane[item.owner];
                                for (unsigned i=item.lane_index+1;i<lane.size() && n<2;++i) {
                                    const auto& future=jobs[lane[i]];
                                    if (!future.active || future.frequency_extra || future.recovery_extra) continue;
                                    if (ends[lane[i]]>=relative(future.release)/1000+freshness/1000-6000) return false;
                                    ++n;
                                }
                                return n==2;
                            };
                            const auto suffix=decision.insertion_fits && !other_ready && lookahead(w) && lookahead(peer);
                            const auto pick=segment::phase_yield(decision.new_during_prefix,decision.continuation_fits,
                                decision.insertion_fits,suffix,peer_p,long_p,phase_short_loss,phase_long_loss,
                                phase_resolution,phase_physical && w.input.adopted && peer.input.adopted);
                            allow=pick.insert;
                            auto& log=w.log["segment_yield_check"];
                            log["phase"]={{"short_cross_probability",peer_p},{"long_cross_probability",long_p},
                                {"gain",pick.gain},{"protected_suffix",suffix},{"other_ready",other_ready},
                                {"calibrated_loss",phase_physical},{"selected",allow}};
                        }
                        if (allow && spent+w.cost+peer.cost<=budget) {
                            yielded=&peer;
                            ready[peer.owner]=nullptr;
                            peer.dispatched=true;
                            busy_until=relative(at)/1000+peer.service+split->resumed;
                        }
                    } else if (base19) {
                        w.log["segment_yield_check"]={{"peer",peer.tag},{"boundary_ns",relative(at)},
                            {"new_during_prefix",false},{"continue_fits",false},{"insert_fits",false},
                            {"benefit_us",0.},{"not_ready_or_stale",true}};
                    }
                    lock.unlock();
                }
                if (yielded) {
                    yielded->log["dispatch_ns"]=relative(now());
                    yielded->log["segment_peer_of"]=w.tag;
                    infer_whole(*yielded);
                    lock.lock();
                    live_api+=yielded->log.value("dpu_run_us",Ns(0))-yielded->cost;
                    yielded->computed=true;
                    cv.notify_all();
                    lock.unlock();
                }
                if (result==segment::Status::ok) {
                    if (now()+delivery_ns+(yielded?split->resumed:split->tail)*1000>=w.cutoff) {
                        activation.cancel(key);
                        result=segment::Status::expired;
                    } else result=attempt_segment([&]{return split->engine->finish(key,activation,codes,values,tail);},tail);
                }
                w.log["dpu_done_ns"]=relative(now());
                const auto log_part=[&](const segment::Time& t){
                    return Json{{"begin_ns",t.begin ? relative(t.begin) : 0},
                        {"api_start_ns",t.api_begin ? relative(t.api_begin) : 0},
                        {"api_end_ns",t.api_end ? relative(t.api_end) : 0},
                        {"end_ns",t.end ? relative(t.end) : 0}};
                };
                const Ns use=(front.api_end-front.api_begin+tail.api_end-tail.api_begin)/1000;
                spent+=use;
                w.log["inferred_model"]=w.model;
                w.log["dpu_run_us"]=use;
                w.log["dpu_segments"]=Json::array({log_part(front),log_part(tail)});
                w.log["segment_cut"]=key.cut;
                w.log["segment_code"]=int(result);
                w.log["segment_peer"]=yielded ? yielded->tag : 0;
                if (result==segment::Status::ok) std::copy(values.begin(),values.end(),w.output.begin());
                else w.log["status"]="inference_rejected";
            }
#endif
            if (!segmented) infer_whole(w);
            lock.lock();
            if (next2_trial) {next2_busy_start=0; ++next2_revision;}
            if (time_joint) live_api+=w.log.value("dpu_run_us",Ns(0))-w.cost;
            if (recovery_enabled && w.log.count("dpu_start_ns")) {
                const auto start=w.log["dpu_start_ns"].get<Ns>()+origin;
                if (last_service_start && w.ready<=actual_busy_until && start-last_service_start<8*ms) {
                    const int step=int((start-last_service_start)/1000);
                    busy_service_us=busy_service_us ? (7*busy_service_us+step)/8 : step;
                }
                last_service_start=start;
                actual_busy_until=w.log["dpu_done_ns"].get<Ns>()+origin;
            }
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
    Json output={{"clock_consistent",consistent},{"clock_offset_ns",{clock.low,clock.high}},{"trial_id",trial_id},
        {"server_origin_ns",clock.server_cutoff(origin)},{"dpu_us",spent},{"requests",rows},
        {"dpu",dpu.identity()},{"pipeline",true},{"ready_policy",policy},{"joint_dispatch",dispatch_mode}};
    if (wire_span!=8192) output["trial_command_span"]=wire_span;
    if (fleet60) {
        output["fleet60_study"]=true;
        output["fleet60_best_effort"]=best_effort;
        output["budget_us"]=budget;
    }
    if (fleet48_trial) { output["fleet48_mode"]=fleet48; output["budget_us"]=budget; }
    if (continuity_trial) {
        auto events=Json::array();
        for (const auto& e:continuity_events)
            events.push_back(Json::array({e.time,e.lock_ns,e.search_ns,e.head,e.edf,e.selected,e.critical,
                e.displaced,e.reason,e.boundary,e.offset,e.count}));
        output["continuity"]=Json{{"mode",continuity_mode},{"events",std::move(events)},
                                 {"visible_tags",std::move(continuity_tags)}};
    }
    if (next2_trial) {
        auto events=Json::array();
        for (const auto& e:next2_events) {
            const auto& r=e.result;
            events.push_back(Json::array({e.at,e.available,e.cpu,e.lock_ns,e.tag,e.kind,e.version,e.count,e.revision,
                r.reason,r.donor,r.b1,r.b2,r.affected,r.debt,r.witness,r.slack,
                r.first_due ? relative(r.first_due) : 0,r.second_due ? relative(r.second_due) : 0,
                r.first_finish ? relative(r.first_finish) : 0,r.second_finish ? relative(r.second_finish) : 0,
                r.second_after_miss,r.lane_mask,e.edf,e.primary_donor,e.committed}));
        }
        output["continuity"]["next2"]=std::move(events);
        output["continuity"]["profile"]=next2_settings;
    }
    return output;
}
