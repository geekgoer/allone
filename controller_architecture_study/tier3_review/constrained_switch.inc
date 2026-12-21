// Private live technical probe. Never installed in the production pipeline.
            if (const auto probe=continuity.value("constrained_technical",Json::object());
                !probe.empty() && w.release-origin==probe.at("release_ns").get<Ns>()) {
                const auto began=now();
                const auto mode=probe.at("mode").get<std::string>();
                const auto& model=costs.at("26");
                const auto service=model.at("service_us").get<int>()+80;
                const auto api=model.at("api_us").get<int>();
                const auto projected=began+service*1000+delivery_ns;
                std::array<Ns,2> locks{};
                unsigned found=0;
                bool held_mid=false;
                // There is only one vehicle and all due dates are ordered in this probe.
                for (std::size_t idx=w.tag;idx<jobs.size() && idx<w.tag+7 && found<2;++idx) {
                    const auto& later=jobs[idx];
                    if (later.release==w.release+53*ms && later.active) held_mid=true;
                    if (!later.active || jobs[idx].log.value("study_role",std::string())!="base") continue;
                    require(later.owner==w.owner,"technical successor must be on same vehicle");
                    const Ns in=later.release+24*ms;
                    locks[found++]=later.release+36*ms-(std::max(in,projected)+later.service*1000+delivery_ns);
                }
                const bool token_matches=w.input.id!=0 && mode!="stale";
                const bool good=mode=="allow" && token_matches && found==2 && !held_mid && w.model==25
                    && projected<std::min(w.cutoff,w.release+106*ms) && locks[0]>0 && locks[1]>0
                    && spent+api<=budget;
                if (good) {
                    w.model=26;
                    w.cost=api;
                    w.service=service;
                }
                w.log["constrained_technical"]={{"mode",mode},{"state_version",w.input.id},{"at_ns",relative(began)},
                    {"selection_done_ns",relative(now())},{"first_margin_ns",locks[0]},{"second_margin_ns",locks[1]},
                    {"mid_already_reserved",held_mid},{"matching_version",token_matches},{"committed",good}};
            }
