// Offline device replay on real DNNDK, using fixed input-visible offsets.
void constrained_device(const std::string& dir, const std::string& file) {
    psdpu::LocalDpu dpu("");
    const auto identity=dpu.identity();
    require(identity.at("wire_tag_hex")==resident_wire_tag,"wrong constrained replay model release");
    for (const auto& model:identity.at("models")) {
        std::ifstream warm(dir+"/"+model.at("model").get<std::string>()+".txt");
        for (int n=0;n<32;++n) {
            psdpu::Input raw;
            for (auto& x:raw) require(bool(warm>>x),"invalid warm-up vector");
            require(dpu.infer(model.at("id"),raw).status==0,"warm-up inference failed");
        }
    }
    std::ifstream source(file);
    Json spec;
    source>>spec;
    using Clock=std::chrono::steady_clock;
    using Micros=std::chrono::microseconds;
    struct Request {
        int tag, model;
        long long ready,due;
        psdpu::Input x;
    };
    std::vector<psdpu::Input> vectors;
    for (const auto& v:spec.at("inputs")) {
        const auto a=v.get<std::vector<float>>();
        psdpu::Input x;
        require(a.size()==x.size(),"RAW237 size mismatch");
        std::copy(a.begin(),a.end(),x.begin());
        vectors.push_back(x);
    }
    std::cout<<Json{{"identity",identity},{"cases",spec.at("cases").size()}}.dump()<<std::endl;
    for (const auto& row:spec.at("cases")) {
        std::vector<Request> pending;
        for (const auto& j:row.at("jobs")) {
            const auto i=j.at("index").get<std::size_t>();
            const bool seen=i<vectors.size();
            require(seen,"input row outside table");
            pending.push_back({j.at("tag"),j.at("model"),j.at("ready_us"),j.at("due_us"),vectors[i]});
        }
        std::sort(pending.begin(),pending.end(),[](const Request& a,const Request& b){
            return std::tie(a.ready,a.tag)<std::tie(b.ready,b.tag);
        });
        const auto by_due=[](const Request* a,const Request* b) {
            return std::tie(a->due,a->ready,a->tag)>std::tie(b->due,b->ready,b->tag);
        };
        decltype(pending)::size_type i=0;
        std::vector<const Request*> ready;
        std::vector<Json> logs;
        ready.reserve(pending.size());
        logs.reserve(pending.size());
        const auto epoch=Clock::now()+Micros(5000);
        auto tick=[&](){return std::chrono::duration_cast<Micros>(Clock::now()-epoch).count();};
        while (i<pending.size() || !ready.empty()) {
            if (ready.empty() && tick()<pending[i].ready) {
                const auto target=epoch+Micros(pending[i].ready);
                if (tick()+400<pending[i].ready) std::this_thread::sleep_until(target-Micros(300));
                while (Clock::now()<target) {}
            }
            const auto seen=tick();
            while (i<pending.size() && pending[i].ready<=seen) {
                ready.push_back(&pending[i++]);
                std::push_heap(ready.begin(),ready.end(),by_due);
            }
            std::pop_heap(ready.begin(),ready.end(),by_due);
            const auto j=ready.back();
            ready.pop_back();
            const auto start=tick();
            const auto y=dpu.infer(j->model,j->x);
            const auto end=tick();
            logs.push_back({{"tag",j->tag},{"model",j->model},{"ready_us",j->ready},{"due_us",j->due},
                {"start_us",start},{"end_us",end},{"api_us",y.run_end_us-y.run_start_us},
                {"service_us",y.end_us-y.start_us},{"status",y.status},{"device_slack_us",j->due-end},
                {"output",y.output}});
        }
        std::cout<<Json{{"key",row.at("key")},{"action",row.at("action")},{"repeat",row.at("repeat")},
            {"requests",logs}}.dump()<<std::endl;
    }
}
