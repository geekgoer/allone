// Private step experiment: one RAW237 at a time. Standard output is JSONL.
void complement_stream(const std::string& directory) {
    psdpu::LocalDpu dpu("");
    const auto identity=dpu.identity();
    require(identity.at("wire_tag_hex")==resident_wire_tag,"wrong resident model release");
    for (const auto& model:identity.at("models")) {
        std::ifstream warm(directory+"/"+model.at("model").get<std::string>()+".txt");
        for (int n=0;n<32;++n) {
            psdpu::Input raw;
            for (auto& x:raw) require(bool(warm>>x),"invalid step warm-up vector");
            require(dpu.infer(model.at("id"),raw).status==0,"step warm-up failed");
        }
    }
    std::cout<<Json{{"ready",true},{"identity",identity}}.dump()<<std::endl;
    std::string line;
    while (std::getline(std::cin,line)) {
        const auto request=Json::parse(line);
        const auto model=request.at("model").get<int>();
        const auto input=request.at("raw").get<std::vector<float>>();
        psdpu::Input raw;
        require(input.size()==raw.size(),"wrong RAW237 dimension");
        std::copy(input.begin(),input.end(),raw.begin());
        for (const auto x:raw) require(std::isfinite(x),"nonfinite RAW237");
        const auto y=dpu.infer(model,raw);
        std::cout<<Json{{"id",request.at("id")},{"model",model},{"status",y.status},{"output",y.output},
            {"ps_start_us",y.start_us},{"dpu_start_us",y.run_start_us},{"dpu_end_us",y.run_end_us},
            {"ps_end_us",y.end_us},{"api_us",y.run_end_us-y.run_start_us}}.dump()<<std::endl;
    }
}
