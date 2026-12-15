// A single resident DNNDK worker. Requests and ready times are frozen offline.
#include "local_dpu.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Us = std::chrono::microseconds;

int main(int argc, char** argv) {
    try {
        if (argc!=3 && (argc!=4 || std::string(argv[3])!="--buffered"))
            throw std::runtime_error("usage: capacity_replay INPUTS JOBS [--buffered]");
        const bool buffered=argc==4;
        std::ifstream vectors_file(argv[1], std::ios::binary), jobs_file(argv[2]);
        unsigned vector_count;
        if (!(vectors_file.read(reinterpret_cast<char*>(&vector_count), sizeof(vector_count))) || vector_count > 10000)
            throw std::runtime_error("invalid RAW237 header");
        std::vector<psdpu::Input> vectors(vector_count);
        for (auto& vector : vectors)
            if (!vectors_file.read(reinterpret_cast<char*>(vector.data()), sizeof(float)*vector.size()))
                throw std::runtime_error("missing RAW237 vector");
        Json plan;
        jobs_file >> plan;
        psdpu::LocalDpu engine("");
        const auto& jobs = plan.at("jobs");
        const bool record_output=plan.value("record_output",false);
        for (auto i=0; i<100; ++i) {
            const auto& job = jobs.at(i % jobs.size());
            engine.infer(job.at("model"), vectors.at(job.at("input")));
        }
        std::cout << Json{{"metadata", engine.identity()}, {"clock", "steady_clock_relative_us"}, {"buffered",buffered}}.dump() << '\n';
        struct Record {
            long id,begin,end,api_start,api_end;
            decltype(engine.infer(1,vectors.at(0))) response;
            bool expired;
            int model=0;
        };
        std::vector<Record> buffer;
        if (buffered) buffer.reserve(jobs.size());
        const auto print=[record_output](const Record& x) {
            if (x.expired) {
                std::cout << Json{{"id",x.id},{"begin_us",x.begin},{"end_us",x.begin},{"outcome","expired_before_service"}}.dump() << '\n';
                return;
            }
            const auto& raw=x.response;
            Json row={{"id",x.id},{"begin_us",x.begin},{"end_us",x.end},
                {"api_end_us",x.api_end},{"api_start_us",x.api_start},
                {"native_api_start_us",raw.run_start_us},{"native_api_end_us",raw.run_end_us},
                {"service_us",raw.end_us-raw.start_us},{"prep_us",raw.prep_end_us-raw.start_us},{"status",raw.status},
                {"outcome",raw.status ? "input_or_inference_rejected" : "completed"}};
            if (record_output) {
                row["model"]=x.model;
                row["output"]=raw.output;
                row["runner_switch"]=raw.switched;
            }
            std::cout << row.dump() << '\n';
        };
        const auto start = Clock::now()+Us(20000);
        const auto time = [&] { return std::chrono::duration_cast<Us>(Clock::now()-start).count(); };
        const bool edf=plan.value("edf",false);
        const auto key=[&](std::size_t i) {
            const auto& j=jobs.at(i);
            return std::make_tuple(j.at("release_us").get<long>(),j.value("priority",0),
                                   j.at("ready_us").get<long>(),i);
        };
        const auto later=[&](std::size_t a,std::size_t b) {return key(a)>key(b);};
        std::priority_queue<std::size_t,std::vector<std::size_t>,decltype(later)> queue(later);
        for (std::size_t next=0;next<jobs.size() || !queue.empty();) {
            std::size_t id;
            if (!edf) {
                id=next++;
                std::this_thread::sleep_until(start+Us(jobs.at(id).at("ready_us").get<long>()));
            } else {
                if (queue.empty())
                    std::this_thread::sleep_until(start+Us(jobs.at(next).at("ready_us").get<long>()));
                const auto ready_until=time();
                while(next<jobs.size() && jobs.at(next).at("ready_us").get<long>()<=ready_until)
                    queue.push(next++);
                if (queue.empty()) continue;
                id=queue.top(); queue.pop();
            }
            const auto& job=jobs.at(id);
            const auto begin = time();
            if (begin >= job.at("release_us").get<long>()+55000) {
                const Record row{job.at("id"),begin,begin,0,0,{},true};
                if (buffered) buffer.push_back(row); else print(row);
                continue;
            }
            const int model=job.at("model");
            const auto raw = engine.infer(model,vectors.at(job.at("input")));
            const auto end = time();
            const auto run = raw.run_end_us-raw.run_start_us;
            const auto post = raw.end_us-raw.run_end_us;
            const auto api_end = raw.run_end_us ? std::min(end, end-static_cast<long>(post)) : end;
            const Record row{job.at("id"),begin,end,api_end-static_cast<long>(run),api_end,raw,false,model};
            if (buffered) buffer.push_back(row); else print(row);
        }
        for (const auto& row:buffer) print(row);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
