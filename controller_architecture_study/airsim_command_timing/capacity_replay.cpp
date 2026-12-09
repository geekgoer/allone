// A single resident DNNDK worker. Requests and ready times are frozen offline.
#include "local_dpu.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Us = std::chrono::microseconds;

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: capacity_replay INPUTS JOBS");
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
        for (auto i=0; i<100; ++i) {
            const auto& job = jobs.at(i % jobs.size());
            engine.infer(job.at("model"), vectors.at(job.at("input")));
        }
        std::cout << Json{{"metadata", engine.identity()}, {"clock", "steady_clock_relative_us"}}.dump() << '\n';
        const auto start = Clock::now()+Us(20000);
        const auto time = [&] { return std::chrono::duration_cast<Us>(Clock::now()-start).count(); };
        for (const auto& job : jobs) {
            const long ready = job.at("ready_us");
            std::this_thread::sleep_until(start+Us(ready));
            const auto begin = time();
            if (begin >= job.at("release_us").get<long>()+55000) {
                std::cout << Json{{"id",job.at("id")},{"begin_us",begin},{"end_us",begin},{"outcome","expired_before_service"}}.dump() << '\n';
                continue;
            }
            const auto raw = engine.infer(job.at("model"),vectors.at(job.at("input")));
            const auto end = time();
            const auto run = raw.run_end_us-raw.run_start_us;
            const auto post = raw.end_us-raw.run_end_us;
            const auto api_end = raw.run_end_us ? std::min(end, end-static_cast<long>(post)) : end;
            std::cout << Json{{"id",job.at("id")},{"begin_us",begin},{"end_us",end},
                              {"api_end_us",api_end},{"api_start_us",api_end-static_cast<long>(run)},
                              {"native_api_start_us",raw.run_start_us},{"native_api_end_us",raw.run_end_us},
                              {"service_us",raw.end_us-raw.start_us},
                              {"prep_us",raw.prep_end_us-raw.start_us},{"status",raw.status},
                              {"outcome",raw.status ? "input_or_inference_rejected" : "completed"}}.dump() << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
