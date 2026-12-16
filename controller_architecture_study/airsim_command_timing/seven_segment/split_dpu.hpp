#pragma once

#include <dnndk/dnndk.h>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "activation_slot.hpp"
#include "pool237_config.h"

namespace segment {
using Raw = std::array<float, 237>;
using Codes = std::array<std::int8_t, 4>;
using Physical = std::array<float, 4>;

inline Ns now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Time {
    Ns begin=0, set_begin=0, api_begin=0, api_end=0, get_end=0, end=0;
};

struct CutSpec {
    int model, cut, width, fractional_bits;
    const char *front, *input, *front_out, *tail, *tail_in, *output;
};

inline void require(bool condition, const char* description) {
    if (!condition) throw std::runtime_error(description);
}

// Construct after the caller opens DNNDK, destroy before it closes DNNDK.
class Kernel {
public:
    Kernel(const char* name, const char* input, const char* output,
           int in_size, int out_size, float in_scale, float out_scale)
        : in_(input), out_(output), kernel_(dpuLoadKernel(name)) {
        if (kernel_) task_ = dpuCreateTask(kernel_, T_MODE_NORMAL);
        if (!task_) {
            release();
            throw std::runtime_error(std::string("cannot create ") + name);
        }
        const int actual_in = dpuGetInputTensorSize(task_, in_);
        const int actual_out = dpuGetOutputTensorSize(task_, out_);
        const int in_h = dpuGetInputTensorHeight(task_, in_);
        const int in_w = dpuGetInputTensorWidth(task_, in_);
        const int in_c = dpuGetInputTensorChannel(task_, in_);
        const int out_h = dpuGetOutputTensorHeight(task_, out_);
        const int out_w = dpuGetOutputTensorWidth(task_, out_);
        const int out_c = dpuGetOutputTensorChannel(task_, out_);
        const float actual_in_scale = dpuGetInputTensorScale(task_, in_);
        const float actual_out_scale = dpuGetOutputTensorScale(task_, out_);
        std::cerr << "SEG_KERNEL " << name << " in=" << in_ << ':' << in_h << '*' << in_w << '*' << in_c
                  << " out=" << out_ << ':' << out_h << '*' << out_w << '*' << out_c
                  << " visible_bytes=" << actual_in << '/' << actual_out
                  << " scales=" << actual_in_scale << '/' << actual_out_scale << '\n';
        if (actual_in != in_size || actual_out != out_size || in_c != in_size || out_c != out_size
                || in_h != 1 || in_w != 1 || out_h != 1 || out_w != 1
                || actual_in_scale != in_scale || actual_out_scale != out_scale
                || dpuSetTaskAffinity(task_, 1) != 0 || dpuSetTaskPriority(task_, 0) != 0) {
            release();
            throw std::runtime_error(std::string("tensor contract differs: ") + name);
        }
    }
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;
    ~Kernel() { release(); }

    void apply(float* input, int in_size, std::int8_t* output, int out_size, Time& time) {
        time.set_begin = now_ns();
        require(dpuSetInputTensorInHWCFP32(task_, in_, input, in_size) == 0, "front input FP32 HWC");
        run(output, out_size, time);
    }
    void apply(std::int8_t* input, int in_size, std::int8_t* output, int out_size, Time& time) {
        time.set_begin = now_ns();
        require(dpuSetInputTensorInHWCInt8(task_, in_, input, in_size) == 0, "tail input INT8 HWC");
        run(output, out_size, time);
    }

private:
    void run(std::int8_t* output, int size, Time& time) {
        time.api_begin = now_ns();
        require(dpuRunTask(task_) == 0, "DPU run");
        time.api_end = now_ns();
        require(dpuGetOutputTensorInHWCInt8(task_, out_, output, size) == 0, "DPU output INT8 HWC");
        time.get_end = now_ns();
    }
    void release() {
        if (task_) dpuDestroyTask(task_);
        if (kernel_) dpuDestroyKernel(kernel_);
    }
    const char *in_, *out_;
    DPUKernel* kernel_;
    DPUTask* task_ = nullptr;
};

class SplitDpu {
public:
    explicit SplitDpu(const CutSpec& spec)
        : spec_(spec),
          front_(spec.front, spec.input, spec.front_out, 240, spec.width,
                 16.f, std::ldexp(1.f, -spec.fractional_bits)),
          tail_(spec.tail, spec.tail_in, spec.output, spec.width, 4,
                std::ldexp(1.f, spec.fractional_bits), .0625f) {
        require(spec.width == int(Activation{}.size()), "unexpected activation buffer length");
    }

    const CutSpec& spec() const { return spec_; }

    Status start(const Key& key, const Raw& raw, ActivationSlot& slot, Time& time) {
        time = {};
        time.begin = now_ns();
        if (!matches(key)) return Status::mismatch;
        if (slot.occupied()) return Status::occupied;
        if (time.begin < key.sample_time || time.begin > key.deadline) return Status::expired;
        std::array<float, 240> normalized{};
        for (std::size_t i = 0; i < raw.size(); ++i) {
            normalized[i] = (raw[i] - kXMean[i]) / kXStd[i];
            const float scaled = normalized[i] * 16.f;
            if (!std::isfinite(scaled) || scaled <= -129.f || scaled >= 128.f)
                return Status::input_range;
        }
        Activation bytes;
        front_.apply(normalized.data(), normalized.size(), bytes.data(), bytes.size(), time);
        const auto status = slot.save(key, now_ns(), bytes);
        time.end = now_ns();
        return status;
    }

    Status finish(const Key& key, ActivationSlot& slot, Codes& codes, Physical& values, Time& time) {
        time = {};
        time.begin = now_ns();
        if (!matches(key)) return Status::mismatch;
        Activation bytes;
        const auto status = slot.take(key, time.begin, bytes);
        if (status != Status::ok) return status;
        Codes produced;
        tail_.apply(bytes.data(), bytes.size(), produced.data(), produced.size(), time);
        Physical physical;
        for (std::size_t i = 0; i < physical.size(); ++i) {
            const float normalized = produced[i] * .0625f;
            physical[i] = normalized * kUStd[i] + kUMean[i];
        }
        time.end = now_ns();
        if (time.end > key.deadline) return Status::expired;
        codes = produced;
        values = physical;
        return Status::ok;
    }

private:
    bool matches(const Key& key) const { return key.model == spec_.model && key.cut == spec_.cut; }
    CutSpec spec_;
    Kernel front_, tail_;
};
} // namespace segment
