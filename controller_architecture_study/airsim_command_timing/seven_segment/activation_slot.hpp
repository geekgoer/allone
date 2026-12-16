#pragma once

#include <array>
#include <cstdint>
#include <tuple>

namespace segment {
using Ns = std::uint64_t;
using Activation = std::array<std::int8_t, 1024>;

struct Key {
    std::uint64_t trial, drone, task, sample_version, command_version;
    Ns sample_time, deadline;
    int model, cut;

    auto fields() const {
        return std::tie(trial, drone, task, sample_version, command_version,
                        sample_time, deadline, model, cut);
    }
    bool operator==(const Key& other) const { return fields() == other.fields(); }
};

enum class Status { ok, occupied, missing, mismatch, expired, input_range };

class ActivationSlot {
public:
    bool occupied() const { return occupied_; }
    Status save(const Key& key, Ns now, const Activation& bytes) {
        if (occupied_) return Status::occupied;
        if (now < key.sample_time || now > key.deadline) return Status::expired;
        owner_ = key;
        bytes_ = bytes;
        occupied_ = true;
        return Status::ok;
    }
    Status take(const Key& key, Ns now, Activation& bytes) {
        if (!occupied_) return Status::missing;
        if (!(key == owner_)) return Status::mismatch;
        const auto status = now > key.deadline || now < key.sample_time ? Status::expired : Status::ok;
        if (status == Status::ok) bytes = bytes_;
        clear();
        return status;
    }
    bool cancel(const Key& key) {
        if (!occupied_ || !(key == owner_)) return false;
        clear();
        return true;
    }

private:
    void clear() {
        occupied_ = false;
        owner_ = {};
        bytes_.fill(0);
    }
    bool occupied_ = false;
    Key owner_{};
    Activation bytes_{};
};
} // namespace segment
