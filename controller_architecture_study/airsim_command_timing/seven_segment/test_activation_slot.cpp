#include "activation_slot.hpp"

#include <cassert>
#include <iostream>
#include <random>

int main() {
    using namespace segment;
    std::mt19937_64 random(20261216);
    for (int i = 0; i < 15000; ++i) {
        Key owner{random(), 25, random(), random(), random(), 720, 1800, 22, 4};
        ActivationSlot slot;
        Activation first{}, second{}, received{};
        for (auto& value : first) value = static_cast<std::int8_t>(int(random() % 256) - 128);
        second.fill(17);
        received.fill(55);
        const Activation sentinel = received;
        assert(slot.take(owner, 721, received) == Status::missing);
        assert(slot.save(owner, 719, first) == Status::expired);
        assert(!slot.occupied());
        assert(slot.save(owner, 720, first) == Status::ok);
        for (int field = 0; field < 9; ++field) {
            Key wrong = owner;
            switch (field) {
                case 0: ++wrong.trial; break;
                case 1: ++wrong.drone; break;
                case 2: ++wrong.task; break;
                case 3: ++wrong.sample_version; break;
                case 4: ++wrong.command_version; break;
                case 5: ++wrong.sample_time; break;
                case 6: ++wrong.deadline; break;
                case 7: wrong.model = 16; break;
                case 8: ++wrong.cut; break;
            }
            assert(slot.save(wrong, 800, second) == Status::occupied);
            assert(slot.take(wrong, 1801, received) == Status::mismatch);
            assert(!slot.cancel(wrong));
            assert(received == sentinel);
        }
        if (i % 3 == 0) {
            assert(slot.take(owner, 1800, received) == Status::ok);
            assert(received == first);
        } else if (i % 3 == 1) {
            assert(slot.take(owner, 1801, received) == Status::expired);
            assert(received == sentinel);
        } else {
            assert(slot.cancel(owner));
        }
        assert(!slot.occupied());
        assert(slot.take(owner, 800, received) == Status::missing);
        Key next = owner;
        ++next.task;
        assert(slot.save(next, 900, second) == Status::ok);
        assert(slot.take(owner, 900, received) == Status::mismatch);
        assert(slot.take(next, 900, received) == Status::ok);
        assert(received == second);
    }
    std::cout << "ACTIVATION_SLOT_PASS cases=15000 identity_fields=9\n";
}
