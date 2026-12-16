// The whole-model reference is the unmodified frozen handoff runtime.
#define main frozen_pool_runner_main
#include "pool237_runner.cc"
#undef main
#include <limits>
#include <memory>
#include <thread>

#include "split_dpu.hpp"
#include "yield_policy.hpp"
using segment::ActivationSlot;
using segment::Codes;
using segment::Key;
using segment::Physical;
using segment::SplitDpu;
using segment::Status;
using segment::Time;
using segment::now_ns;
using segment::CutSpec;
#include "cut_specs.inc"

namespace {
struct Reference {
    Codes codes{};
    Physical values{};
};
using RefKey = std::pair<int, std::int64_t>;

struct InputRow {
    std::int64_t id;
    Input raw;
};
struct Row {
    int model=0, cut=0, peer_model=0;
    std::int64_t id=0, peer_id=0;
    const char* method="";
    Reference visible{}, peer{};
    Time front{}, tail{}, insert{};
    unsigned status=0;
    bool match_whole=false, match_frozen=false, peer_match=true;
};

Reference reference(const Result& r) { return {r.q, r.y}; }

bool matches(const Reference& a, const Reference& b, float tolerance) {
    if (a.codes != b.codes) return false;
    for (std::size_t i=0; i<a.values.size(); ++i)
        if (!(std::abs(a.values[i] - b.values[i]) <= tolerance)) return false;
    return true;
}

std::vector<InputRow> load_inputs(const char* path) {
    std::ifstream stream(path);
    segment::require(bool(stream), "missing RAW input file");
    std::vector<InputRow> rows;
    std::int64_t id;
    while (stream >> id) {
        Input raw;
        for (float& value : raw)
            segment::require(bool(stream >> value) && std::isfinite(value), "bad RAW237 row");
        rows.push_back({id, raw});
    }
    segment::require(stream.eof() && !rows.empty(), "bad RAW input file");
    return rows;
}

std::map<RefKey, Reference> load_expected(const std::string& path) {
    std::map<RefKey, Reference> expected;
    if (path == "-") return expected;
    std::ifstream stream(path);
    segment::require(bool(stream), "missing expected output");
    int model;
    std::int64_t id;
    while (stream >> model >> id) {
        Reference ref;
        for (auto& code : ref.codes) {
            int value;
            segment::require(bool(stream >> value) && value >= -128 && value <= 127, "bad expected code");
            code = static_cast<std::int8_t>(value);
        }
        for (float& value : ref.values)
            segment::require(bool(stream >> value) && std::isfinite(value), "bad expected float");
        segment::require(expected.emplace(RefKey{model, id}, ref).second, "duplicate expected row");
    }
    segment::require(stream.eof() && !expected.empty(), "empty expected file");
    return expected;
}

Key key(const CutSpec& spec, std::size_t index, int drone=25) {
    return {20261216001ULL, static_cast<std::uint64_t>(drone), index+1, index+1, index+1,
            now_ns(), std::numeric_limits<segment::Ns>::max(), spec.model, spec.cut};
}

Time whole_time(const Result& r, segment::Ns start, segment::Ns end) {
    return {start, r.set_start * 1000, r.run_start * 1000, r.run_end * 1000,
            r.get_end * 1000, end};
}

Result run_whole(Pool& pool, int model, const Input& raw, Time& time) {
    const auto start = now_ns();
    auto r = pool.infer(pool.find(static_cast<std::uint32_t>(model)), raw);
    time = whole_time(r, start, now_ns());
    return r;
}

void reject_tests(SplitDpu& split, Pool& pool, const Input& valid) {
    const auto& spec = split.spec();
    auto owner = key(spec, 0);
    ActivationSlot slot;
    Time timing;
    Input bad = valid;
    bad[0] = std::numeric_limits<float>::infinity();
    Codes codes{{42,42,42,42}};
    Physical physical{{1,2,3,4}};
    const Reference original{codes, physical};
    auto check = [&](Status status, Status wanted) {
        segment::require(status == wanted, "wrong rejection status");
        segment::require(matches({codes,physical}, original, 0), "rejection changed caller output");
        segment::require(timing.api_begin == 0, "rejection dispatched a kernel");
    };
    segment::require(run_whole(pool, spec.model, bad, timing).status == 3, "whole input bound");
    check(split.start(owner, bad, slot, timing), Status::input_range);
    bad[0] = 100000.f;
    check(split.start(owner, bad, slot, timing), Status::input_range);
    check(split.finish(owner, slot, codes, physical, timing), Status::missing);
    auto wrong = owner;
    ++wrong.cut;
    check(split.start(wrong, valid, slot, timing), Status::mismatch);
    segment::require(split.start(owner, valid, slot, timing) == Status::ok, "front for rejection test");
    for (int field = 0; field < 7; ++field) {
        wrong = owner;
        switch (field) {
            case 0: ++wrong.trial; break;
            case 1: ++wrong.drone; break;
            case 2: ++wrong.task; break;
            case 3: ++wrong.sample_version; break;
            case 4: ++wrong.command_version; break;
            case 5: ++wrong.model; break;
            case 6: ++wrong.cut; break;
        }
        check(split.finish(wrong, slot, codes, physical, timing), Status::mismatch);
    }
    check(split.start(owner, valid, slot, timing), Status::occupied);
    segment::require(slot.cancel(owner), "cancel matching active token");
    check(split.finish(owner, slot, codes, physical, timing), Status::missing);
    owner.sample_time = owner.deadline = 1;
    segment::require(slot.save(owner, 1, {}) == Status::ok, "seed expired diagnostic activation");
    check(split.finish(owner, slot, codes, physical, timing), Status::expired);
    check(split.finish(owner, slot, codes, physical, timing), Status::missing);
    check(split.start(owner, valid, slot, timing), Status::expired);
    std::cerr << "REJECT_PASS model=" << spec.model << " cut=" << spec.cut
              << " input_range=2 bad_identity=8 occupied=1 missing=3 expired=2 cancel=1\n";
}

Row run_split(SplitDpu& split, Pool& pool, const InputRow& input, const InputRow& peer,
              std::size_t index, const char* method, int peer_model,
              const Reference& whole, const Reference& expected, bool have_frozen,
              const Reference& peer_whole) {
    const auto& spec = split.spec();
    const auto owner = key(spec, index);
    Row row;
    row.model=spec.model; row.cut=spec.cut; row.id=input.id; row.method=method;
    ActivationSlot slot;
    auto status = split.start(owner, input.raw, slot, row.front);
    if (status == Status::ok && peer_model) {
        row.peer_id=peer.id; row.peer_model=peer_model;
        const auto inserted = run_whole(pool, peer_model, peer.raw, row.insert);
        row.peer = reference(inserted);
        row.peer_match = !inserted.status && matches(row.peer, peer_whole, 0);
    }
    if (status == Status::ok)
        status = split.finish(owner, slot, row.visible.codes, row.visible.values, row.tail);
    row.status = static_cast<unsigned>(status);
    row.match_whole = status == Status::ok && matches(row.visible, whole, 0);
    row.match_frozen = status == Status::ok && (!have_frozen || matches(row.visible, expected, 1e-4f));
    return row;
}

bool test_overlap(SplitDpu& split, Pool& pool, const InputRow& first, const InputRow& second,
                  unsigned index, std::vector<Row>& rows) {
    const auto& spec = split.spec();
    Time ignored;
    const auto a = run_whole(pool, spec.model, first.raw, ignored);
    const auto b = run_whole(pool, spec.model, second.raw, ignored);
    const auto akey = key(spec, 2 * index, 25);
    const auto bkey = key(spec, 2 * index + 1, 26);
    ActivationSlot a_slot, b_slot;
    Row ar, br;
    ar.model=br.model=spec.model; ar.cut=br.cut=spec.cut;
    ar.method="two_slots_A"; br.method="two_slots_B";
    ar.id=first.id; br.id=second.id; ar.peer_id=second.id; br.peer_id=first.id;
    ar.peer_model=br.peer_model=spec.model;
    auto a_status = split.start(akey, first.raw, a_slot, ar.front);
    auto b_status = split.start(bkey, second.raw, b_slot, br.front);
    if (a_status == Status::ok)
        a_status = split.finish(akey, a_slot, ar.visible.codes, ar.visible.values, ar.tail);
    if (b_status == Status::ok)
        b_status = split.finish(bkey, b_slot, br.visible.codes, br.visible.values, br.tail);
    ar.status = static_cast<unsigned>(a_status);
    br.status = static_cast<unsigned>(b_status);
    ar.match_frozen = ar.match_whole = !ar.status && !a.status && matches(ar.visible, reference(a), 0);
    br.match_frozen = br.match_whole = !br.status && !b.status && matches(br.visible, reference(b), 0);
    rows.push_back(ar);
    rows.push_back(br);
    return !a.status && !b.status && a.q != b.q;
}

void write_rows(const std::string& path, const std::vector<Row>& rows) {
    std::ofstream out(path);
    out << std::setprecision(9);
    out << "model,cut,row_id,method,peer_model,peer_id,status,match_whole,match_frozen,peer_match";
    for (const char* prefix : {"front","tail","peer"})
        for (const char* field : {"begin","set_begin","api_begin","api_end","get_end","end"})
            out << ',' << prefix << '_' << field << "_ns";
    for (const char* prefix : {"","peer_"}) {
        for (int i=0; i<4; ++i) out << ',' << prefix << 'q' << i;
        for (int i=0; i<4; ++i) out << ',' << prefix << 'u' << i;
    }
    out << '\n';
    for (const Row& row : rows) {
        out << row.model << ',' << row.cut << ',' << row.id << ',' << row.method << ','
            << row.peer_model << ',' << row.peer_id << ',' << row.status << ',' << row.match_whole
            << ',' << row.match_frozen << ',' << row.peer_match;
        for (const Time& t : {row.front,row.tail,row.insert})
            out << ',' << t.begin << ',' << t.set_begin << ',' << t.api_begin << ',' << t.api_end
                << ',' << t.get_end << ',' << t.end;
        for (auto code : row.visible.codes) out << ',' << (row.status ? std::string{} : std::to_string(int(code)));
        for (auto value : row.visible.values) { out << ','; if (!row.status) out << value; }
        const std::string method = row.method;
        const bool have_peer = method == "insert19" || method == "insert_same";
        for (auto code : row.peer.codes) { out << ','; if (have_peer) out << int(code); }
        for (auto value : row.peer.values) { out << ','; if (have_peer) out << value; }
        out << '\n';
    }
    out.close();
    segment::require(bool(out), "cannot write CSV");
}
#include "pair_replay.hpp"
}

int main(int argc, char** argv) {
    try {
        segment::require(argc == 5 || argc == 7,
            "usage: segment_probe golden|validation|development RAW EXPECTED_OR_DASH OUT [MODEL CUT]");
        Args args;
        args.mode = argv[1];
        if (args.mode=="replay") return replay_pairs(argv[2],argv[3],argv[4]);
        args.out = argv[4];
        const bool golden = args.mode == "golden";
        const bool validation = args.mode == "validation";
        const bool development = args.mode == "development";
        segment::require(golden || validation || development, "unknown measurement mode");
        segment::require(!std::ifstream(args.out + ".csv").good(), "output already exists");
        const auto input = load_inputs(argv[2]);
        const auto expected = load_expected(argv[3]);
        segment::require(development ? expected.empty() : !expected.empty(), "wrong reference mode");
        footprint(args, nullptr, "before_load");
        Pool pool(args);
        footprint(args, &pool, "whole_loaded");
        std::vector<std::unique_ptr<SplitDpu>> cuts;
        int load_failures = 0;
        for (const auto& spec : kCuts) {
            if (argc == 7 && (spec.model != std::stoi(argv[5]) || spec.cut != std::stoi(argv[6]))) continue;
            try {
                cuts.emplace_back(new SplitDpu(spec));
            } catch (const std::exception& error) {
                ++load_failures;
                std::cerr << "SEG_LOAD_FAIL " << spec.model << '/' << spec.cut << ' ' << error.what() << '\n';
            }
        }
        segment::require(!cuts.empty(), "no usable resident cuts");
        footprint(args, &pool, "segments_loaded");
        std::vector<Row> rows;
        rows.reserve(input.size() * cuts.size() * (development ? 5 : 3));
        for (auto& ptr : cuts) {
            auto& split = *ptr;
            const auto& spec = split.spec();
            if (golden) reject_tests(split, pool, input.front().raw);
            for (std::size_t i=0; i<20; ++i) {
                Time unused;
                const auto& sample = input.at(i % input.size());
                const auto r = run_whole(pool, spec.model, sample.raw, unused);
                auto warm = run_split(split, pool, sample, sample, i, "warmup", 0,
                                      reference(r), {}, false, {});
                segment::require(!r.status && !warm.status, "warmup inference failed");
            }
            std::size_t counted = 0, distinct_overlap = 0;
            for (std::size_t i=0; i<input.size(); ++i) {
                const auto& sample = input[i];
                const auto it = expected.find({spec.model,sample.id});
                if (!development && it == expected.end()) continue;
                ++counted;
                const auto& peer = input[(i+1) % input.size()];
                const auto want = development ? Reference{} : it->second;
                Row whole;
                whole.model=spec.model; whole.cut=spec.cut; whole.method="whole"; whole.id=sample.id;
                const auto r = run_whole(pool, spec.model, sample.raw, whole.front);
                whole.status = unsigned(r.status);
                if (!r.status) whole.visible = reference(r);
                whole.match_whole = !r.status;
                whole.match_frozen = !r.status && (development || matches(whole.visible,want,1e-4f));
                rows.push_back(whole);
                rows.push_back(run_split(split,pool,sample,peer,i,"split",0,whole.visible,want,!development,{}));
                if (!validation) {
                    Time unused;
                    const auto peer19 = run_whole(pool,19,peer.raw,unused);
                    const auto peer_same = run_whole(pool,spec.model,peer.raw,unused);
                    segment::require(!peer19.status && !peer_same.status, "peer lookup failed");
                    rows.push_back(run_split(split,pool,sample,peer,i,"insert19",19,
                        whole.visible,want,!development,reference(peer19)));
                    rows.push_back(run_split(split,pool,sample,peer,i,"insert_same",spec.model,
                        whole.visible,want,!development,reference(peer_same)));
                    if (golden) distinct_overlap += test_overlap(split,pool,sample,peer,i,rows);
                }
            }
            const std::size_t wanted = golden ? 32 : validation ? 9600 : input.size();
            segment::require(counted == wanted, "unexpected coverage");
            if (golden) segment::require(distinct_overlap > 0, "same-kernel overlap had no distinct outputs");
            std::cerr << "COVERAGE model=" << spec.model << " cut=" << spec.cut << " inputs=" << counted
                      << " distinct_two_slots=" << distinct_overlap << '\n';
        }
        footprint(args, &pool, "finished");
        write_rows(args.out + ".csv", rows);
        std::size_t failures = 0;
        for (const auto& row : rows)
            failures += row.status || !row.match_whole || !row.match_frozen || !row.peer_match;
        std::cout << "SEG_SUMMARY phase=" << args.mode << " cuts=" << cuts.size()
                  << " rows=" << rows.size() << " failures=" << failures
                  << " load_failures=" << load_failures << '\n';
        return (failures || load_failures) ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "ERROR " << error.what() << '\n';
        return 2;
    }
}
