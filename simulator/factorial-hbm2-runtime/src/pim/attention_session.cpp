// Standalone study interface with the pinned PIM transactions and resource clock.
#include "study_memory.h"
#include "native_copy.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace {
using paise::ReadyMemory;
using paise::Timing;
using paise::drain;
using paise::require;
using paise::wait_cycles;

struct Session {
    std::shared_ptr<ReadyMemory> mem;
    TensorBackend backend;
    double link_bytes_per_cycle;

    Session(const char* device, const char* system, unsigned channels,
            unsigned capacity_mib, double rate)
        : mem(std::make_shared<ReadyMemory>(device, system, ".", "paise-study", capacity_mib)),
          backend(mem, channels), link_bytes_per_cycle(rate) {
        require(channels == 64 && rate > 0, "Unsupported study geometry or link");
    }
};

thread_local std::string last_error;

template<class F>
int checked(F&& operation) {
    try {
        operation();
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}

std::vector<uint16_t> update_payload(const uint16_t* data, size_t ndata,
                                     const uint16_t* masks, size_t nwords, bool compact) {
    if (!compact) {
        require(ndata == nwords * 16, "Wrong dense update size");
        return std::vector<uint16_t>(data, data + ndata);
    }
    std::vector<uint16_t> dense(nwords * 16, 0);
    size_t at = 0;
    for (size_t word = 0; word < nwords; ++word) {
        for (unsigned lane = 0; lane < 16; ++lane) {
            if (masks[word] & (1u << lane)) {
                require(at < ndata, "Missing compact update lane");
                dense[16 * word + lane] = data[at++];
            }
        }
    }
    require(at == ndata, "Unused compact update values");
    return dense;
}

void report_serial(const Session& s, uint64_t begin, uint64_t* receipt) {
    receipt[0] = s.mem->currentClockCycle - begin;
    const auto& cycles = s.backend.cycles();
    std::copy(cycles.begin(), cycles.end(), receipt + 1);
}
}  // namespace

extern "C" {
unsigned paise_backend_version() { return 3; }
const char* paise_error() { return last_error.c_str(); }

int paise_create(void** out, const char* device, const char* system,
                 unsigned channels, unsigned capacity_mib, double rate) {
    return checked([&] { *out = new Session(device, system, channels, capacity_mib, rate); });
}

void paise_close(void* opaque) { delete static_cast<Session*>(opaque); }

int paise_idle(void* opaque, uint64_t cycles) {
    return checked([&] {
        auto& s = *static_cast<Session*>(opaque);
        require(!s.backend.busy() && !s.mem->hasPendingTransactions(), "PIM is not idle");
        const auto begin = s.mem->currentClockCycle;
        s.mem->advanceIdle(cycles);
        require(s.mem->currentClockCycle - begin == cycles, "Native idle clock mismatch");
    });
}

int paise_load(void* opaque, const char* id, unsigned rows, unsigned cols,
               const uint16_t* words, size_t lanes, uint64_t* receipt) {
    return checked([&] {
        auto& s = *static_cast<Session*>(opaque);
        const auto begin = s.mem->currentClockCycle;
        s.backend.load(id, rows, cols, {words, words + lanes}, s.link_bytes_per_cycle);
        drain(s.backend, *s.mem);
        report_serial(s, begin, receipt);
    });
}

int paise_update(void* opaque, const char* id, const uint64_t* words, const uint16_t* masks,
                 size_t nwords, const uint16_t* data, size_t ndata, int compact,
                 uint64_t merge, uint64_t* receipt) {
    return checked([&] {
        auto& s = *static_cast<Session*>(opaque);
        const auto begin = s.mem->currentClockCycle;
        auto payload = update_payload(data, ndata, masks, nwords, compact);
        s.backend.update(id, {words, words + nwords}, {masks, masks + nwords}, payload,
                         s.link_bytes_per_cycle, merge);
        drain(s.backend, *s.mem);
        report_serial(s, begin, receipt);
    });
}

void paise_bank_reset(void* opaque) {
    static_cast<Session*>(opaque)->mem->reset_bank_counts();
}

void paise_bank_read(void* opaque, uint64_t* result) {
    const auto& counts = static_cast<Session*>(opaque)->mem->bank_counts();
    std::copy(counts.begin(), counts.end(), result);
}

int paise_copy_words(void* opaque, const char* id, const uint64_t* lhs,
                     const uint64_t* rhs, size_t count, uint64_t* receipt) {
    return checked([&] {
        auto& s = *static_cast<Session*>(opaque);
        require(count > 0, "Empty migration");
        auto source = s.backend.physicalAddresses(id, {lhs, lhs + count});
        auto target = s.backend.physicalAddresses(id, {rhs, rhs + count});
        std::unordered_set<uint64_t> unique;
        for (size_t word = 0; word < count; ++word)
            require(unique.insert(source[word]).second && unique.insert(target[word]).second,
                    "Aliased active or shadow copy address");
        std::vector<DRAMSim::BurstType> words(count);
        receipt[0] = paise::serve(*s.mem, paise::batch(source, words, 0, count),
                                  s.link_bytes_per_cycle, false);
        receipt[1] = paise::serve(*s.mem, paise::batch(target, words, 0, count),
                                  s.link_bytes_per_cycle, true);
    });
}

int paise_clear_words(void* opaque, const char* id, const uint64_t* indices,
                      size_t count, uint64_t* receipt) {
    return checked([&] {
        auto& s = *static_cast<Session*>(opaque);
        auto addresses = s.backend.physicalAddresses(id, {indices, indices + count});
        std::vector<DRAMSim::BurstType> zero(count);
        for (auto& word : zero) for (auto& lane : word.u16Data_) lane = 0;
        receipt[0] = paise::serve(*s.mem, paise::batch(addresses, zero, 0, count),
                                  s.link_bytes_per_cycle, true);
    });
}

int paise_read_words(void* opaque, const char* id, const uint64_t* indices,
                     size_t count, uint16_t* output, uint64_t* receipt) {
    return checked([&] {
        auto& s = *static_cast<Session*>(opaque);
        auto addresses = s.backend.physicalAddresses(id, {indices, indices + count});
        std::vector<DRAMSim::BurstType> data(count);
        receipt[0] = paise::serve(*s.mem, paise::batch(addresses, data, 0, count),
                                  s.link_bytes_per_cycle, false);
        for (size_t i = 0; i < count; ++i)
            std::copy(data[i].u16Data_, data[i].u16Data_ + 16, output + i*16);
    });
}

int paise_query(void* opaque, const char* id, const uint16_t* input, size_t input_lanes,
                const uint32_t* templates, const uint8_t* lane_work, const uint64_t* config,
                int gated, size_t physical_rows, const uint32_t* chosen_rows, size_t count,
                uint16_t* output, size_t output_lanes, uint64_t* receipt) {
    return checked([&] {
        auto& s = *static_cast<Session*>(opaque);
        require(input_lanes > 0 && input_lanes % 16 == 0, "Invalid GRF payload");
        const size_t words = input_lanes / 16;
        const Timing timing{0, config[0], 0, 0,
                            config[1], config[2], config[3], config[4], config[5], config[6]};
        require(timing.words_per_window > 0 && timing.lane_rate > 0 && timing.byte_rate > 0,
                "Invalid ATU throughput");
        std::vector<uint32_t> selection;
        if (count) selection.assign(chosen_rows, chosen_rows + count);
        const auto begin = s.mem->currentClockCycle;
        s.mem->select_output(physical_rows, selection);
        const std::vector<uint32_t> input_templates(templates, templates + words);
        const std::vector<uint8_t> input_work(lane_work, lane_work + words);
        require(gated >= 0 && gated <= 3, "Invalid query ingress mode");
        s.mem->begin_query(timing, input_templates, input_work, gated != 0,
                           s.link_bytes_per_cycle, gated >= 2, gated == 3);
        s.backend.run(id, {input, input + input_lanes});
        s.mem->end_query();
        drain(s.backend, *s.mem);
        auto packed = s.mem->take_output(s.backend);
        require(packed.size() == output_lanes, "Unexpected returned partial shape");
        std::copy(packed.begin(), packed.end(), output);
        const auto returned_cycles = static_cast<uint64_t>(std::ceil(
            packed.size() * sizeof(uint16_t) / s.link_bytes_per_cycle));
        wait_cycles(*s.mem, returned_cycles);
        const auto& cycles = s.backend.cycles();
        receipt[0] = s.mem->currentClockCycle - begin;
        receipt[1] = cycles[1];
        receipt[2] = cycles[2];
        receipt[3] = returned_cycles;
        receipt[4] = s.mem->writes();
        receipt[5] = s.mem->output_words();
        receipt[6] = s.mem->ready_cycles();
        receipt[7] = s.mem->barriers();
        receipt[8] = s.mem->signature();
    });
}
}
