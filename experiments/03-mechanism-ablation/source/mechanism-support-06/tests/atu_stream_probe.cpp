#include "tensor_backend.h"
#include "AddressMapping.h"
#include "MemorySystem.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using DRAMSim::BurstType;
using DRAMSim::MultiChannelMemorySystem;

namespace {

void require(bool pass, const char* reason) {
    if (!pass) throw std::runtime_error(reason);
}

uint64_t ceil_div(uint64_t numerator, uint64_t denominator) {
    return (numerator + denominator - 1) / denominator;
}

template <class T>
std::vector<T> read_array(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(file.good(), "Failed to open input array");
    const auto bytes = file.tellg();
    require(bytes > 0 && bytes % sizeof(T) == 0, "Invalid input array size");
    std::vector<T> data(static_cast<size_t>(bytes) / sizeof(T));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(data.data()), bytes);
    require(file.good(), "Failed to read input array");
    return data;
}

void save_output(const std::string& path, const std::vector<uint16_t>& data) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.data()),
               data.size() * sizeof(uint16_t));
    require(file.good(), "Failed to record output");
}

struct Timing {
    uint64_t dla_prep, atu_prep, compact_prep, merge;
    uint64_t source_and_command, words_per_window, fill_cycles;
    uint64_t lane_rate, byte_rate, lookup_cycles;
};

class ReadyMemory final : public MultiChannelMemorySystem {
  public:
    using MultiChannelMemorySystem::MultiChannelMemorySystem;
    using MultiChannelMemorySystem::addTransaction;

    void begin_query(const Timing& timing, const std::vector<uint32_t>& positions,
                     const std::vector<uint8_t>& lane_work, bool gated,
                     double link_rate = 0.0) {
        timing_ = timing;
        positions_ = &positions;
        lane_work_ = &lane_work;
        require(positions.size() == lane_work.size(), "Missing query lane work");
        require(!hasPendingTransactions(), "Query capture requires an idle controller");
        gated_ = gated;
        link_rate_ = link_rate;
        link_finish_ = 0.0;
        capturing_ = true;
        start_ = currentClockCycle;
        finish_ = base_ = 0;
        word_ready_.assign(positions.size(), 0);
        templates_.clear();
        for (auto& queue : queues_) queue.clear();
        words_ = lanes_ = writes_ = barriers_ = 0;
        signature_ = 1469598103934665603ULL;
    }

    bool addTransaction(bool write, uint64_t addr, BurstType* data) override {
        if (capturing_) {
            capture(write, addr, "", data);
            return true;
        }
        return MultiChannelMemorySystem::addTransaction(write, addr, data);
    }

    bool addTransaction(bool write, uint64_t addr, const std::string& tag,
                        BurstType* data) override {
        if (capturing_) {
            capture(write, addr, tag, data);
            return true;
        }
        return MultiChannelMemorySystem::addTransaction(write, addr, tag, data);
    }

    bool capturing() const { return capturing_; }

    bool mark_barrier(int channel) {
        require(channel >= 0 && size_t(channel) < queues_.size(), "Invalid barrier channel");
        // parkIn starts with a barrier while the controller is drained.
        if (queues_[channel].empty()) return false;
        // Both native addBarrier paths tag the preceding queued transaction.
        // Tag it before admission so the fence remains attached even if a
        // paced producer finds a full command queue at the next clock tick.
        queues_[channel].back().tag += "BAR";
        ++barriers_;
        return true;
    }

    void end_query() {
        require(capturing_ && barriers_ > 0, "No native barriers captured");
        capturing_ = false;
        assign_ready_times();
        require(words_ == positions_->size(), "Kernel did not request full packed input");
        require(finish_ == timing_.atu_prep, "The stream dropped producer work");
        replay();
        positions_ = nullptr;
    }

    uint64_t writes() const { return writes_; }
    uint64_t input_lanes() const { return lanes_; }
    uint64_t ready_cycles() const { return finish_; }
    uint64_t signature() const { return signature_; }
    uint64_t barriers() const { return barriers_; }

  private:
    struct Request {
        bool write, query_word;
        uint64_t addr;
        std::string tag;
        BurstType* data;
        uint64_t ready = 0;
    };

    void capture(bool write, uint64_t addr, const std::string& tag, BurstType* data) {
        unsigned ch, rank, bank, row, col;
        addrMapping->addressMapping(addr, ch, rank, bank, row, col);
        require(ch < queues_.size(), "PIM channel outside probe configuration");
        const bool query_word = tag == "WRIO_TO_GRF_";
        if (query_word) {
            require(write && data, "Invalid GRF write");
            if (!base_) base_ = reinterpret_cast<uintptr_t>(data);
        }
        queues_[ch].push_back({write, query_word, addr, tag, data, 0});
    }

    void assign_ready_times() {
        std::vector<std::vector<Request*>> requests(queues_.size());
        size_t rounds = 0;
        for (size_t channel = 0; channel < queues_.size(); ++channel) {
            for (auto& request : queues_[channel]) {
                if (request.query_word) requests[channel].push_back(&request);
            }
            rounds = std::max(rounds, requests[channel].size());
        }
        for (size_t round = 0; round < rounds; ++round) {
            for (const auto& channel : requests) {
                if (round < channel.size()) observe_word(*channel[round]);
            }
        }
    }

    void observe_word(Request& request) {
        const auto pointer = reinterpret_cast<uintptr_t>(request.data);
        require(pointer >= base_ && (pointer - base_) % sizeof(BurstType) == 0,
                "Input burst is outside the packed vector");
        const size_t index = (pointer - base_) / sizeof(BurstType);
        require(index < positions_->size(), "Input burst index exceeds buffer");
        if (word_ready_[index] == 0) {
            if (templates_.insert((*positions_)[index]).second)
                lanes_ += (*lane_work_)[index];
            ++words_;
            const auto lookup = timing_.lookup_cycles;
            const auto route = ceil_div(lanes_, timing_.lane_rate);
            const auto issue = ceil_div(words_ * 32, timing_.byte_rate);
            const auto fill = ceil_div(words_, timing_.words_per_window) * timing_.fill_cycles;
            finish_ = timing_.source_and_command + std::max({lookup, route, issue}) + fill;
            word_ready_[index] = finish_;
        }
        request.ready = gated_ ? word_ready_[index] : 0;
        if (link_rate_ > 0.0) {
            // Serialize GRF payloads on a common GPU-PIM link. Once a word
            // arrives, the timing controller still applies its own backpressure.
            link_finish_ = std::max(link_finish_, double(request.ready)) + 32.0 / link_rate_;
            request.ready = static_cast<uint64_t>(std::ceil(link_finish_));
        }
        ++writes_;
        signature_ = (signature_ ^ request.addr) * 1099511628211ULL;
        for (unsigned lane = 0; lane < 16; ++lane)
            signature_ = (signature_ ^ request.data->u16Data_[lane]) * 1099511628211ULL;
    }

    void replay() {
        std::vector<size_t> next(queues_.size(), 0);
        size_t pending = 0;
        for (const auto& queue : queues_) pending += queue.size();
        const auto limit = currentClockCycle + 2000000;
        while (pending) {
            for (size_t channel = 0; channel < queues_.size(); ++channel) {
                const auto& queue = queues_[channel];
                auto& cursor = next[channel];
                while (cursor < queue.size()) {
                    const auto& request = queue[cursor];
                    if (currentClockCycle < start_ + request.ready ||
                        !controller_ready(channel))
                        break;
                    require(MultiChannelMemorySystem::addTransaction(
                                request.write, request.addr, request.tag, request.data),
                            "The controller rejected a ready transaction");
                    ++cursor;
                    --pending;
                }
            }
            if (pending) {
                require(currentClockCycle < limit, "Ready queue did not drain");
                update();
            }
        }
    }

    bool controller_ready(size_t channel) {
        // Avoid the native overflow deque. Delaying admission here preserves
        // the captured per-channel order, including tagged barriers.
        return channels[channel]->WillAcceptTransaction();
    }

    Timing timing_{};
    const std::vector<uint32_t>* positions_ = nullptr;
    const std::vector<uint8_t>* lane_work_ = nullptr;
    std::vector<std::vector<Request>> queues_{64};
    std::vector<uint64_t> word_ready_;
    std::unordered_set<uint32_t> templates_;
    uintptr_t base_ = 0;
    bool gated_ = false, capturing_ = false;
    double link_rate_ = 0.0, link_finish_ = 0.0;
    uint64_t start_ = 0, finish_ = 0, words_ = 0, lanes_ = 0;
    uint64_t writes_ = 0, barriers_ = 0, signature_ = 0;
};

void drain(TensorBackend& backend, MultiChannelMemorySystem& memory) {
    const auto limit = memory.currentClockCycle + 2000000;
    while (backend.busy() && memory.currentClockCycle < limit) {
        memory.update();
        backend.poll();
    }
    require(!backend.busy(), "The PIM backend did not drain");
}

void wait_cycles(MultiChannelMemorySystem& memory, uint64_t cycles) {
    for (uint64_t cycle = 0; cycle < cycles; ++cycle) memory.update();
}

std::vector<uint16_t> expand_masked_words(const std::vector<uint16_t>& payload,
                                          const std::vector<uint16_t>& masks,
                                          size_t expected_values) {
    std::vector<uint16_t> compact;
    compact.reserve(expected_values);
    for (size_t word = 0; word < masks.size(); ++word) {
        for (unsigned lane = 0; lane < 16; ++lane) {
            if (masks[word] & (1U << lane))
                compact.push_back(payload[16 * word + lane]);
        }
    }
    require(compact.size() == expected_values, "Masked update lost source values");
    std::vector<uint16_t> expanded(masks.size() * 16, 0);
    size_t src = 0;
    for (size_t word = 0; word < masks.size(); ++word) {
        for (unsigned lane = 0; lane < 16; ++lane) {
            if (masks[word] & (1U << lane))
                expanded[16 * word + lane] = compact[src++];
        }
    }
    require(expanded == payload, "Compact payload disagrees with prepared word");
    return expanded;
}

}  // namespace

extern "C" bool __real__ZN7DRAMSim24MultiChannelMemorySystem10addBarrierEi(
    MultiChannelMemorySystem*, int);

extern "C" bool __wrap__ZN7DRAMSim24MultiChannelMemorySystem10addBarrierEi(
    MultiChannelMemorySystem* memory, int channel) {
    auto* probe = dynamic_cast<ReadyMemory*>(memory);
    if (probe && probe->capturing()) return probe->mark_barrier(channel);
    return __real__ZN7DRAMSim24MultiChannelMemorySystem10addBarrierEi(memory, channel);
}

int main(int argc, char** argv) {
    try {
        require(argc == 5 || argc == 6, "Usage: atu_stream_probe ROOT FIXTURE OUTPUT MODE [linked]");
        const bool linked = argc == 6;
        require(!linked || std::string(argv[5]) == "linked", "Unknown link option");
        const std::string root = argv[1], fixture = argv[2], output = argv[3], mode = argv[4];
        require(mode == "dla" || mode == "serial" || mode == "stream" ||
                mode == "compact" || mode == "stream-compact" ||
                mode == "stock-dla" || mode == "direct", "Invalid probe arm");
        const bool stock = mode == "stock-dla";
        require(!stock || !linked, "Stock control keeps its original native link boundary");
        const bool direct = mode == "direct";
        const bool software = mode == "dla" || stock || direct;
        const bool gated = mode == "stream" || mode == "stream-compact";
        const bool compact = mode == "compact" || mode == "stream-compact";
        auto memory = std::make_shared<ReadyMemory>(
            root + "/configs/hardware/hbm2_aquabolt_1p2.ini",
            root + "/configs/hardware/hbm2_aquabolt_64ch.ini", ".", "atu-stream-probe", 32768);
        TensorBackend backend(memory, 64);

        std::ifstream schedule(fixture + "/schedule.txt");
        require(schedule.good(), "Missing fixture schedule");
        unsigned rows_k, cols_k, rows_v, cols_v, steps;
        double link_bytes_per_cycle;
        require(bool(schedule >> rows_k >> cols_k >> rows_v >> cols_v >>
                     steps >> link_bytes_per_cycle), "Malformed fixture header");
        require(link_bytes_per_cycle > 0.0, "Invalid link bandwidth");
        for (const std::string id : {"k", "v"}) {
            auto initial = read_array<uint16_t>(fixture + "/" + id + "-initial");
            backend.load(id, id == "k" ? rows_k : rows_v, id == "k" ? cols_k : cols_v,
                         initial, link_bytes_per_cycle);
            drain(backend, *memory);
            std::cout << "INIT " << id << " " << backend.cycles()[0] << "\n";
        }

        uint64_t total = 0;
        for (unsigned step = 0; step < steps; ++step) {
            for (const std::string id : {"k", "v", "as", "av"}) {
                Timing t{};
                require(bool(schedule >> t.dla_prep >> t.atu_prep >> t.compact_prep >>
                             t.merge >> t.source_and_command >> t.words_per_window >>
                             t.fill_cycles >> t.lane_rate >> t.byte_rate >>
                             t.lookup_cycles), "Malformed operation");
                const std::string path = fixture + "/" + std::to_string(step) + "-" + id;
                const auto begin = memory->currentClockCycle;
                if (id == "k" || id == "v") {
                    auto words = read_array<uint64_t>(path + "-words");
                    auto masks = read_array<uint16_t>(path + "-masks");
                    auto payload = read_array<uint16_t>(path + "-payload");
                    require(words.size() == masks.size() && payload.size() == 16 * words.size(),
                            "Invalid masked update");
                    if (compact)
                        payload = expand_masked_words(payload, masks, 96 * 64);
                    const auto prep = software ? t.dla_prep :
                                      compact ? t.compact_prep : t.atu_prep;
                    wait_cycles(*memory, prep);
                    backend.update(id, words, masks, payload, link_bytes_per_cycle, t.merge);
                    drain(backend, *memory);
                    const auto& cycles = backend.cycles();
                    const auto elapsed = memory->currentClockCycle - begin;
                    std::cout << "KV " << step << " " << id << " " << elapsed
                              << " " << prep << " " << cycles[3] << " " << cycles[5]
                              << " " << cycles[4] << " " << words.size() << "\n";
                } else {
                    auto input = read_array<uint16_t>(path + "-input");
                    auto templates = read_array<uint32_t>(path + "-templates");
                    auto lanes = read_array<uint8_t>(path + "-lanes");
                    const auto prep = gated || direct ? 0 : software ? t.dla_prep : t.atu_prep;
                    wait_cycles(*memory, prep);
                    if (!stock)
                        memory->begin_query(t, templates, lanes, gated,
                                            linked ? link_bytes_per_cycle : 0.0);
                    backend.run(id == "as" ? "k" : "v", input);
                    if (!stock) memory->end_query();
                    drain(backend, *memory);
                    const auto& cycles = backend.cycles();
                    const auto words = backend.result();
                    uint64_t link_readback = 0;
                    if (linked) {
                        link_readback = static_cast<uint64_t>(std::ceil(
                            words.size() * sizeof(uint16_t) / link_bytes_per_cycle));
                        // Native readback fills the controller-side buffer.
                        // Charge the subsequent return of that buffer to the GPU.
                        wait_cycles(*memory, link_readback);
                        std::cout << "HOST_LINK " << step << " " << id << " "
                                  << link_readback << "\n";
                    }
                    const auto elapsed = memory->currentClockCycle - begin;
                    save_output(output + "/" + std::to_string(step) + "-" + id + ".bin", words);
                    std::cout << "QUERY " << step << " " << id << " " << elapsed
                              << " " << prep << " " << cycles[1] << " " << cycles[2]+link_readback
                              << " " << memory->writes() << " " << memory->ready_cycles()
                              << " " << memory->signature() << " " << memory->input_lanes()
                              << " " << memory->barriers() << "\n";
                }
                total += memory->currentClockCycle - begin;
            }
        }
        std::cout << "TOTAL " << total << "\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << "\n";
        return 1;
    }
}
