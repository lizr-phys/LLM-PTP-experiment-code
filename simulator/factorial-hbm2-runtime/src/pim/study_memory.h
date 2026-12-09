#pragma once

#include "tensor_backend.h"
#include "AddressMapping.h"
#include "Rank.h"

#include <array>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace paise {

using DRAMSim::BurstType;
using DRAMSim::MultiChannelMemorySystem;

inline void require(bool pass, const char* reason) {
    if (!pass) throw std::runtime_error(reason);
}

inline uint64_t ceil_div(uint64_t numerator, uint64_t denominator) {
    return (numerator + denominator - 1) / denominator;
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
                     double link_rate = 0.0, bool forward = false,
                     bool contiguous_source = false) {
        timing_ = timing;
        positions_ = &positions;
        lane_work_ = &lane_work;
        require(positions.size() == lane_work.size(), "Missing query lane work");
        require(!hasPendingTransactions(), "Query capture requires an idle controller");
        gated_ = gated;
        forwarding_ = forward;
        contiguous_source_ = contiguous_source;
        require(!forwarding_ || (gated_ && link_rate > 0), "Forwarding requires the timed ATU path");
        staged_indices_.clear();
        staged_words_.clear();
        staged_words_.reserve(forwarding_ ? positions.size() : 0);
        local_bytes_ = routed_lanes_ = staged_reads_ = bypassed_ = zero_forwarded_ = 0;
        previous_word_ = nullptr;
        for (auto& lane : zero_word_.u16Data_) lane = 0;
        link_rate_ = link_rate;
        link_finish_ = 0.0;
        capturing_ = true;
        start_ = currentClockCycle;
        finish_ = base_ = 0;
        word_ready_.assign(positions.size(), 0);
        templates_.clear();
        replay_words_.clear();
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
        if (output_rows_ && tag == "output") {
            require(!write && data && output_seen_ < output_rows_,
                    "Unexpected native result transaction");
            const auto row = output_seen_++;
            if (!output_selection_.empty()) {
                if (output_issued_ == output_selection_.size() ||
                    row != output_selection_[output_issued_])
                    return true;
                data = &output_buffer_[output_issued_];
            }
            ++output_issued_;
        }
        if (track_banks_ && (tag == "KV_RMW_READ" || tag == "GPU_DLA_STORE" ||
                             tag == "C_FIXTURE_COPY")) {
            unsigned channel, rank, bank, row, col;
            addrMapping->addressMapping(addr, channel, rank, bank, row, col);
            require(channel < 64 && bank < 16 && rank == 0, "Bank receipt needs a native data bank");
            const auto& state = (*channels[channel]->ranks)[rank]->bankStates[bank];
            const bool open = state.currentBankState == DRAMSim::RowActive;
            const bool hit = open && state.openRowAddress == row;
            const bool conflict = open && state.openRowAddress != row;
            if (!MultiChannelMemorySystem::addTransaction(write, addr, tag, data)) return false;
            const auto index = (channel * 16 + bank) * 4;
            banks_[index + (write ? 1 : 0)]++;
            banks_[index + 2] += hit;
            banks_[index + 3] += conflict;
            return true;
        }
        return MultiChannelMemorySystem::addTransaction(write, addr, tag, data);
    }

    void reset_bank_counts() {
        track_banks_ = true;
        banks_.fill(0);
    }

    const std::array<uint64_t, 64 * 16 * 4>& bank_counts() const { return banks_; }

    void select_output(size_t physical_rows, const std::vector<uint32_t>& rows) {
        require(!output_rows_ && physical_rows > 0 && !hasPendingTransactions(),
                "Result selection requires a drained controller");
        require(rows.empty() || (rows.back() < physical_rows &&
                std::is_sorted(rows.begin(), rows.end()) &&
                std::adjacent_find(rows.begin(), rows.end()) == rows.end()),
                "Invalid physical output row selection");
        output_rows_ = physical_rows;
        output_seen_ = output_issued_ = 0;
        output_selection_ = rows;
        output_buffer_.resize(rows.size());
    }

    std::vector<uint16_t> take_output(TensorBackend& backend) {
        const auto expected = output_selection_.empty() ? output_rows_ : output_selection_.size();
        require(output_rows_ && output_seen_ == output_rows_ && output_issued_ == expected &&
                !backend.busy() && !hasPendingTransactions(), "Native output did not drain");
        output_rows_ = 0;
        if (output_selection_.empty()) return backend.result();
        std::vector<uint16_t> packed;
        packed.reserve(output_buffer_.size() * 16);
        for (const auto& word : output_buffer_)
            for (unsigned lane = 0; lane < 16; ++lane)
                packed.push_back(word.u16Data_[lane]);
        return packed;
    }

    size_t output_words() const { return output_issued_; }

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
        require(forwarding_ || finish_ == timing_.atu_prep, "The stream dropped producer work");
        replay();
        positions_ = nullptr;
    }

    uint64_t writes() const { return writes_; }
    uint64_t input_lanes() const { return lanes_; }
    uint64_t ready_cycles() const { return finish_; }
    uint64_t last_link_ready_cycle() const {
        return static_cast<uint64_t>(std::ceil(link_finish_));
    }
    uint64_t signature() const { return signature_; }
    uint64_t barriers() const { return barriers_; }
    size_t staged_templates() const { return staged_words_.size(); }
    uint64_t staged_reads() const { return staged_reads_; }
    uint64_t bypassed_words() const { return bypassed_; }
    uint64_t zero_forwarded_words() const { return zero_forwarded_; }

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
            if (forwarding_) forward_word(request, (*positions_)[index], (*lane_work_)[index]);
            const auto lookup = timing_.lookup_cycles;
            const auto route = ceil_div(forwarding_ ? routed_lanes_ : lanes_, timing_.lane_rate);
            const auto issue = ceil_div(forwarding_ ? local_bytes_ : words_ * 32, timing_.byte_rate);
            const auto fill = ceil_div(words_, timing_.words_per_window) * timing_.fill_cycles;
            finish_ = timing_.source_and_command + std::max({lookup, route, issue}) + fill;
            word_ready_[index] = finish_;
        }
        if (forwarding_) {
            require(replay_words_.insert(index).second,
                    "Forwarding currently requires one native GRF request per packed word");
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

    void forward_word(Request& request, uint32_t id, uint8_t live_lanes) {
        // One 8 B route descriptor per native burst. The outgoing register can
        // repeat a word over consecutive destinations without re-reading SRAM.
        local_bytes_ += 8;
        if (!live_lanes) {
            require(std::equal(request.data->u16Data_, request.data->u16Data_ + 16,
                               zero_word_.u16Data_), "A purported padding word is not zero");
            request.data = &zero_word_;
            ++zero_forwarded_;
        } else if (contiguous_source_ && live_lanes == 16) {
            // The source read is already charged at GPU bandwidth. This word
            // has identical logical and physical lane order and bypasses SRAM.
            ++bypassed_;
        } else {
            auto existing = staged_indices_.find(id);
            if (existing == staged_indices_.end()) {
                const size_t index = staged_words_.size();
                staged_words_.push_back(*request.data);
                existing = staged_indices_.emplace(id, index).first;
                local_bytes_ += 32;
                routed_lanes_ += live_lanes;
            }
            auto* staged = &staged_words_[existing->second];
            require(std::equal(request.data->u16Data_, request.data->u16Data_ + 16,
                               staged->u16Data_), "One ATU template would forward different bits");
            request.data = staged;
            if (request.data != previous_word_) {
                local_bytes_ += 32;
                ++staged_reads_;
            }
        }
        previous_word_ = request.data;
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

    bool track_banks_ = false;
    std::array<uint64_t, 64 * 16 * 4> banks_{};
    size_t output_rows_ = 0, output_seen_ = 0, output_issued_ = 0;
    std::vector<uint32_t> output_selection_;
    std::vector<BurstType> output_buffer_;

    Timing timing_{};
    const std::vector<uint32_t>* positions_ = nullptr;
    const std::vector<uint8_t>* lane_work_ = nullptr;
    std::vector<std::vector<Request>> queues_{64};
    std::vector<uint64_t> word_ready_;
    std::unordered_set<uint32_t> templates_;
    std::unordered_set<size_t> replay_words_;
    std::unordered_map<uint32_t, size_t> staged_indices_;
    std::vector<BurstType> staged_words_;
    BurstType zero_word_;
    const BurstType* previous_word_ = nullptr;
    bool forwarding_ = false, contiguous_source_ = false;
    uint64_t local_bytes_ = 0, routed_lanes_ = 0, staged_reads_ = 0;
    uint64_t bypassed_ = 0, zero_forwarded_ = 0;
    uintptr_t base_ = 0;
    bool gated_ = false, capturing_ = false;
    double link_rate_ = 0.0, link_finish_ = 0.0;
    uint64_t start_ = 0, finish_ = 0, words_ = 0, lanes_ = 0;
    uint64_t writes_ = 0, barriers_ = 0, signature_ = 0;
};

inline void drain(TensorBackend& backend, MultiChannelMemorySystem& memory) {
    const auto limit = memory.currentClockCycle + 2000000;
    while (backend.busy() && memory.currentClockCycle < limit) {
        memory.update();
        backend.poll();
    }
    require(!backend.busy(), "The PIM backend did not drain");
}

inline void wait_cycles(MultiChannelMemorySystem& memory, uint64_t cycles) {
    for (uint64_t cycle = 0; cycle < cycles; ++cycle) memory.update();
}

}  // namespace paise

// Include in the entry translation unit of an independently linked study binary.
extern "C" bool __real__ZN7DRAMSim24MultiChannelMemorySystem10addBarrierEi(
    DRAMSim::MultiChannelMemorySystem*, int);

extern "C" bool __wrap__ZN7DRAMSim24MultiChannelMemorySystem10addBarrierEi(
    DRAMSim::MultiChannelMemorySystem* memory, int channel) {
    auto* probe = dynamic_cast<paise::ReadyMemory*>(memory);
    if (probe && probe->capturing()) return probe->mark_barrier(channel);
    return __real__ZN7DRAMSim24MultiChannelMemorySystem10addBarrierEi(memory, channel);
}

