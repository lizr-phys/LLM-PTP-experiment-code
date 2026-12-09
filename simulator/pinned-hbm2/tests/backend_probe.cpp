// Stage-one diagnostic against the real PIMSimulator backend, outside gem5.
// These deterministic FP16 fixtures are not a model or a PAISE benchmark.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "AddressMapping.h"
#include "Burst.h"
#include "Callback.h"
#include "MultiChannelMemorySystem.h"
#include "tests/PIMKernel.h"

using DRAMSim::BurstType;
using DRAMSim::MultiChannelMemorySystem;

static void require(bool condition, const std::string &message)
{
    if (!condition) throw std::runtime_error(message);
}

static DRAMSim::NumpyBurstType tensor(unsigned rows, unsigned columns)
{
    require(columns % 16 == 0, "columns must be divisible by FP16 burst width");
    DRAMSim::NumpyBurstType value;
    value.shape = {rows, columns};
    value.loadTobShape(16);
    value.bData.resize(rows * (columns / 16));
    return value;
}

static void store(DRAMSim::NumpyBurstType &data, size_t index, float value)
{
    data.bData.at(index / 16).fp16Data_[index % 16] = convertF2H(value);
}

static float input_value(unsigned col) { return (static_cast<int>(col % 7) - 3) / 8.0f; }
static float weight_value(unsigned row, unsigned col)
{
    return (static_cast<int>((row + 2 * col) % 5) - 2) / 64.0f;
}

static void mapping_probe(PIMKernel &kernel, MultiChannelMemorySystem &memory)
{
    size_t checked = 0;
    for (unsigned rank = 0; rank < 2; ++rank)
        for (unsigned bg = 0; bg < 4; ++bg)
            for (unsigned bank = 0; bank < 4; ++bank)
                for (unsigned row : {0u, 17u, 8191u, 16383u})
                    for (unsigned col : {0u, 1u, 15u, 31u}) {
                        uint64_t address = kernel.pim_addr_mgr_->addrGen(0, rank, bg, bank, row, col);
                        unsigned dc, dr, db, drow, dcol;
                        memory.addrMapping->addressMapping(address, dc, dr, db, drow, dcol);
                        require(dc == 0 && dr == rank && db == bg * 4 + bank &&
                                drow == row && dcol == col,
                                "address=" + std::to_string(address) +
                                " expected=(0," + std::to_string(rank) + "," + std::to_string(bg * 4 + bank) +
                                "," + std::to_string(row) + "," + std::to_string(col) +
                                ") decoded=(" + std::to_string(dc) + "," + std::to_string(dr) +
                                "," + std::to_string(db) + "," + std::to_string(drow) +
                                "," + std::to_string(dcol) + ")");
                        ++checked;
                    }
    std::cout << "RESULT {\"mode\":\"mapping\",\"checked\":" << checked
              << ",\"passed\":true}" << std::endl;
}

static void memory_probe(PIMKernel &kernel, MultiChannelMemorySystem &memory)
{
    constexpr size_t count = 48;
    std::vector<BurstType> source(count), destination(count);
    std::vector<uint64_t> addresses(count);
    for (size_t i = 0; i < count; ++i) {
        for (size_t lane = 0; lane < 16; ++lane)
            source[i].fp16Data_[lane] = convertF2H((static_cast<int>(i * 16 + lane) - 384) / 16.0f);
        uint64_t rank_base = kernel.pim_addr_mgr_->addrGen(0, i >= count / 2 ? 1 : 0, 0, 0, 0, 0);
        addresses[i] = rank_base + (i % (count / 2)) * 32;
        require(memory.addTransaction(true, addresses[i], &source[i]), "write enqueue failed");
    }
    kernel.runPIM();
    auto write_cycles = kernel.getCycle();
    for (size_t i = 0; i < count; ++i)
        require(memory.addTransaction(false, addresses[i], &destination[i]), "read enqueue failed");
    kernel.runPIM();
    for (size_t i = 0; i < count; ++i)
        for (size_t lane = 0; lane < 16; ++lane)
            require(source[i].u16Data_[lane] == destination[i].u16Data_[lane], "normal memory data mismatch");
    require(write_cycles > 0 && kernel.getCycle() > write_cycles, "memory clock did not advance");
    require(kernel.getCycle() == memory.currentClockCycle, "backend/kernel clocks disagree");
    std::cout << "RESULT {\"mode\":\"memory\",\"bursts\":" << count
              << ",\"write_cycles\":" << write_cycles
              << ",\"read_cycles\":" << kernel.getCycle() - write_cycles
              << ",\"passed\":true}" << std::endl;
}

struct CompletionSink
{
    std::unordered_map<uint64_t, std::unique_ptr<BurstType>> writes;
    unsigned writes_done = 0, reads_done = 0;
    void write_done(unsigned, uint64_t address, uint64_t)
    {
        require(writes.erase(address) == 1, "duplicate or unmatched write callback");
        ++writes_done; // completion permits immediate release of the payload
    }
    void read_done(unsigned, uint64_t, uint64_t) { ++reads_done; }
};

static void lifetime_probe(PIMKernel &kernel, MultiChannelMemorySystem &memory)
{
    constexpr unsigned count = 16;
    CompletionSink sink;
    DRAMSim::Callback<CompletionSink, void, unsigned, uint64_t, uint64_t> read_cb(&sink, &CompletionSink::read_done);
    DRAMSim::Callback<CompletionSink, void, unsigned, uint64_t, uint64_t> write_cb(&sink, &CompletionSink::write_done);
    memory.RegisterCallbacks(&read_cb, &write_cb, nullptr);
    std::vector<BurstType> expected(count), output(count);
    for (unsigned i = 0; i < count; ++i) {
        for (unsigned lane = 0; lane < 16; ++lane)
            expected[i].fp16Data_[lane] = convertF2H((static_cast<int>(i * 16 + lane) - 128) / 8.0f);
        auto data = std::unique_ptr<BurstType>(new BurstType(expected[i]));
        auto *pointer = data.get();
        sink.writes.emplace(i * 32, std::move(data));
        require(memory.addTransaction(true, i * 32, pointer), "lifetime write enqueue failed");
    }
    kernel.runPIM();
    require(sink.writes_done == count && sink.writes.empty(), "write completion count mismatch");
    for (unsigned i = 0; i < count; ++i)
        require(memory.addTransaction(false, i * 32, &output[i]), "lifetime read enqueue failed");
    kernel.runPIM();
    require(sink.reads_done == count, "read completion count mismatch");
    for (unsigned i = 0; i < count; ++i)
        for (unsigned lane = 0; lane < 16; ++lane)
            require(output[i].u16Data_[lane] == expected[i].u16Data_[lane], "payload freed before bank consumed it");
    memory.RegisterCallbacks(nullptr, nullptr, nullptr);
    std::cout << "RESULT {\"mode\":\"lifetime\",\"write_callbacks\":" << sink.writes_done
              << ",\"read_callbacks\":" << sink.reads_done << ",\"passed\":true}" << std::endl;
}

static void eltwise_probe(PIMKernel &kernel, const std::string &mode)
{
    // executeEltwise(dim) consumes BURSTS, not elements or a tile count.
    // 1 channel * 16 banks * 8 vector registers = 128 bursts = 2048 FP16 elements.
    constexpr unsigned elements = 2048;
    auto left = tensor(1, elements);
    auto right = tensor(1, elements);
    for (unsigned i = 0; i < elements; ++i) {
        store(left, i, (static_cast<int>(i % 11) - 5) / 4.0f);
        store(right, i, (static_cast<int>(i % 7) - 3) / 8.0f);
    }
    kernel.preloadNoReplacement(&left, 0, 0);
    kernel.preloadNoReplacement(&right, 128, 0);
    kernel.runPIM();
    uint64_t load_end = kernel.getCycle();
    KernelType type = mode == "add" ? KernelType::ADD : mode == "mul" ? KernelType::MUL : KernelType::RELU;
    kernel.executeEltwise(elements / 16, pimBankType::ALL_BANK, type, 0, 256, 128);
    kernel.runPIM();
    uint64_t compute_end = kernel.getCycle();
    std::vector<BurstType> result(elements / 16);
    kernel.readData(result.data(), result.size(), 256, 0);
    kernel.runPIM();
    for (unsigned i = 0; i < elements; ++i) {
        float a = static_cast<float>(left.bData[i / 16].fp16Data_[i % 16]);
        float b = static_cast<float>(right.bData[i / 16].fp16Data_[i % 16]);
        float reference = mode == "add" ? a + b : mode == "mul" ? a * b : std::max(a, 0.0f);
        require(std::abs(static_cast<float>(result[i / 16].fp16Data_[i % 16]) - reference) == 0.0f,
                "elementwise FP16 mismatch at element " + std::to_string(i));
    }
    require(compute_end > load_end, "kernel clock did not advance");
    std::cout << "RESULT {\"mode\":\"" << mode << "\",\"elements\":" << elements
              << ",\"load_cycles\":" << load_end << ",\"compute_cycles\":" << compute_end - load_end
              << ",\"readback_cycles\":" << kernel.getCycle() - compute_end
              << ",\"passed\":true}" << std::endl;
}

static void gemv_probe(PIMKernel &kernel, unsigned rows, unsigned columns)
{
    require(rows % 64 == 0 && columns % 256 == 0, "GEMV dimensions must fill complete backend tiles");
    auto weight = tensor(rows, columns);
    auto input = tensor(1, columns);
    for (unsigned i = 0; i < columns; ++i) store(input, i, input_value(i));
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < columns; ++c) store(weight, r * columns + c, weight_value(r, c));
    kernel.preloadGemv(&weight);
    kernel.runPIM();
    uint64_t load_end = kernel.getCycle();
    kernel.executeGemv(&weight, &input, false);
    kernel.runPIM();
    uint64_t compute_end = kernel.getCycle();
    std::vector<BurstType> result(rows);
    unsigned result_column = kernel.getResultColGemv(columns / 16, rows);
    kernel.readResult(result.data(), pimBankType::ODD_BANK, rows, 0, 0, result_column);
    kernel.runPIM();
    double max_error = 0;
    unsigned nonzero = 0;
    for (unsigned r = 0; r < rows; ++r) {
        double reference = 0;
        for (unsigned c = 0; c < columns; ++c) reference += double(weight_value(r, c)) * input_value(c);
        double actual = static_cast<float>(result[r].fp16ReduceSum());
        require(std::isfinite(actual), "nonfinite GEMV result");
        max_error = std::max(max_error, std::abs(actual - reference));
        nonzero += actual != 0;
    }
    require(max_error <= 0.001, "GEMV mismatch: max_error=" + std::to_string(max_error));
    require(nonzero > 0, "all-zero GEMV is not a valid probe");
    require(compute_end > load_end, "GEMV clock did not advance");
    std::cout << "RESULT {\"mode\":\"gemv\",\"rows\":" << rows << ",\"columns\":" << columns
              << ",\"load_cycles\":" << load_end << ",\"compute_cycles\":" << compute_end - load_end
              << ",\"readback_cycles\":" << kernel.getCycle() - compute_end
              << ",\"max_abs_error\":" << max_error << ",\"nonzero_outputs\":" << nonzero
              << ",\"passed\":true}" << std::endl;
}

int main(int argc, char **argv)
{
    try {
        require(argc >= 3, "usage: backend_probe PIM_ROOT mapping|memory|add|mul|relu|gemv [rows columns]");
        const std::string root = argv[1], mode = argv[2];
        // 512 MiB describes one pseudo-channel and two ranks; storage is sparse.
        auto memory = std::make_shared<MultiChannelMemorySystem>(
            root + "/ini/HBM2_samsung_2M_16B_x64.ini", root + "/system_hbm_1ch.ini",
            ".", "paise_stage1_" + mode, 512);
        PIMKernel kernel(memory, 1, 1);
        if (mode == "mapping") mapping_probe(kernel, *memory);
        else if (mode == "memory") memory_probe(kernel, *memory);
        else if (mode == "lifetime") lifetime_probe(kernel, *memory);
        else if (mode == "gemv") gemv_probe(kernel, argc >= 4 ? std::stoul(argv[3]) : 64,
                                           argc >= 5 ? std::stoul(argv[4]) : 256);
        else if (mode == "add" || mode == "mul" || mode == "relu") eltwise_probe(kernel, mode);
        else throw std::runtime_error("unsupported probe mode");
        return 0;
    } catch (const std::exception &exc) {
        std::cerr << "PROBE_FAILED: " << exc.what() << std::endl;
        return 1;
    }
}
