// Native 32 B copy service for the previously approved, same-bank C fixture.
#include "AddressMapping.h"
#include "MemorySystem.h"
#include "MultiChannelMemorySystem.h"
#include "native_copy.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {
using DRAMSim::BurstType;
using DRAMSim::MultiChannelMemorySystem;

void require(bool valid, const char* why) {
    if (!valid) throw std::runtime_error(why);
}

using paise::batch;
using paise::serve;

bool same_word(const BurstType& a, const BurstType& b) {
    return std::equal(a.u16Data_, a.u16Data_ + 16, b.u16Data_);
}

void check_bank(MultiChannelMemorySystem& memory, uint64_t from, uint64_t to) {
    unsigned sc, sr, sb, srow, col;
    unsigned tc, tr, tb, trow, tcol;
    memory.addrMapping->addressMapping(from, sc, sr, sb, srow, col);
    memory.addrMapping->addressMapping(to, tc, tr, tb, trow, tcol);
    require(from % 32 == 0 && to % 32 == 0 && sc == tc && sr == tr &&
            sb == tb && col == tcol && srow != trow, "Fixture bank or column changed");
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 4, "Usage: remap_copy_probe DEVICE_INI SYSTEM_INI FIXTURE_PATH");
        const std::string path = argv[3];
        std::ifstream schedule(path + "/copy.txt");
        size_t words = 0, chunk = 0;
        unsigned memory_mib = 0;
        double bytes_per_cycle = 0;
        schedule >> words >> chunk >> memory_mib >> bytes_per_cycle;
        require(schedule.good() && words == 512 && chunk > 0 && chunk <= words &&
                memory_mib > 0 && bytes_per_cycle > 0, "Invalid same-bank fixture");
        MultiChannelMemorySystem memory(argv[1], argv[2], ".", "c-copy-probe", memory_mib);
        std::vector<uint64_t> source(words), destination(words);
        std::vector<BurstType> initial(words), copied(words), verify(words);
        std::unordered_set<uint64_t> seen;
        std::ifstream payload(path + "/grain-fp16.bin", std::ios::binary);
        for (size_t i = 0; i < words; ++i) {
            schedule >> source[i] >> destination[i];
            require(schedule.good() && seen.insert(source[i]).second &&
                    seen.insert(destination[i]).second, "Aliased source or target word");
            check_bank(memory, source[i], destination[i]);
            payload.read(reinterpret_cast<char*>(initial[i].u16Data_), 32);
            require(payload.good(), "Missing initial word payload");
        }
        const auto loaded = serve(memory, batch(source, initial, 0, words), bytes_per_cycle, true);
        std::cout << "LOAD " << words << " " << loaded << "\n";
        for (size_t offset = 0; offset < words; offset += chunk) {
            const auto n = std::min(words - offset, chunk);
            const auto read = serve(memory, batch(source, copied, offset, n), bytes_per_cycle, false);
            const auto write = serve(memory, batch(destination, copied, offset, n), bytes_per_cycle, true);
            std::cout << "COPY " << offset << " " << n << " " << read << " " << write << "\n";
        }
        serve(memory, batch(destination, verify, 0, words), bytes_per_cycle, false);
        require(std::equal(initial.begin(), initial.end(), copied.begin(), same_word) &&
                std::equal(initial.begin(), initial.end(), verify.begin(), same_word),
                "Copy changed the FP16 lanes");
        serve(memory, batch(source, verify, 0, words), bytes_per_cycle, false);
        require(std::equal(initial.begin(), initial.end(), verify.begin(), same_word),
                "Source changed during migration");
        std::cout << "VERIFIED " << words << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
