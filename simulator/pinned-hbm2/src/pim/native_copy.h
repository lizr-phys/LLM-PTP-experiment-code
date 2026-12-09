#pragma once

#include "study_memory.h"
#include <algorithm>
#include <vector>

namespace paise {
struct Transfer {
    uint64_t address;
    BurstType* data;
};

inline uint64_t serve(MultiChannelMemorySystem& memory, std::vector<Transfer> requests,
               double bytes_per_cycle, bool write) {
    require(!memory.hasPendingTransactions(), "Copy stage did not start drained");
    std::sort(requests.begin(), requests.end(), [](const Transfer& a, const Transfer& b) {
        return a.address < b.address;
    });
    size_t issued = 0;
    const auto begin = memory.currentClockCycle;
    while (issued < requests.size() || memory.hasPendingTransactions()) {
        const auto elapsed = memory.currentClockCycle - begin;
        require(elapsed < 2000000, "Native copy did not drain");
        const auto budget = size_t(elapsed * bytes_per_cycle / 32.0);
        while (issued < requests.size() && issued < budget &&
               memory.willAcceptTransaction(requests[issued].address)) {
            const auto& request = requests[issued++];
            require(memory.addTransaction(write, request.address, "C_FIXTURE_COPY", request.data),
                    "Copy request was rejected");
        }
        memory.update();
    }
    return memory.currentClockCycle - begin;
}

inline std::vector<Transfer> batch(const std::vector<uint64_t>& addresses,
                            std::vector<BurstType>& data, size_t start, size_t count) {
    std::vector<Transfer> result;
    result.reserve(count);
    for (size_t i = start; i < start + count; ++i)
        result.push_back({addresses[i], &data[i]});
    return result;
}

}  // namespace paise
