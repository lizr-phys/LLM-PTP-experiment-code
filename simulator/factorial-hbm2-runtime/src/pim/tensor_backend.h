#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <sstream>
#include "MultiChannelMemorySystem.h"
#include "tests/PIMKernel.h"

// No update() or runPIM() occurs in this class. The caller owns the clock.
class TensorBackend {
    struct Matrix {
        PIMKernel kernel;
        DRAMSim::NumpyBurstType weight, input;
        std::vector<DRAMSim::BurstType> result;
        unsigned rows, cols, baseRow;
        Matrix(std::shared_ptr<DRAMSim::MultiChannelMemorySystem>,unsigned,
               unsigned,unsigned,unsigned);
    };
    struct Request {
        uint64_t address;
        DRAMSim::BurstType *data;
        bool write;
    };
    struct Update {
        uint64_t address;
        uint16_t mask;
        DRAMSim::BurstType oldWord,newWord;
    };
    std::shared_ptr<DRAMSim::MultiChannelMemorySystem> mem_;
    unsigned channels_,nextRow_=0;
    std::unordered_map<std::string,std::unique_ptr<Matrix>> matrices_;
    Matrix *active_=nullptr;
    std::vector<Update> updates_;
    std::ostringstream functionalLog_;
    unsigned operation_=0,stage_=0;
    bool validResult_=false,hasRmwReads_=false;
    std::vector<Request> requests_;
    size_t issued_=0;
    double issueBytesPerCycle_=0;
    uint64_t mergeWaitCycles_=0,mergeReadyCycle_=0;
    void queueRequests(std::vector<Request>);
    void issueRequests();
    uint64_t phaseStart_=0;
    std::vector<uint64_t> cycles_={0,0,0,0,0,0};
    uint64_t address(const Matrix &,uint64_t word) const;
    std::vector<Update> buildUpdates(const Matrix &,const std::vector<uint64_t> &,
                                     const std::vector<uint16_t> &,
                                     const std::vector<uint16_t> &) const;
    void mergeUpdates();
    void ensureIdle() const;
  public:
    TensorBackend(std::shared_ptr<DRAMSim::MultiChannelMemorySystem>,unsigned channels);
    void load(const std::string &,unsigned rows,unsigned cols,
              const std::vector<uint16_t> &weights, double bytesPerCycle=0);
    void run(const std::string &,const std::vector<uint16_t> &inputs);
    void update(const std::string &,const std::vector<uint64_t> &words,
                const std::vector<uint16_t> &masks,const std::vector<uint16_t> &values,
                double bytesPerCycle=0,uint64_t mergeWaitCycles=0);
    // Ideal oracle: performs identical masked data transformation at zero time.
    void idealUpdate(const std::string &,const std::vector<uint64_t> &words,
                     const std::vector<uint16_t> &masks,const std::vector<uint16_t> &values);
    bool poll();  // enqueue a next stage only AFTER actual transactions drain
    bool busy() const { return operation_!=0; }
    const std::vector<uint64_t> &cycles() const { return cycles_; }
    std::vector<uint16_t> result() const;
    unsigned allocatedRows() const { return nextRow_; }
    std::vector<uint64_t> physicalAddresses(const std::string& id,
                                            const std::vector<uint64_t>& words) const {
        ensureIdle();
        const auto& matrix = *matrices_.at(id);
        std::vector<uint64_t> result;
        result.reserve(words.size());
        for (const auto word : words) result.push_back(address(matrix, word));
        return result;
    }
    void clear(); // calibration reset only; disallowed while requests are pending
};
