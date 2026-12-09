#include "study_memory.h"

#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

using paise::ReadyMemory;
using paise::Timing;
using paise::drain;
using paise::require;
using paise::wait_cycles;

namespace {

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

int main(int argc, char** argv) {
    try {
        require(argc >= 5 && argc <= 8,
                "Usage: atu_stream_probe ROOT FIXTURE OUTPUT MODE [linked] [active-output] [forward]");
        bool linked = false;
        bool active_output = false;
        bool forward = false;
        for (int index = 5; index < argc; ++index) {
            const std::string option = argv[index];
            if (option == "linked" && !linked) linked = true;
            else if (option == "active-output" && !active_output) active_output = true;
            else if (option == "forward" && !forward) forward = true;
            else throw std::runtime_error("Unknown or duplicate probe option");
        }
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
        std::string header;
        require(bool(std::getline(schedule, header)), "Missing fixture header");
        std::istringstream dimensions(header);
        require(bool(dimensions >> rows_k >> cols_k >> rows_v >> cols_v >>
                     steps >> link_bytes_per_cycle), "Malformed fixture header");
        // Previously saved B8 fixtures omit this logical masked-value count.
        size_t update_values = 96 * 64;
        dimensions >> update_values;
        require(link_bytes_per_cycle > 0.0 && update_values > 0, "Invalid fixture resources");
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
                        payload = expand_masked_words(payload, masks, update_values);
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
                    const auto physical_rows = id == "as" ? rows_k : rows_v;
                    const auto selected = active_output ?
                        read_array<uint32_t>(path + "-output-rows") : std::vector<uint32_t>{};
                    memory->select_output(physical_rows, selected);
                    if (!stock)
                        memory->begin_query(t, templates, lanes, gated,
                                            linked ? link_bytes_per_cycle : 0.0,
                                            forward, id == "av");
                    backend.run(id == "as" ? "k" : "v", input);
                    if (!stock) memory->end_query();
                    drain(backend, *memory);
                    const auto& cycles = backend.cycles();
                    const auto words = memory->take_output(backend);
                    std::cout << "OUTPUT_WORDS " << step << " " << id << " "
                              << memory->output_words() << "\n";
                    uint64_t link_readback = 0;
                    if (forward) {
                        std::cout << "FORWARD " << step << " " << id << " "
                                  << memory->staged_templates() << " " << memory->staged_reads()
                                  << " " << memory->bypassed_words()
                                  << " " << memory->zero_forwarded_words() << "\n";
                    }
                    if (linked) {
                        std::cout << "INGRESS_READY " << step << " " << id << " "
                                  << memory->last_link_ready_cycle() << "\n";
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
