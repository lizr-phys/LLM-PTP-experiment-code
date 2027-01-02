# LLM-PTP: Coordinating Operator Placement and Data Layout Management for GPU–PIM LLM Decoding

LLM-PTP is a heterogeneous GPU–PIM architecture for LLM decoding. It separates initial key placement from the choice of where to compute attention scores on each call. When both devices hold the keys, the scheduler excludes shared key updates from its latency feedback and retains the cost of returning scores over the interconnect. Both execution paths include key updates in total decoding time.

This repository provides the experimental code, simulator integration, evaluation data and figure generation scripts accompanying the paper.

[Paper results](#paper-results) · [Experiment data](https://github.com/lizr-phys/LLM-PTP-experiment-code/releases/tag/v1.0.0) · [Checksums](SHA256SUMS) · [Native simulation](#native-simulation)

## Reproduce the figures

Run the commands from the repository root in a clean checkout. Python 3.11 or later is sufficient to install and verify the data. The installer checks the 22.5 MB core archive against its SHA-256 digest and extracts the records used by the paper. An existing data directory with a different manifest is left untouched.

```bash
python fetch_data.py
python verify_data.py --core
```

For plotting, use an isolated Python environment and Node.js. The reference environment used Python 3.13.7, NumPy 2.3.5, Matplotlib 3.10.8, Node.js 24 and pdf-lib 1.17.1.

```bash
python -m pip install -r figures/requirements.txt
npm install --prefix figures --ignore-scripts --no-package-lock
python figures/draw.py
node figures/layout.cjs
```

[draw.py](figures/draw.py) plots Figures 2, 3, 7, 10 and 12 from the data in `data/experiments/`. [layout.cjs](figures/layout.cjs) places the panel captions and assembles seven PDFs under `build/figures/`. Figures 8 and 13 use the original vector artwork. Figures 9 and 11 are available directly in `data/iccd/`. Figures 1 and 4–6 are architecture and control diagrams.

## Paper results

The numbers below follow the paper. The directory numbers identify the underlying experiment records. Look for the named files under `data/experiments/` unless a different path is given.

| Paper | Experiment | Data or output |
| --- | --- | --- |
| Fig. 2(a) | [GPU layout preparation](experiments/01-motivation/source/layout-preparation) | `01-motivation/plot/layout-preparation-shares.csv` |
| Fig. 2(b,c) | [Key writes](experiments/10-k-write-distribution) and [key distribution](experiments/11-k-layout-growth) | `bank_counts.npz` for GPT-2-small and `L1536-curve.csv` for Llama2-7B |
| Fig. 3 | [Key remapping with 12 competing transfers](experiments/09-ABC-contention-sweep) | `C-feedback.csv`, `arms.csv` and the two per-call feedback traces |
| Fig. 7, Table IV | [HBM2-PIM system comparison](experiments/03-mechanism-ablation/source/hbm2-placement) | `HBM2-four-way-timing.json` separates prefill, initialization and decoding |
| Figs. 8–9 | Sequence length and output length | `iccd/latency_breakdown.pdf` and `iccd/figure_6.pdf` |
| Table V | [Request latency projections](experiments/05-journal-validation/src/horizontal.py) | `horizontal-replay.csv` and `horizontal-counts.csv` cover 20 shapes and five decoding lengths |
| Fig. 10(a,c), Table VI | [ATU timing](simulator/pinned-hbm2/scripts/run_fig8_ingress_counterparts.py) and [mechanism ablation](experiments/03-mechanism-ablation/source/factorial) | `boundary-sensitivity.json`, `c-direct-service-metrics.json` and `ABC-8-arms.csv` |
| Fig. 10(b), Table VII | [Return-link contention](experiments/09-ABC-contention-sweep/src/summarize.py) | `B-comparison.csv` and `five-scenes.csv` include the [idle](experiments/08-idle-control/src/idle.py) and [16-stream](experiments/07-joint-ABC-ablation/src/trial.py) controls |
| Fig. 11 | PIM memory management | `iccd/figure_7.pdf` |
| Fig. 12, Table VIII | [Feedback convergence](experiments/02-scheduler-convergence) and [prediction error](experiments/05-journal-validation/src/natural.py) | `convergence-504-AS-AV-endpoints.csv` and `iteration-load-summary.csv` |
| Fig. 13 | Per-token latency | `iccd/figure_8.pdf` |
| Table X | [Per-call scheduling](experiments/05-journal-validation/src/feedback.py) | `B-paired.csv`, rows with `arm=B3` and `steps=16` |
| Sections V-D, V-F | [SRAM estimates](experiments/05-journal-validation/src/area.py) and [serialized migration](experiments/05-journal-validation/src/gate_native.py) | `A-cacti.csv` and `C-native-contrasts.csv` |

Figures 8, 9, 11 and 13 carry forward results from the conference paper. The archive retains their PDF and SVG artwork. The original pointwise measurements and the source energy logs for Table IX were unavailable. Table IX covers address adaptation only.

### Figure 3

To redraw just this figure after installing the core data and Python packages, run

```bash
python figures/draw.py --only contention
```

The output is `build/plots/key-remapping-contention.pdf`. The input is the 12-stream row in `data/experiments/09-ABC-contention-sweep/analysis/C-feedback.csv`. At step 25, layer 11, the fixed mapping selects the GPU and the remapped layout selects PIM. Panel (b) reports remapped time minus fixed time. Link waiting increases by 82.90 µs and other costs fall by 53.43 µs, increasing decoding time by 29.47 µs.

### Comparing scheduling policies

- **Algorithm 1** corrects a sequence-wide offloading estimate with layer-wise feedback. In Tables VI–VII, A denotes SRAM-assisted address translation, B denotes Algorithm 1 and C denotes Active/Shadow remapping. Table VII uses GPT-2-small with batch size 4, 896 initial keys and 32 steps. Competing transfers start 2 ms into decoding.
- **Algorithm 2** chooses a device for each attention-score call once the keys are resident. Table X uses GPT-2-small with batch size 8, 768 initial keys and 16 steps. Transfers start at the first step. At 16 streams, per-call scheduling takes 10.7852 ms. The 11.695% reduction uses frozen placement (12.2135 ms) as its reference. Algorithm 1 takes 12.2133 ms in the separate comparison in Section V-H.

These controlled runs use fixed token histories and synthetic return traffic. Compare policies within each workload. Table V projects request time from operator timings. Table IV reports full simulated requests.

## Data verification

The core selection includes 1,535 files and all figure inputs. The verifier checks file digests, the 189 input mappings, 504 convergence endpoints and the timing ledgers. It also checks the first differing device decision in Figure 3 against both feedback traces and recomputes the latency differences.

To include the numerical arrays and checkpoints for the paper, allow about 2.1 GB for downloads and 2.4 GB for the extracted files.

```bash
python fetch_data.py --all
python verify_data.py
```

For offline use, put the archives listed in [SHA256SUMS](SHA256SUMS) in one directory and add `--from-dir /path/to/archives` to the installer command. The core selection requires only `LLM-PTP-data-core.zip`. The installer preserves the contents of each selected file and writes its path and digest to `data/manifest.csv`. The release guide uses earlier figure and table numbers. Use the [paper results](#paper-results) above to locate each result.

## Native simulation

The layout preparation and convergence studies use gem5 with PIMSimulator. The controlled decoding studies run PIMSimulator natively with modeled GPU timing. For runs with 1.2 × 10¹² ticks per second, divide ticks by 1.2 billion for milliseconds. One PIM cycle spans 1,000 ticks.

The [bridge](simulator/CMakeLists.txt) requires Linux, CMake, a C++ compiler and the PIMSimulator tree used by the PAISE integration. Set `PIM_ROOT` to the directory containing `src/tests/PIMKernel.cpp`. Its `PIMKernel` must expose `setWeightRow`, `setChannelInputStride` and `setOutputTileInputStride`. The [upstream revisions](simulator/upstream/sources.json) identify the base sources. The unmodified upstream PIMSimulator revision lacks these extensions.

```bash
cmake -S simulator -B build-hbm2 -DPIM_ROOT="$PIM_ROOT" -DLLMPTP_RUNTIME=factorial-hbm2-runtime
cmake --build build-hbm2 --target paise_study --parallel 4
python -c 'import ctypes; ctypes.CDLL("./build-hbm2/libpaise_study.so")'
```

A native rerun also requires the original PAISE environment, model files, checkpoints and calibration inputs. The drivers retain the original paths and timing assumptions. The files in [fc-extension](experiments/03-mechanism-ablation/source/fc-extension) extend the PAISE runtime and depend on its other modules. The [placement helpers](experiments/05-journal-validation/placement) supply the profiling and replay routines used in Table V.

The figure workflow and the following scheduling tests run independently of the simulator.

```bash
python -B -m unittest discover -s experiments/02-scheduler-convergence/source/tests -v
```
