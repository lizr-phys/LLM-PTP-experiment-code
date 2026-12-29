# LLM-PTP

LLM-PTP coordinates GPU and processing-in-memory execution during LLM inference. This repository contains the experiment drivers, timing models, scheduling policies and analysis scripts for address translation, feedback-based placement and online KV remapping.

[Experiment data](https://github.com/lizr-phys/LLM-PTP-experiment-code/releases/tag/v1.0.0) · [File checksums](SHA256SUMS) · [Figure scripts](figures) · [Simulator integration](simulator)

## Reproduce the figures

Run these commands at the repository root with Python 3.11 or later. The data installer and verifier use only the standard library. The default download is about 23 MB and includes the tables, traces and figure inputs.

```bash
python fetch_data.py
python verify_data.py --core
```

Install the plotting dependencies in an isolated environment. The reference plots used Python 3.13.7, NumPy 2.3.5, Matplotlib 3.10.8, Node.js 24 and pdf-lib 1.17.1.

```bash
python -m pip install -r figures/requirements.txt
npm install --prefix figures --ignore-scripts --no-package-lock
python figures/draw.py
node figures/layout.cjs
```

The Python script draws Figures 2, 8, 9 and 11 in `build/plots/`. The Node.js script places the subfigure captions below the plots and writes six PDFs to `build/figures/`. It uses the original vector graphics for Figures 6 and 12. Keep the original PDFs and plotting dimensions when running this step.

## Full data and verification

Use the following commands to add the numerical arrays and verify all files. Allow approximately 2.3 GB for downloads and 2.8 GB for extracted files. The installer checks the SHA-256 of each archive before extracting it and leaves existing, matching files in place.

```bash
python fetch_data.py --all
python verify_data.py
```

For offline installation, save the ZIP assets from the release in one folder and run `python fetch_data.py --all --from-dir /path/to/downloads`. Alternatively, extract each archive at the repository root so that all files share a single `data/` directory. To check downloaded archives directly, run `python verify_data.py --archive /path/to/LLM-PTP-data-core.zip`. Add `--core` to check only the core package.

The verifier checks the file manifest and 189 historical input mappings. It then checks 504 AS/AV convergence endpoints, four HBM2 timing ledgers, 14 paired scheduling comparisons, 3,968 K-write steps and 3,076 channel distributions. The full manifest covers 3,111 files. The core includes 3,049 of them. See `data/README.md` for the input files associated with each figure and table.

The data include original run records, derived summaries, failed runs and diagnostic controls. The retained records for Figures 6, 7, 10 and 12 are the original PDF and SVG artwork. The corresponding pointwise measurements and the source energy logs for Table VIII were unavailable.

## Experiment guide

The study numbers below match `data/experiments/`. Studies 01–04 keep their drivers under `source/`. Studies 05–11 keep them under `src/`.

| Study | Entry points and purpose |
|---|---|
| [01 · Motivation](experiments/01-motivation) | `run_m1_grid.py` varies context length, bandwidth and batch size. The M3 scripts compare KV layouts using matched inputs. |
| [02 · Convergence](experiments/02-scheduler-convergence) | `run_r2c2_stability_control_pipeline.py` collects fixed-PIM observations. `analyze_r2c2_stability_control.py` computes the EMA confirmation counts. `run_r2c2_closedloop_recover.py` compares fixed and online placement. |
| [03 · Mechanism ablation](experiments/03-mechanism-ablation) | `factorial/run_matrix.py` selects the three mechanism switches. `hbm2-placement/run-fast-arm.sh` runs the four-way comparison on a common HBM2-PIM configuration. |
| [04 · Scheduling](experiments/04-scheduling-extension) | `native-profile.py` samples costs, `choose-dual-prefix.py` plans placement and `guarded_dispatch.py` checks length and capacity before admitting a frozen prefix. |
| [05 · Journal validation](experiments/05-journal-validation) | `native.py` and `gate_native.py` run native controls. `feedback.py` audits scoring and replay. `area.py` estimates tiled SRAM costs with CACTI. |
| [06 · Feedback controls](experiments/06-original-B-ablation) | `selection.py` sets thresholds from prior observations. `trial.py` records decisions. `verify.py` checks paired events. |
| [07 · Joint ablation](experiments/07-joint-ABC-ablation) | `trial.py` evaluates all eight combinations of address translation, feedback and remapping under a shared calibration. |
| [08 · Trace weighting](experiments/08-trace-weighted-ABC) | `receive.py` checks trace inputs. `traffic.py`, `tape.py` and `sim.py` model arrivals, background load and decoder service. |
| [09 · Link contention](experiments/09-ABC-contention-sweep) | `design.py` sets the contention levels. `native.py` runs each control. `summarize.py` reports decoding, request and joint completion times. |
| [10 · K writes](experiments/10-k-write-distribution) | `jobs.txt` specifies model, batch, capacity, positions and seed. `probe.py` records channel and bank activity for each append. |
| [11 · K layout growth](experiments/11-k-layout-growth) | `measure.py` records valid K words. `verify.py` calculates the population coefficient of variation across channels and banks. |

For runs configured at 1.2 trillion ticks per second, divide ticks by 1.2 billion for milliseconds. Keep the timing boundaries for decoding, full requests and individual operators separate. Studies 05 and 09 use different baselines and workloads. Use the paired rows within each study for performance comparisons.

## Native simulation

Full native runs require an existing PAISE checkout, the corresponding simulator sources, model files, checkpoints and calibration inputs. The archived drivers retain the paths used in the original Ubuntu environment. See [upstream revisions](simulator/upstream/sources.json) and the study configuration files before changing any paths.

The integration code keeps separate runtime snapshots for the factorial comparison, native kernel measurements and scheduling. To build the bridge, set `PIM_ROOT` to the matching PIMSimulator source directory containing `src/PIMKernel.cpp`. Run the following in a Bash shell with CMake and a C++ compiler.

```bash
cmake -S simulator -B build-hbm2 -DPIM_ROOT="$PIM_ROOT" -DLLMPTP_RUNTIME=factorial-hbm2-runtime
cmake --build build-hbm2 --target paise_study --parallel 4
python -c 'import ctypes; ctypes.CDLL("./build-hbm2/libpaise_study.so")'
```

For studies 05–09, run `src/reproduce.sh verify` in the corresponding native experiment directory to check existing results. The `fresh` option creates a new run. Studies 08 and 09 also check the original checkout state and timing dependencies. For 10 and 11, `src/replay.sh` starts new measurements. Use absolute paths for these drivers. Inspect the workload, seed, context, output length, hardware settings and available disk space before a native run.

Run the scheduling unit tests separately from the simulator.

```bash
python -B -m unittest discover -s experiments/02-scheduler-convergence/source/tests -v
```

## Trace attribution

Study 08 uses two unchanged [Microsoft Azure LLM inference traces](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md), distributed under [CC BY 4.0](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE). The traces contain timestamps and token counts. Please cite Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki and Ricardo Bianchini, *Splitwise: Efficient Generative LLM Inference Using Phase Splitting*, ISCA 2024, when using these traces.
