# LLM-PTP 实验代码

本仓库存放 LLM-PTP 的实验实现、分析脚本、运行配置和代码测试。实验输出在 Ubuntu 原实验目录及 Windows 的本地结果归档中查看。

## 查数据与复图

实验数据单独存放在 `LLM-PTP-data.zip` 中。校验可直接读取 ZIP，绘图需要先将它解压到仓库根目录。解压后应能看到 `data/manifest.csv`、`data/experiments/` 和 `data/iccd/`。实验编号在代码和数据两边一一对应。

在仓库根目录运行以下命令。前两行只依赖 Python 3.11 或更新版本的标准库，分别检查压缩包与已解压的数据。

```bash
python -B verify_data.py --archive /path/to/LLM-PTP-data.zip
python -B verify_data.py
```

`verify_data.py` 逐文件计算 SHA-256 并核对历史输入映射，检查 AS/AV 端点、四种放置策略的时延加和及两组调度收益，再用逐步写入记录和各通道的 K 字数复核布局结果。数据包中的 `README.md` 给出了论文图表对应的输入文件。

在独立的绘图环境中使用 NumPy、Matplotlib 和 Node.js 的 pdf-lib。下列安装命令只需在缺少依赖时运行。

```bash
python -m pip install -r figures/requirements.txt
npm install --prefix figures --ignore-scripts --no-package-lock
python -B figures/draw.py
node figures/layout.cjs
```

`figures/draw.py` 读取归档结果，用 `figures/panels.py` 中的分组、时延检查和绘图函数生成图 2、8、9、11，保存在 `build/plots/`。要单独绘制一张，可指定 `--only motivation`、`horizontal`、`ablation` 或 `convergence`。排版前需备齐四张图。

`figures/layout.cjs` 在四张新图和两张既有 PDF 上调整子图标题与图例，输出至 `build/figures/`。图 6 和 12 的输入是 `data/iccd/` 的原版矢量图。脚本会核对输入版本、图块及文字位置标记。替换字体或改变图形尺寸后，需重新核对坐标。

## 目录与入口

| 目录 | 入口与作用 |
|---|---|
| [01 动机实验](experiments/01-motivation/source) | `layout-preparation/scripts/run_m1_grid.py` 组织上下文、带宽和批大小扫描。`kv-layout/scripts/run_m3_layout_b8.py`、`run_m3_llama_batches.py` 成对运行 KV 布局。`frozen-baseline/` 保留这些实验的模型和运行框架。 |
| [02 迭代次数](experiments/02-scheduler-convergence/source) | `scripts/run_r2c2_stability_control_pipeline.py` 组织固定 PIM 观测，`scripts/analyze_r2c2_stability_control.py` 根据滑动窗口计算 EMA 确认点。`scripts/run_r2c2_closedloop_recover.py` 运行固定放置和在线策略。 |
| [03 机制消融和 HBM2 比较](experiments/03-mechanism-ablation/source) | `factorial/run_matrix.py` 组织 ATU、反馈、重映射的开关组合。`feedback/` 保留链路争用驱动。`hbm2-placement/run-fast-arm.sh` 定义 GPU-only、PAISE、AttAcc 固定放置与 LLM-PTP 四臂。`audit-hbm2.py` 检查输入和时延分项。 |
| [04 调度改进](experiments/04-scheduling-extension/source) | `scheduling-scale-20261122-3B8ksf/native-profile.py` 采样成本，`choose-dual-prefix.py` 规划布局。在 `scheduling-native-20261123-7pudSb/` 中，`guarded_cost.py` 核算成本，`guarded_dispatch.py` 使用输出长度与容量决定是否采用冻结前缀。 |
| [05 机制验证与按次评分](experiments/05-journal-validation) | `native.py` 与 `gate_native.py` 运行原生对照，`feedback.py` 和 `summarize.py` 处理反馈与时延结果。`area.py` 和 `build_area.sh` 对应 CACTI 估算。 |
| [06 反馈边界](experiments/06-original-B-ablation) | `selection.py` 固定对照条件，`trial.py` 记录逐步选择，`verify.py` 核对配对结果。 |
| [07 三机制消融](experiments/07-joint-ABC-ablation) | `dla.py` 与 `trial.py` 在同一标定下切换地址转换、反馈调度和重映射，`verify.py` 复核八组结果。 |
| [08 轨迹加权](experiments/08-trace-weighted-ABC) | `receive.py` 核对输入，`tape.py`、`traffic.py` 和 `sim.py` 组织到达与流量回放，`audit.py` 核对统计。 |
| [09 链路竞争](experiments/09-ABC-contention-sweep) | `design.py` 选择竞争强度，`native.py` 运行对照，`summarize.py` 分别统计解码、整请求和共同完成时间。 |
| [10 K 写入分布](experiments/10-k-write-distribution) | `jobs.txt` 指定模型、批大小、容量、区间和种子。`probe.py` 采样每次追加的通道与存储体计数。 |
| [11 K 布局演化](experiments/11-k-layout-growth) | `measure.py` 和 `probe.py` 统计有效 K 字数，`verify.py` 按长度计算通道与存储体的总体变异系数。 |
| [模拟器运行模块](simulator) | `factorial-hbm2-runtime` 对应消融和 HBM2 横向对比。`pinned-hbm2` 保留原生 ATU、重映射分项使用的版本。`scheduling-runtime` 包含冻结前缀调度调用的模型和反馈模块。`patches/model-stages.patch` 记录模型分段调用的改动。 |

运行器读取工况及检查点，选择 GPU 或 PIM 路径，调用原生库执行注意力算子，再由分析脚本读取分段账本。整请求与解码指标采用各自的计时边界。对配置为每秒 `1.2e12` ticks 的运行，时延毫秒值为 ticks 除以 `1.2e9`。

## 在 Ubuntu 检查与构建

工作目录 `/home/lizr/workspace/LLM-PTP-experiment-code`。使用项目已有的研究 Python、CMake 和 C++ 编译器。以下单元测试使用合成的延迟序列检查 EMA、窗口和阈值逻辑。

```bash
cd /home/lizr/workspace/LLM-PTP-experiment-code
python_bin=/home/lizr/software/venvs/research-base/bin/python
"$python_bin" -B -m unittest discover -s experiments/02-scheduler-convergence/source/tests -v
```

`simulator/CMakeLists.txt` 接受现有的 PIMSimulator 源码路径，并构建实验调用的 `libpaise_study.so`。下面的路径对应正式 HBM2 研究所用的既有源码快照。换环境时，通过 `simulator/upstream/sources.json` 和本人原实验记录核对所需版本。集成 gem5 与独立 PIMSimulator 的基础提交均已记在该配置中。

```bash
pim_root=/home/lizr/projects/PAISE/results/reproduction-active-output-20261117/source-pinned-b8/vendor/gem5-pim/ext/pimsim/PIMSimulator
cmake -S simulator -B build-hbm2 -DPIM_ROOT="$pim_root" -DLLMPTP_RUNTIME=factorial-hbm2-runtime
cmake --build build-hbm2 --target paise_study --parallel 4
"$python_bin" -c 'import ctypes; ctypes.CDLL("./build-hbm2/libpaise_study.so")'
```

PIMSimulator 是外部源码依赖，请使用现有授权副本。gem5、内置 PIM 后端和现有研究构建在各自原位置继续使用。工作负载权重、标定输入与已生成的检查点也从原实验环境读取。

## 复跑和排查

1. 根据上表找到对应运行器与 `configs/`。原始驱动保留了历史 Ubuntu 运行环境的路径和固定参数。复跑前核对工况、批大小、上下文、输出步数、种子以及 PIM 配置。
2. 用 `--help` 检查 Python 入口参数。对 shell 驱动核对开头的项目、模型、库和检查点路径。选择新输出目录，再用分析脚本读取本轮生成的 CSV 和 JSON。
3. 若出现 `Missing pinned PIMSimulator` 或 `PIMKernel.cpp` 缺失，先查看 `PIM_ROOT` 以及对应补丁版本。若日志显示找不到数据或显式命令脚本里的校验值不一致，回查该轮运行记录及当时用的模拟库，按原实验分别核对权重与运行配置。
4. 构建成功能确认桥接库存在且可加载。论文中的端到端性能来自独立的完整仿真成对运行。

## 原生运行环境

01–04 与模拟器代码沿用首次发布的归档。05–11 的 `src/` 保留各次 Ubuntu 实验的运行与分析脚本。`checks/` 存放方案与依赖校验值，05 的 `configs/` 给出 GPU 和 HBM2-PIM 配置。原始输出和派生表随独立数据包提供。

原生驱动依赖已有的 PAISE 工程、模拟器、模型文件和历史标定输入。05–09 的入口为各自的 `src/reproduce.sh`。在原始运行目录中可指定 `verify` 复核已有记录，或在环境与资源满足要求时指定 `fresh` 新建实验。08、09 还会读取原工程保存的 Git 状态和依赖清单。10、11 的 `src/replay.sh` 直接启动新测量。调用原生脚本时使用绝对路径，先检查工作目录、模型、库和剩余空间。仅核对论文用到的数据和图时，使用仓库根目录的 `verify_data.py` 与 `figures/` 即可。
