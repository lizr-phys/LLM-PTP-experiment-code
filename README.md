# LLM-PTP 实验代码

本仓库存放 LLM-PTP 的实验实现、分析脚本、运行配置和代码测试。实验输出在 Ubuntu 原实验目录及 Windows 的本地结果归档中查看。

## 目录与入口

| 目录 | 入口与作用 |
|---|---|
| [01 动机实验](experiments/01-motivation/source) | `layout-preparation/scripts/run_m1_grid.py` 组织上下文、带宽和批大小扫描。`kv-layout/scripts/run_m3_layout_b8.py`、`run_m3_llama_batches.py` 成对运行 KV 布局。`frozen-baseline/` 保留这些实验的模型和运行框架。 |
| [02 迭代次数](experiments/02-scheduler-convergence/source) | `scripts/run_r2c2_stability_control_pipeline.py` 组织固定 PIM 观测，`scripts/analyze_r2c2_stability_control.py` 根据滑动窗口计算 EMA 确认点。`scripts/run_r2c2_closedloop_recover.py` 运行固定放置和在线策略。 |
| [03 机制消融和 HBM2 比较](experiments/03-mechanism-ablation/source) | `factorial/run_matrix.py` 组织 ATU、反馈、重映射的开关组合。`feedback/` 保留链路争用驱动。`hbm2-placement/run-fast-arm.sh` 定义 GPU-only、PAISE、AttAcc 固定放置与 LLM-PTP 四臂。`audit-hbm2.py` 检查输入和时延分项。 |
| [04 调度改进](experiments/04-scheduling-extension/source) | `scheduling-scale-20261122-3B8ksf/native-profile.py` 采样成本，`choose-dual-prefix.py` 规划布局。在 `scheduling-native-20261123-7pudSb/` 中，`guarded_cost.py` 核算成本，`guarded_dispatch.py` 使用输出长度与容量决定是否采用冻结前缀。 |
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

此发布快照来自本地实验归档提交 `e9f3f5c`。Python 和 C++ 运行模块沿用对应快照，新的原生构建入口将模拟器依赖路径显式化。GitHub 的首次提交只覆盖本目录的源码与配置。
