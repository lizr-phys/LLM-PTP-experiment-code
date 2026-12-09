#!/usr/bin/env python3
"""Read existing evidence only; never launch a simulation or change raw results."""
import argparse
import csv
import hashlib
import html
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paise.motivation import m1_measure

M1_FIELDS = [
    ("case", "实验编号", "同一行对应一个实验条件"),
    ("model", "模型", "GPT-2-small完整12层"),
    ("mode", "执行模式", "本CSV为固定AS+AV卸载的PAISE路径"),
    ("input_length", "输入token数", "开始decode时的上下文长度"),
    ("output_length", "生成token数", "时间覆盖全部4个decode token"),
    ("batch", "批大小", "同时处理的序列数"),
    ("hardware", "硬件配置名", "512/256指GPU有效内存带宽GB/s"),
    ("offload_policy", "卸载策略", "as_av把注意力打分和加权求和固定放到PIM"),
    ("pim_kv_capacity", "PIM预留KV容量", "token；本轮全部1024，不能与有效长度混淆"),
    ("data_kind", "数据类型", "现有GPT-2预训练权重，固定种子输入token"),
    ("decode_ms", "PAISE总解码时间", "ms；三种颜色加其他工作，不含初始化/prefill"),
    ("broad_gpu_adaptation_ms", "三色适配相关时间合计", "ms；包含融合kernel中的必要计算"),
    ("broad_gpu_adaptation_fraction", "三色合计占PAISE总时间", "原始0到1；乘100才是百分数"),
    ("standalone_layout_ms", "蓝色：独立布局处理", "ms；输入打包和KV索引整理，不等于所有纯布局成本"),
    ("standalone_layout_fraction", "蓝色占PAISE总时间", "原始0到1；不是占GPU-only时间"),
    ("fused_output_ms", "红色：输出归约及整理", "ms；合并PIM部分和，再整理输出；不能全部省略"),
    ("fused_masked_update_ms", "黄色：KV保留及合并写回", "ms；保留同一打包字的旧元素，再合并新KV"),
    ("pure_layout_total_identifiable", "能否单独识别全部纯布局成本", "False表示不能；不是正确性检查失败"),
    ("definition", "统计定义", "融合kernel不按任意比例拆成算术/布局"),
    ("source_run", "原始PAISE运行目录", "Ubuntu权威记录；包含result.json和operators.csv"),
    ("result_sha256", "结果文件SHA256", "核对result.json是否变化"),
    ("operators_sha256", "算子流水SHA256", "核对operators.csv是否变化"),
]

def load(path):
    return json.loads(Path(path).read_text())

def rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_csv(path, header, data):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(data)

def table(header, data):
    def cell(value):
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value)
    return '<div class="scroll"><table><thead><tr>' + ''.join(
        '<th>' + html.escape(str(x)) + '</th>' for x in header
    ) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(
        '<td>' + html.escape(cell(x)) + '</td>' for x in line
    ) + '</tr>' for line in data) + '</tbody></table></div>'

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    study, out = args.study_dir.resolve(), args.output_dir.resolve()
    if out.exists():
        raise SystemExit("Use a new output directory; existing records are preserved")
    index = load(study / "latest-analysis.json")
    analysis = Path(index["directory"])
    state = load(study / "study.json")
    raw_m1, raw_m3 = rows(analysis / "m1.csv"), rows(analysis / "m3.csv")
    out.mkdir(parents=True)
    raw_dir = out / "raw"
    raw_dir.mkdir()
    provenance = []
    def copy_source(path, name):
        dest = raw_dir / name
        shutil.copyfile(path, dest)
        assert digest(path) == digest(dest)
        provenance.append(dict(source=str(path), copy=str(dest.relative_to(out)), sha256=digest(path)))
    copy_source(analysis / "m1.csv", "m1.csv")
    copy_source(analysis / "m3.csv", "m3.csv")
    cases, all_tokens = [], []
    labels = {"gpt2-s128": "A 基准", "gpt2-s512": "B 长输入", "gpt2-half": "C 半带宽"}
    for raw in raw_m1:
        key = raw["case"]
        entry = state["cases"][key]
        run, gpu = Path(entry["paise"]), Path(entry["gpu_only"])
        measured, tokens, events = m1_measure(run)
        for field in ("decode_ms", "broad_gpu_adaptation_ms", "broad_gpu_adaptation_fraction",
                      "standalone_layout_ms", "standalone_layout_fraction", "fused_output_ms", "fused_masked_update_ms"):
            assert math.isclose(measured[field], float(raw[field]), rel_tol=1e-12, abs_tol=1e-12), (key, field)
        assert digest(run / "result.json") == raw["result_sha256"]
        assert digest(run / "operators.csv") == raw["operators_sha256"]
        comparison = load(entry["comparison"])
        assert comparison["passed"] and comparison["pim_reference"]["passed"]
        assert comparison["checks"]["tokens"]["equal"]
        r, g = load(run / "result.json"), load(gpu / "result.json")
        assert r["timing"]["tick_hz"] == g["timing"]["tick_hz"]
        hz = r["timing"]["tick_hz"]
        gpu_ms = g["timing"]["simulated_ticks"] / hz * 1000
        for name, path in (("paise-result.json", run/"result.json"), ("gpu-result.json", gpu/"result.json"),
                           ("operators.csv", run/"operators.csv"), ("comparison.json", Path(entry["comparison"]))):
            copy_source(path, key + "-" + name)
        cases.append(dict(key=key, label=labels[key], raw=raw,
            gpu_ms=gpu_ms, paise_ms=measured["decode_ms"],
            gpu_ticks=g["timing"]["simulated_ticks"], paise_ticks=r["timing"]["simulated_ticks"], tick_hz=hz,
            bandwidth=r["hardware"]["gpu"]["memory_bandwidth_GBs"], correctness="通过：FP16独立参考及GPU token一致",
            standalone_ms=measured["standalone_layout_ms"], output_ms=measured["fused_output_ms"],
            masked_ms=measured["fused_masked_update_ms"], broad_ms=measured["broad_gpu_adaptation_ms"],
            other_ms=measured["decode_ms"]-measured["broad_gpu_adaptation_ms"],
            source_gpu=str(gpu), source_paise=str(run)))
        all_tokens.extend(dict(case=key, **row) for row in tokens)
    assert len(cases) == 3
    m3 = []
    for raw in raw_m3:
        assert raw["independent_fp16_bitwise_passed"] == raw["layouts_bitwise_equal"] == "True"
        hz = float(raw["tick_hz"])
        line = dict(raw=raw, context=int(raw["context_length"]),
            phase="连续decode" if raw["continuous_decode_member"] == "True" else "prefill前缀检查点",
            default_pim_ms=int(raw["static_pim_service_ticks"])/hz*1000,
            reference_pim_ms=int(raw["balanced_pim_service_ticks"])/hz*1000,
            default_token_ms=int(raw["static_trace_token_ticks"])/hz*1000,
            reference_token_ms=int(raw["balanced_trace_token_ticks"])/hz*1000)
        line["pim_difference_pct"] = float(raw["slowdown"])*100
        line["token_difference_pct"] = float(raw["trace_token_slowdown"])*100
        assert math.isclose(line["pim_difference_pct"], (line["default_pim_ms"]/line["reference_pim_ms"]-1)*100, abs_tol=1e-10)
        m3.append(line)
    headers = ["实验组", "输入token", "GPU带宽GB/s", "GPU-only总时间ms", "固定AS+AV总时间ms", "PAISE多花ms", "比GPU-only慢%"]
    totals = [[c["label"], int(c["raw"]["input_length"]), c["bandwidth"], c["gpu_ms"], c["paise_ms"],
               c["paise_ms"]-c["gpu_ms"], (c["paise_ms"]/c["gpu_ms"]-1)*100] for c in cases]
    colors_header = ["实验组", "蓝色ms", "红色ms", "黄色ms", "三色合计ms", "其他工作ms", "PAISE总时间ms", "三色占PAISE%"]
    colors = [[c["label"], c["standalone_ms"], c["output_ms"], c["masked_ms"], c["broad_ms"],
               c["other_ms"], c["paise_ms"], c["broad_ms"]/c["paise_ms"]*100] for c in cases]
    m3_header = ["已有KV长度", "数据来源", "默认PIM服务ms", "分散参考PIM服务ms", "默认相对参考差%", "默认全层token ms", "参考全层token ms", "默认全层相对差%"]
    m3_values = [[m["context"],m["phase"],m["default_pim_ms"],m["reference_pim_ms"],m["pim_difference_pct"],m["default_token_ms"],m["reference_token_ms"],m["token_difference_pct"]] for m in m3]
    bank_header = ["已有KV长度", "默认K峰均比", "参考K峰均比", "默认V峰均比", "参考V峰均比"]
    banks = [[m["context"]]+[float(m["raw"][k]) for k in ("static_k_imbalance","balanced_k_imbalance","static_v_imbalance","balanced_v_imbalance")] for m in m3]
    save_csv(out/"M1-总时间对照.csv", headers, totals)
    save_csv(out/"M1-三种颜色.csv", colors_header, colors)
    save_csv(out/"M1-原始字段中文说明.csv", ["原始列名","中文含义","单位及读法"], M1_FIELDS)
    save_csv(out/"M1-逐token.csv", ["实验编号","第几个decode token","源token编号","已有KV长度","总时间ms","输入布局ms","KV索引ms","输出归约整理ms","KV合并ms","三色占PAISE%"],
        [[t["case"],t["token"]+1,t["token"],t["context_length"],t["total_ms"],t["input_layout_ms"],t["kv_index_layout_ms"],t["fused_output_reduction_layout_ms"],t["fused_masked_update_ms"],t["broad_gpu_adaptation_fraction"]*100] for t in all_tokens])
    save_csv(out/"M3-时间对照.csv", m3_header, m3_values)
    save_csv(out/"M3-bank分布.csv", bank_header, banks)
    payload = dict(source_analysis=str(analysis), source_head=None, cases=cases, tokens=all_tokens,
                   raw_m1=raw_m1, raw_m3=raw_m3, m1_dictionary=M1_FIELDS, m3=m3, provenance=provenance)
    import subprocess
    payload["source_head"] = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    (out/"source-data.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
    blocks = ["<h1>M1和M3原始表格读本</h1><p>所有时间来自已完成的仿真。M1每行是完整12层、生成4个token的总时间。batch=1，seed=7，KV预留1024。初始化与prefill不计入主表。</p>",
        "<h2>1. 先比较完成同一工作要多久</h2>"+table(headers,totals),
        "<p>最后一列=(固定AS+AV总时间−GPU-only总时间)÷GPU-only总时间×100。正数表示PAISE更慢。当前是固定卸载实验，不是自动静态调度器的端到端输出。</p>",
        "<h2>2. 原图三种颜色：都占PAISE总时间的多少</h2>"+table(colors_header,colors),
        '<p><b class="blue">蓝色</b>：把GPU的数据打包成PIM要的形状，并算好KV的位置。<b class="red">红色</b>：把PIM算出的部分和加起来，再整理为GPU可接着使用的输出。<b class="yellow">黄色</b>：更新KV时保留旧元素，把新元素合并写回。</p>',
        "<p>蓝色是独立布局kernel；红、黄还含必要算术和正确更新。因此三色合计是适配相关kernel时间，不能等同全部可消除的纯搬运。三色+其他=总时间；原图未画出的其他工作也占时间。</p>",
        "<h2>3. 为什么这一组PAISE更慢</h2><p>本轮是小batch、短输出，AS/AV固定卸载；kernel还扫描完整1024预留空间。要比较GPU省下的AS/AV成本与PIM计算、传输、同步和GPU适配的全部新增成本。不能只看PIM能不能算。原文也讨论小batch注意力卸载可能不划算。当前静态调度审计选择GPU，三组AS/AV没有实质失配。当前GPU资源模型、PIM容量及部分时序与论文设备不同，结果只说明当前模拟设置下固定卸载不划算，不能证明原论文方法整体失败，也不能声称已经重现论文加速。</p>",
        "<h2>4. M3：存放不均匀，有没有真的让计算变慢</h2><p>把KV看成分给多名工人的资料。峰均比高表示最满的bank放得多，但只有它拖慢实际完成时间，才是性能问题。两种布局使用相同数据、容量和kernel几何；参考只作合法行/tile分散，并计入新增索引适配成本。</p>"+table(bank_header,banks)+table(m3_header,m3_values),
        "<p>差值=(默认−参考)÷参考×100。正值：默认更慢；负值：默认更快。PIM服务只含PIM执行、传输和同步；全层token还含普通GPU算子与GPU适配。32/64/128/256是prefill快照，512/513/514/515才是4个连续decode点。</p><p>预设判据是默认布局持续3个检查点至少慢5%。本轮没有满足。256处PIM服务单点慢约5.97%，但全层token仍快约1.44%，不能叫端到端退化。默认K峰均比随有效长度增加反而下降；当前kernel扫描完整预留空间，有效数据分布不均不一定变成执行负担。</p>",
        "<h2>5. 每个原始字段的意思</h2>"+table(["原始M1列名","中文含义","单位与读法"], M1_FIELDS),
        "<details><summary>M1未经改写的原始记录（可横向滚动）</summary>"+table(list(raw_m1[0]),[list(r.values()) for r in raw_m1])+"</details>",
        "<details><summary>M3未经改写的原始记录（可横向滚动）</summary>"+table(list(raw_m3[0]),[list(r.values()) for r in raw_m3])+"</details>",
        '<h2>6. 文件来源</h2><p>raw/保留原始CSV、算子流水和两侧结果文件。source-data.json保存提取值及SHA256。Llama本轮PAISE超时，无完整结果，因此没有填零或混入表格。当前结论不是原论文性能复现。</p>'
        +table(["原始文件","本读本中的副本","SHA256"],[[p["source"],p["copy"],p["sha256"]] for p in provenance])]
    style = "body{font:17px/1.65 'Microsoft YaHei','Noto Sans CJK SC',sans-serif;max-width:1280px;margin:32px auto;padding:0 24px;color:#1d2939}h1{font-size:28px}h2{font-size:22px;margin-top:38px}table{border-collapse:collapse;width:100%;font-size:15px}th{background:#234061;color:white;text-align:left}td,th{padding:11px 12px;border-bottom:1px solid #dce2e8;vertical-align:top;white-space:nowrap}tbody tr:nth-child(even){background:#f5f7fa}.scroll{overflow:auto;margin:16px 0}.blue{color:#287bb5}.red{color:#bd3b3b}.yellow{color:#8c6300}details{margin:18px 0}summary{cursor:pointer}p{max-width:1100px}"
    (out/"开始读表.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>M1和M3原始表格读本</title><style>'+style+'</style>'+''.join(blocks)+'</html>',encoding="utf-8")
    (out/"verification.json").write_text(json.dumps(dict(status="passed",m1_cases=len(cases),m1_decode_tokens=len(all_tokens),m3_checkpoints=len(m3),source_hashes_verified=True,exclusive_decode_ledger_verified=True,numerical_comparisons_verified=True,new_simulations=0),ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(dict(output=str(out),m1_cases=len(cases),m3_points=len(m3),status="passed",new_simulations=0),ensure_ascii=False))

if __name__ == "__main__":
    main()
