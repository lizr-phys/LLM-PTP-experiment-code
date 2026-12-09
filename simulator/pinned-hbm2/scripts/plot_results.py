#!/usr/bin/env python3
"""Plot actual backend logs or M1 result files; never create synthetic results."""
import argparse,csv,html,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--backend-log",type=Path);g.add_argument("--m1-runs",type=Path,nargs="+")
    p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    out=a.output_dir.resolve()
    if not out.is_relative_to(ROOT):p.error("Keep outputs inside PAISE")
    rows=[]
    if a.backend_log:
        for line in a.backend_log.read_text().splitlines():
            marker=line.find("RESULT {")
            if marker<0:continue
            result=json.loads(line[marker+7:])
            if "layout" in result and result.get("passed"):
                rows.append(dict(label=result["layout"],load=result["load_cycles"],
                    kernel=result["compute_cycles"],read=result["read_cycles"]))
        ylabel="Backend cycles (1 ns each)";scope="IB-GEMV diagnostic: not LLM speedup"
    else:
        for run in a.m1_runs:
            result=json.loads((run/"result.json").read_text())
            execution=json.loads((run/"execution.json").read_text())
            if not execution["completed"] or result["status"]!="executed":raise ValueError("Incomplete run")
            rows.append(dict(label=result["mode"]+"/"+result["hardware"]["name"],
                decode_ms=result["timing"]["simulated_seconds"]*1000))
        ylabel="Simulated decode milliseconds";scope="Simulated decoding; model and data source are recorded in each result.json"
    if not rows:raise ValueError("No successful measured result to plot")
    out.mkdir(parents=True,exist_ok=True)
    with (out/"plot_data.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fields=list(rows[0])[1:];maximum=max(row[k] for row in rows for k in fields)*1.12
    colors=["#2b6cb0","#dd6b20","#38a169"]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="520" viewBox="0 0 960 520">',
         '<rect width="960" height="520" fill="white"/>',
         '<g font-family="sans-serif" fill="#182231">',
         '<text x="50" y="35" font-size="20">'+html.escape(scope)+'</text>',
         '<text x="50" y="63" font-size="14">'+html.escape(ylabel)+'</text>']
    for i in range(6):
        y=420-i*60
        svg.append(f'<line x1="100" y1="{y}" x2="900" y2="{y}" stroke="#e2e8f0"/>')
        svg.append(f'<text x="85" y="{y+5}" text-anchor="end">{maximum*i/5:.1f}</text>')
    for i,row in enumerate(rows):
        center=100+(i+0.5)*800/len(rows);width=min(60,600/len(rows)/len(fields))
        for j,k in enumerate(fields):
            height=300*row[k]/maximum;x=center+(j-len(fields)/2)*width
            svg.append(f'<rect x="{x}" y="{420-height}" width="{width-4}" height="{height}" fill="{colors[j%3]}"/>')
            svg.append(f'<text x="{x+width/2}" y="{415-height}" text-anchor="middle" font-size="12">{row[k]:.2f}</text>')
        label=row['label']
        if len(rows)>3 and '/' in label:
            mode,hardware=label.split('/',1)
            svg.append(f'<text x="{center}" y="447" text-anchor="middle" font-size="12">'+html.escape(mode)+'</text>')
            svg.append(f'<text x="{center}" y="465" text-anchor="middle" font-size="11">'+html.escape(hardware)+'</text>')
        else:
            svg.append(f'<text x="{center}" y="450" text-anchor="middle">'+html.escape(label)+'</text>')
    for i,k in enumerate(fields):
        svg.append(f'<rect x="{130+i*200}" y="480" width="14" height="14" fill="{colors[i%3]}"/>')
        svg.append(f'<text x="{152+i*200}" y="492">{html.escape(k)}</text>')
    svg.append('</g></svg>');(out/"timing.svg").write_text(''.join(svg))
    (out/"provenance.json").write_text(json.dumps(dict(backend_log=str(a.backend_log),
        m1_runs=[str(r) for r in a.m1_runs or []],scope=scope),indent=2))
    print("PLOT_DIRECTORY="+str(out))
if __name__=="__main__":main()
