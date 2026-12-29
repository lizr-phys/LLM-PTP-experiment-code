"""Draw the fixed-length GPU/PIM scheduler flow and export its Mermaid source."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.path import Path as Polyline


HERE = Path(__file__).resolve().parent
REGULAR = FontProperties(fname="C:/Windows/Fonts/Deng.ttf")
BOLD = FontProperties(fname="C:/Windows/Fonts/Dengb.ttf")
INK = "#193249"
MUTED = "#526779"
ARROW = "#496780"
ACCENT = "#226975"
FALLBACK = "#98642C"

LANES = (
    ("offline", "Offline calibration and routing", 3.0, 31.0, "#F2F6FB"),
    ("admission", "Request admission", 38.0, 24.5, "#F5F7F9"),
    ("decode", "Decoding across all layers", 66.2, 30.8, "#F0F7F7"),
)
STYLE = {
    "process": ("#FFFFFF", "#A2B5C7"),
    "active": ("#FFFFFF", "#92B6BB"),
    "decision": ("#E2EEF5", "#638AA5"),
    "approved": ("#E0EFF0", "#659BA0"),
    "legacy": ("#FFF3E6", "#BD8D5D"),
    "table": ("#DFEBF5", "#7194AF"),
}


@dataclass(frozen=True)
class Node:
    lane: str
    x: float
    y: float
    width: float
    height: float
    title: str
    details: tuple[str, ...] = ()
    style: str = "process"


NODES = {
    "calibrate": Node("offline", 18.5, 73.8, 25.0, 8.4, "Profile each device, model, B and C",
                      ("GPU model + PIMSimulator samples",)),
    "enumerate": Node("offline", 18.5, 61.0, 25.0, 9.6, "Enumerate AS and AV placements",
                      ("GPU, full PIM or frozen prefix", "Set PIM capacity and layer count")),
    "estimate": Node("offline", 18.5, 48.0, 25.0, 9.4, "Check capacity and PIM row limits",
                     ("Estimate latency for R steps", "Include layout and decoding")),
    "pays_off": Node("offline", 18.5, 35.6, 24.2, 11.1, "Faster than EMA\nafter overhead?", style="decision"),
    "store_plan": Node("offline", 12.1, 22.25, 10.8, 6.4, "Keep candidate", style="approved"),
    "store_ema": Node("offline", 25.0, 22.25, 10.8, 6.4, "Keep EMA", style="legacy"),
    "route_table": Node("offline", 18.5, 12.2, 25.0, 5.4, "Index by model, B, C and R", style="table"),
    "request": Node("admission", 50.25, 73.8, 19.8, 8.4, "Receive request",
                    ("Read model, B, C and fixed R if known",)),
    "prefill": Node("admission", 50.25, 61.0, 19.8, 8.4, "Run shared prefill",
                    ("Retain the existing KV prefix",)),
    "eligible": Node("admission", 50.25, 48.8, 21.6, 11.2, "Fixed R and an\napproved route?", style="decision"),
    "layout": Node("admission", 50.25, 34.0, 19.8, 8.9, "Place KV as planned",
                   ("Load PIM data and mapping once",), "approved"),
    "ema": Node("admission", 50.25, 21.3, 19.8, 8.9, "Use the EMA policy",
                ("Update cost after PIM completion",), "legacy"),
    "write_kv": Node("decode", 80.9, 73.8, 23.0, 8.4, "Append KV on the GPU",
                     ("Keep the prefix read-only", "Update the full PIM copy as needed"), "active"),
    "as_scores": Node("decode", 80.9, 62.55, 23.0, 8.6, "AS computes scores",
                       ("PIM reads old K, GPU reads new K", "Concatenate both score vectors"), "active"),
    "softmax": Node("decode", 80.9, 51.8, 23.0, 6.6, "Apply softmax once", style="active"),
    "av_values": Node("decode", 80.9, 41.0, 23.0, 8.6, "AV aggregates weighted values",
                       ("PIM reads old V, GPU reads new V", "Add both partial sums"), "active"),
    "next_token": Node("decode", 80.9, 29.8, 23.0, 6.2, "Emit the token after the last layer", style="active"),
    "finished": Node("decode", 80.9, 20.3, 23.0, 7.4, "R steps done?", style="decision"),
    "result": Node("decode", 80.9, 11.8, 23.0, 5.5, "Return output", style="approved"),
}


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    points: tuple[tuple[float, float], ...] = ()
    label: str = ""
    label_at: tuple[float, float] = (0, 0)
    color: str = ARROW
    dashed: bool = False
    visual_label: str = ""


EDGES = (
    Edge("calibrate", "enumerate"),
    Edge("enumerate", "estimate"),
    Edge("estimate", "pays_off"),
    Edge("pays_off", "store_plan", ((12.1, 32.98), (12.1, 25.45)), "Yes", (10.65, 29.3), ACCENT),
    Edge("pays_off", "store_ema", ((25.0, 33.03), (25.0, 25.45)), "No", (26.45, 29.3), FALLBACK),
    Edge("store_plan", "route_table", ((12.1, 19.05), (12.1, 14.9)), color=ACCENT),
    Edge("store_ema", "route_table", ((25.0, 19.05), (25.0, 14.9)), color=FALLBACK),
    Edge("route_table", "eligible", ((31.0, 12.2), (36.0, 12.2), (36.0, 48.8), (39.45, 48.8)),
         dashed=True),
    Edge("request", "prefill"),
    Edge("prefill", "eligible"),
    Edge("eligible", "layout", label="Yes", label_at=(51.95, 41.0), color=ACCENT),
    Edge("eligible", "ema", ((44.45, 46.21), (38.9, 46.21), (38.9, 21.3), (40.35, 21.3)),
         "No", (41.1, 44.3), FALLBACK),
    Edge("layout", "write_kv", ((60.15, 34.0), (64.3, 34.0), (64.3, 73.8), (69.4, 73.8)), color=ACCENT),
    Edge("ema", "result", ((50.25, 16.85), (50.25, 11.8), (69.4, 11.8)), color=FALLBACK),
    Edge("write_kv", "as_scores", color=ACCENT),
    Edge("as_scores", "softmax", color=ACCENT),
    Edge("softmax", "av_values", color=ACCENT),
    Edge("av_values", "next_token", color=ACCENT),
    Edge("next_token", "finished", color=ACCENT),
    Edge("finished", "result", label="Yes", label_at=(82.55, 15.65), color=ACCENT),
    Edge("finished", "write_kv", ((92.4, 20.3), (95.25, 20.3), (95.25, 73.8), (92.4, 73.8)),
         "No, continue", (94.0, 47.1), ACCENT, visual_label="No\nNext\nstep"),
)


def label(ax, x, y, text, size, *, bold=False, color=INK, align="center"):
    ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color,
            fontproperties=BOLD if bold else REGULAR, linespacing=1.14, zorder=5)


def draw_node(ax, node):
    x, y, width, height = node.x, node.y, node.width, node.height
    fill, stroke = STYLE[node.style]
    if node.style == "decision":
        outline = Polygon(((x, y + height / 2), (x + width / 2, y),
                           (x, y - height / 2), (x - width / 2, y)), closed=True)
    else:
        outline = FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                 boxstyle="round,pad=0,rounding_size=0.65")
    outline.set(facecolor=fill, edgecolor=stroke, linewidth=1.05, zorder=3)
    ax.add_patch(outline)
    if node.details:
        title_y = y + (2.30 if len(node.details) == 2 else 1.45)
        label(ax, x, title_y, node.title, 10.6, bold=True)
        label(ax, x, y - 1.65, "\n".join(node.details), 8.7, color=MUTED)
    else:
        label(ax, x, y, node.title, 10.25, bold=True)


def draw_edge(ax, edge):
    source, target = NODES[edge.source], NODES[edge.target]
    points = edge.points or ((source.x, source.y - source.height / 2),
                             (target.x, target.y + target.height / 2))
    arrow = FancyArrowPatch(path=Polyline(points), arrowstyle="-|>", mutation_scale=10.5,
                            color=edge.color, linewidth=1.02, joinstyle="round",
                            linestyle=(0, (3, 2.4)) if edge.dashed else "solid", zorder=2)
    ax.add_patch(arrow)
    if edge.label:
        label(ax, *edge.label_at, edge.visual_label or edge.label, 8.9, color=edge.color)


def export_mermaid():
    lines = ["flowchart LR"]
    for lane, title, *_ in LANES:
        lines.extend((f'    subgraph {lane}["{title}"]', "        direction TB"))
        for name, node in NODES.items():
            if node.lane == lane:
                body = "<br/>".join((node.title.replace("\n", "<br/>"), *node.details))
                start, end = ("{", "}") if node.style == "decision" else ("[", "]")
                lines.append(f'        {name}{start}"{body}"{end}:::{node.style}')
        lines.append("    end")
    for edge in EDGES:
        arrow = "-.->" if edge.dashed else "-->"
        text = f'|"{edge.label}"|' if edge.label else ""
        lines.append(f"    {edge.source} {arrow}{text} {edge.target}")
    for style, (fill, stroke) in STYLE.items():
        lines.append(f"    classDef {style} fill:{fill},stroke:{stroke},color:{INK}")
    (HERE / "scheduler-flow.mmd").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    figure = plt.figure(figsize=(253 / 25.4, 180 / 25.4), facecolor="white")
    ax = figure.add_axes((0, 0, 1, 1), xlim=(0, 100), ylim=(0, 100))
    ax.set_axis_off()

    label(ax, 3.05, 94.8, "GPU/PIM scheduling with a frozen KV prefix", 22, bold=True, align="left")
    label(ax, 3.05, 88.7, "B denotes batch size, C the initial context length and R the fixed decoding length.",
          10.5, color=MUTED, align="left")
    for _, title, left, width, fill in LANES:
        ax.add_patch(FancyBboxPatch((left, 7.8), width, 75.7, boxstyle="round,pad=0,rounding_size=1.05",
                                   edgecolor="none", facecolor=fill, zorder=1))
        label(ax, left + 2.5, 80.45, title, 12.4, bold=True, align="left")

    for edge in EDGES:
        draw_edge(ax, edge)
    for node in NODES.values():
        draw_node(ax, node)

    label(ax, 3.05, 4.0, "Admission uses EMA as the baseline. The heatmap reports speedup over matched PAISE.",
          9, color=MUTED, align="left")
    figure.savefig(HERE / "scheduler-flow.png", dpi=300)
    figure.savefig(HERE / "scheduler-flow.pdf")
    plt.close(figure)
    export_mermaid()


if __name__ == "__main__":
    main()
