#!/usr/bin/env python3
"""Digitize markers from the fixed PAISE PDF; no simulator/runtime changes."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
NS = "{http://www.w3.org/2000/svg}"
NUMBER = r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"
FIELDS = ["panel", "mode", "metric", "output_tokens", "value", "unit",
          "coordinate_tolerance_value", "coordinate_tolerance_tokens",
          "svg_x", "svg_y", "source_group", "source_path_index", "kind"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def axis_value(coordinate, anchors):
    (v0, c0), (v1, c1) = anchors
    if c1 == c0:
        raise ValueError("Degenerate axis anchors")
    return v0 + (coordinate - c0) * (v1 - v0) / (c1 - c0)


def marker_center(path):
    """Circle control bounds and square/triangle bounds share a centered box."""
    d = path.get("d", "")
    if not re.fullmatch(r"[\d.eE+\-,\sMLCZ]+", d):
        raise ValueError("Unsupported SVG path; inspect the Poppler output")
    values = [float(x) for x in re.findall(NUMBER, d)]
    if not values or len(values) % 2:
        raise ValueError("Malformed path")
    xs, ys = values[::2], values[1::2]
    x, y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    tr = path.get("transform", "")
    if not re.fullmatch(r"matrix\([^)]*\)", tr):
        raise ValueError("Expected a matrix transform")
    a, b, c, d, e, f = map(float, re.findall(NUMBER, tr))
    return a*x + c*y + e, b*x + d*y + f


def extract(svg, evidence):
    root = ET.parse(svg).getroot()
    profile = evidence["fig15"]["extraction"]
    rows = []
    for panel in profile["panels"]:
        group = next(x for x in root.iter(NS+"g") if x.get("id") == panel["group"])
        # This fixed Poppler layout has no intervening group transformations.
        if any(x.get("transform") for x in group.iter(NS+"g")):
            raise ValueError("SVG group layout changed; recheck the axis profile")
        left, right, top, bottom = panel["bounds"]
        keys = set()
        for index, path in enumerate(group.iter(NS+"path")):
            mode = profile["colors"].get(path.get("stroke"))
            # Closed markers only: exclude all connecting and regression lines.
            if mode is None or "Z" not in path.get("d", ""):
                continue
            x, y = marker_center(path)
            edge_tol = profile["coordinate_tolerance"]
            if not (left-edge_tol <= x <= right+edge_tol and top-edge_tol <= y <= bottom+edge_tol):
                continue
            raw_n = axis_value(x, panel["x_anchors"])
            n = round(raw_n/profile["snap_grid_tokens"])*profile["snap_grid_tokens"]
            if abs(raw_n-n) > profile["max_snap_error_tokens"]:
                raise ValueError(f"Off-grid marker {panel['panel']} {mode}: {raw_n}")
            key = (mode, n)
            if key in keys:
                raise ValueError(f"Duplicate marker {panel['panel']} {key}")
            keys.add(key)
            value = axis_value(y, panel["y_anchors"])
            tol = profile["coordinate_tolerance"]
            rows.append(dict(panel=panel["panel"], mode=mode, metric=panel["metric"],
                output_tokens=n, value=round(value, 6), unit=panel["unit"],
                coordinate_tolerance_value=round(abs(axis_value(y+tol, panel["y_anchors"])-value), 6),
                coordinate_tolerance_tokens=round(abs(axis_value(x+tol, panel["x_anchors"])-raw_n), 6),
                svg_x=round(x, 6), svg_y=round(y, 6), source_group=panel["group"],
                source_path_index=index, kind="digitized_published_marker_not_raw_repetition"))
    return sorted(rows, key=lambda r: (r["panel"], r["mode"], r["output_tokens"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", required=True, type=Path)
    p.add_argument("--evidence", type=Path, default=ROOT/"data/public/paise-2025/evidence.json")
    p.add_argument("--output-dir", required=True, type=Path)
    a = p.parse_args()
    evidence = json.loads(a.evidence.read_text())
    if sha256(a.pdf) != evidence["source"]["pdf_sha256"]:
        raise SystemExit("PDF SHA256 mismatch; do not reuse these axis anchors")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    svg = a.output_dir/"page11.svg"
    cmd = ["pdftocairo", "-f", "11", "-l", "11", "-svg", str(a.pdf), str(svg)]
    subprocess.run(cmd, check=True)
    rows = extract(svg, evidence)
    if not rows:
        raise SystemExit("No markers extracted")
    csv_path = a.output_dir/"figure15-markers.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    counts = {f"{r['panel']}/{r['mode']}": sum(x["panel"] == r["panel"] and x["mode"] == r["mode"] for x in rows) for r in rows}
    version = subprocess.run(["pdftocairo", "-v"], text=True, capture_output=True)
    meta = dict(source_pdf_sha256=sha256(a.pdf), evidence_sha256=sha256(a.evidence),
        svg_sha256=sha256(svg), csv_sha256=sha256(csv_path), command=cmd,
        poppler_version=(version.stderr+version.stdout).strip(), counts=counts,
        observations=len(rows), regression_lines_used=False, raw_author_data=False,
        uncertainty="Coordinate tolerance only. No experimental confidence interval.")
    (a.output_dir/"extraction.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
