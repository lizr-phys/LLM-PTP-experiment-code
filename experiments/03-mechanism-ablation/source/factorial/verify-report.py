"""Check the exported numbers and the single GPU-only denominator."""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from xml.etree import ElementTree

from openpyxl import load_workbook
from PIL import Image
import pymupdf


def verify(directory, partial):
    stem = directory / "LLM-PTP-common-GPU-only"
    data = json.loads((directory / "support/presentation-data.json").read_text(encoding="utf-8"))
    rows = data["rows"]
    assert data["complete"] or partial
    assert rows[0]["case"] == "gpu-only"
    if not partial:
        assert len(rows) == 10 and len({tuple(r["switches"]) for r in rows if r["switches"] is not None}) == 8
    workbook = load_workbook(stem.with_suffix(".xlsx"))
    cached = load_workbook(stem.with_suffix(".xlsx"), data_only=True)
    # Stable Excel table names identify the sheets in both language editions.
    assert len(workbook.sheetnames) == 3
    baseline_sheet = workbook.sheetnames[1].replace("'","''")
    for sheet, table_name, ref in zip(
        workbook, ("CommonTiming", "SingleGPUOnly", "WorkQualification"),
        (f"A5:M{5+len(rows)}", "A5:C12", "A5:F21"),
    ):
        table = sheet.tables[table_name]
        assert table.ref == table.autoFilter.ref == ref and sheet.freeze_panes == "B6"
        assert all(c.data_type != "e" for row in cached[sheet.title].iter_rows() for c in row)
    gpu = rows[0]
    for j, (phase, time_col, ratio_col) in enumerate([("decode", "E", "G"), ("total", "F", "H")], 6):
        assert isclose(cached.worksheets[1][f"B{j}"].value, gpu[phase+"_ms"], abs_tol=1e-12)
        for i, row in enumerate(rows, 6):
            assert workbook.worksheets[0][f"{ratio_col}{i}"].value == f"='{baseline_sheet}'!$B${j}/{time_col}{i}"
            assert isclose(cached.worksheets[0][f"{time_col}{i}"].value, row[phase+"_ms"], abs_tol=1e-12)
            assert isclose(cached.worksheets[0][f"{ratio_col}{i}"].value, row[phase+"_speedup"], abs_tol=1e-12)
            assert isclose(row[phase+"_speedup"], gpu[phase+"_ticks"]/row[phase+"_ticks"], abs_tol=1e-12)
    for i, paper in enumerate(data["qualification"], 6):
        for col, key in (("E", "paper"), ("F", "repo")):
            if paper[key]:
                assert paper[key] in workbook.worksheets[2][f"{col}{i}"].value
    workbook.close()
    cached.close()

    with (directory/"support/timing.csv").open(newline="", encoding="utf-8-sig") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == len(rows)
    for left, right in zip(csv_rows, rows):
        assert (left["case"], int(left["decode_ticks"]), int(left["total_ticks"])) == (
            right["case"], right["decode_ticks"], right["total_ticks"]
        )
    with pymupdf.open(stem.with_suffix(".pdf")) as pdf:
        assert len(pdf) == 1
        page = pdf[0]
        mm = [round(n*25.4/72, 2) for n in (page.rect.width, page.rect.height)]
        assert mm == [185,151]
        words = page.get_text()
        for row in rows:
            assert row["name"] in words
            assert all(f"{row[phase+'_speedup']:.3f}×" in words for phase in ("decode", "total"))
        assert all("Arial" in font[3] and pdf.extract_font(font[0])[3] for font in page.get_fonts())
    svg = ElementTree.parse(stem.with_suffix(".svg"))
    length = len(svg.findall(".//{http://www.w3.org/2000/svg}text"))
    assert length >= 40
    with Image.open(stem.with_suffix(".png")) as png:
        assert all(isclose(n, 600.0, abs_tol=0.01) for n in png.info["dpi"])
        pixels = png.size
        assert all(abs(px-m*600/25.4) < 1.1 for px,m in zip(pixels,mm))
        png.verify()
    return {
        "complete": data["complete"], "baseline_records": 1, "timing_rows": len(rows),
        "switch_combinations": sum(r["switches"] is not None for r in rows),
        "formula_checks": 2*len(rows), "papers": len(data["qualification"]), "pdf_mm": mm,
        "svg_text_objects": length, "png_pixels": pixels,
        "sha256": {ext: sha256(stem.with_suffix("."+ext).read_bytes()).hexdigest()
                   for ext in ("pdf","svg","png","xlsx")},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=Path(__file__).resolve().parents[1])
    cli.add_argument("--partial", action="store_true")
    args = cli.parse_args()
    report = json.dumps(verify(args.directory, args.partial), indent=2, ensure_ascii=False)+"\n"
    (args.directory/"support/verification.json").write_text(report, encoding="utf-8")
    print(report)
