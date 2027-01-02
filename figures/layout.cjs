// Place subfigure titles below the plots, keeping the original PDF drawing commands.
const fs = require("node:fs");
const path = require("node:path");
const zlib = require("node:zlib");
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const { PDFDocument, PDFName, PDFRef } = require("pdf-lib");

const root = path.resolve(__dirname, "..");
const files = {
  2: "journal/motivation-layout-and-kv.pdf",
  3: "journal/key-remapping-contention.pdf",
  7: "journal/hbm2-system-comparison.pdf",
  8: "latency_breakdown.pdf",
  10: "journal/three-mechanism-ablation.pdf",
  12: "journal/scheduler-coefficient-convergence.pdf",
  13: "figure_8.pdf",
};

// The offsets in points are specific to these versions of the panels.
const geometry = {
  2: { plots: [8, 7.2, 6.9], titles: [-61, -53.35, -55.65], legend: 2.5 },
  7: { plots: [12.25, 8], titles: [-68.6, -71.75] },
  10: { plots: [15.5, 15.5, 0.1, 0.1], titles: [-61.2, -61.2, -78.8, -78.8, -86], legend: 11 },
  12: { plots: [10.25, 4.5, 7.5], titles: [-67.5, -66.25, -66.25] },
};

function translate(stream, changes) {
  const events = changes.map(([at, dy]) => ({ at, dy }));
  for (const m of stream.matchAll(/(?<!\S)[qQ](?!\S)/g)) {
    events.push({ at: m.index, op: m[0] });
  }
  events.sort((a, b) => a.at - b.at);
  let next = 0, out = "", dy = 0;
  const stack = [];
  const matrix = y => y === 0 ? "" : "\n1 0 0 1 0 " + Number(y.toFixed(6)) + " cm\n";

  // PDF restores the earlier transform at Q. Reapply any offset set inside that scope.
  for (const event of events) {
    if (event.op === "q") {
      stack.push(dy);
    } else if (event.op === "Q") {
      assert(stack.length > 0);
      const old = stack.pop();
      if (dy !== old) {
        out += stream.slice(next, event.at + 1) + matrix(dy - old);
        next = event.at + 1;
      }
    } else {
      assert(event.at >= next);
      out += stream.slice(next, event.at) + matrix(event.dy - dy);
      dy = event.dy;
      next = event.at;
    }
  }
  assert.equal(stack.length, 0);
  out += stream.slice(next) + matrix(-dy);
  const removeOffsets = s => s.replace(/\n1 0 0 1 0 -?\d+(?:\.\d+)? cm\n/g, "");
  assert(removeOffsets(stream) === removeOffsets(out), "A drawing command changed");
  return out;
}

function journal(n, stream) {
  const rule = geometry[n];
  const panels = [...stream.matchAll(/\/A1 gs[^\n]*\n(?:25|26|231) \d+ m\n/g)];
  const labels = [...stream.matchAll(/q\n1 0 -0 1 [0-9.]+ [0-9.]+ cm\nBT\n\/F2 5\.5 Tf[\s\S]*?\nET\nQ/g)];
  assert.equal(panels.length, rule.plots.length, "Unexpected panel layout");
  assert.equal(labels.length, rule.titles.length, "Unexpected title layout");
  const changes = panels.map((p, i) => [p.index, rule.plots[i]]);
  for (const [i, label] of labels.entries()) {
    const end = label.index + label[0].length;
    const panel = panels.filter(p => p.index < label.index).length - 1;
    const beforeLegend = (n === 2 && i === 0) || (n === 10 && i === 4);
    changes.push([label.index, rule.titles[i]], [end, beforeLegend ? rule.legend : rule.plots[panel]]);
  }
  return translate(stream, changes);
}

function conference(n, stream) {
  // The two earlier charts use outlined type with a top-down coordinate system.
  const timing = n === 8;
  assert(timing || n === 13);
  const starts = (timing
    ? ["51.43 49.781 342.449 245.527 re f", "1 1 1 rg /a0 gs\n0 0 0 RG 1 w\n0 J\n0 j\n[] 0.0 d\n4 M 15"]
    : ["97.309 74.801 391.254 251.52 re f", "97.309 409.238 391.254 251.523 re f"]
  ).map(marker => stream.indexOf(marker));
  assert(starts[0] > 0 && starts[1] > starts[0]);
  const shifts = timing ? [-15.5, 0] : [-50, -28];
  const events = starts.map((at, i) => [at, shifts[i]]);
  // First outline, number of fills and vertical translation for each caption.
  const titles = timing
    ? [["188.379 36.281 m", 10, 381.4], ["559.57 42.781 m", 9, 381.4]]
    : [["277.59 63.824 m", 5, 281], ["760.289 51.676 m", 5, 281],
       ["272.465 399.477 m", 4, 303], ["743.219 388.676 m", 8, 303]];
  for (const [initial, count, offset] of titles) {
    const start = stream.indexOf(initial);
    assert(start > 0);
    const fills = [...stream.slice(start).matchAll(/(?<!\S)f(?!\S)/g)];
    const stop = start + fills[count - 1].index + 1;
    assert(!/(?<!\S)(?:cm|Do|q|Q|S)(?!\S)/.test(stream.slice(start, stop)));
    events.push([start, offset], [stop, shifts[Number(start >= starts[1])]]);
  }
  return translate(stream, events);
}

async function layout(n) {
  const name = files[n];
  const output = path.join(root, "build", "figures", name);
  fs.mkdirSync(path.dirname(output), { recursive: true });
  const plots = path.join(root, "build", "plots");
  if (n === 3) {
    // The two captions are already below their panels in the Python output.
    fs.copyFileSync(path.join(plots, path.basename(name)), output);
    console.log(name);
    return;
  }
  const input = geometry[n] ? plots : path.join(root, "data", "iccd");
  const bytes = fs.readFileSync(path.join(input, path.basename(name)));
  const originals = { 8: "cf01a7799d4182139d66", 13: "eba4af94c500dc84a2bc" };
  if (originals[n]) {
    const hash = createHash("sha256").update(bytes).digest("hex");
    assert(hash.startsWith(originals[n]), "Unexpected ICCD input " + name);
  }
  const doc = await PDFDocument.load(bytes, { updateMetadata: false });
  assert.equal(doc.getPageCount(), 1);
  const ref = doc.getPage(0).node.get(PDFName.of("Contents"));
  assert(ref instanceof PDFRef);
  const stream = zlib.inflateSync(doc.context.lookup(ref).contents).toString("latin1");
  const moved = (geometry[n] ? journal : conference)(n, stream);
  doc.context.assign(ref, doc.context.flateStream(Buffer.from(moved, "latin1")));
  const pdf = await doc.save({ useObjectStreams: false, addDefaultPage: false, updateFieldAppearances: false });
  fs.writeFileSync(output, pdf);
  console.log(name);
}

async function main() {
  for (const key of Object.keys(files)) await layout(Number(key));
}

main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
