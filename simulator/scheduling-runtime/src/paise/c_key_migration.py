"""In-place Active/Shadow key remapping during the full native study decode."""
from collections import defaultdict
from math import ceil
from types import SimpleNamespace

import numpy as np

from .active_study import ATTENTION, ActiveStudyExecutor
from .layout import Layout
from .dla_trace import AUX, Kernel, op


KEY, VALUE = ATTENTION
SLOT_ROWS = 64
WARMUP = 4
WORD_BYTES = 32


class RemappedKeyLayout(Layout):
    """Change whole channel slots inside a head group, keeping Q broadcast valid."""

    def __init__(self, stationary, swaps, relative_rows):
        super().__init__(stationary.matrices, stationary.rows, stationary.cols,
                         stationary.channels, stationary.group)
        self.image = stationary.image
        self.slots = np.arange(self.groups * self.channels_per_group, dtype=np.int64)
        source, target = np.asarray(swaps, dtype=np.int64).T
        if not np.array_equal(source // self.channels_per_group,
                              target // self.channels_per_group):
            raise ValueError("K map must preserve every Q broadcast group")
        self.slots[source], self.slots[target] = self.slots[target], self.slots[source]
        before = (source[:, None] * SLOT_ROWS + np.arange(relative_rows)).ravel()
        after = (target[:, None] * SLOT_ROWS + np.arange(relative_rows)).ravel()
        if np.any(self.image[after]):
            raise ValueError("Migration destination is not an inactive K slot")
        self.image[after] = self.image[before]
        self.image[before] = 0
    def row_index(self, matrix, rows):
        slot = matrix // self.group * self.channels_per_group + rows // SLOT_ROWS
        return self.slots[slot] * SLOT_ROWS + rows % SLOT_ROWS


def key_slots(layout, input_length, steps):
    """Split every loaded channel with a vacant same-group destination."""
    active, future = input_length // SLOT_ROWS, layout.channels_per_group - 1
    end = input_length + steps - 2
    if (input_length % SLOT_ROWS or layout.cols % 16 or input_length + WARMUP > end
            or end // SLOT_ROWS != active or active >= future):
        raise ValueError("K remap needs one growing 64-row block and a vacant future block")
    busy = defaultdict(list)
    for group in range(layout.groups):
        base = group * layout.channels_per_group
        busy[(base + active) % layout.channels].append((base + active, base + future))
    swaps = [pair for pairs in busy.values() for pair in pairs[:len(pairs)//2]]
    before = set(busy)
    after = {target % layout.channels for _, target in swaps}
    if not swaps or before & after or len(after) != len(before):
        raise ValueError("No matched idle physical channels for the active K groups")
    return swaps, before, after


def slot_words(swaps, live_rows, words_per_row):
    a, b = np.asarray(swaps, dtype=np.uint64).T
    offsets = np.arange(live_rows * words_per_row, dtype=np.uint64)
    return tuple((slots[:, None] * SLOT_ROWS * words_per_row + offsets).ravel() for slots in (a,b))


class ResidentKeyStudyExecutor(ActiveStudyExecutor):
    """Use the same decode graph for fixed and native-migrated K layouts."""

    def __init__(self, *args, key_layout, decode_steps, copy_overlap="serialized", copy_policy="per-step", **kwargs):
        super().__init__(*args, **kwargs)
        self.migrate = key_layout == "migrate"
        self.copy_overlap = copy_overlap
        self.copy_policy = copy_policy
        self.previous_tail_ticks = 0
        self.tail_start = None
        self.background_events = []
        self.background_windows = []
        self.open_window = None
        self.decode_steps = decode_steps
        self.bank_events = []
        self.proof = {"mode": key_layout, "commit_after_step": None, "verified_layers": 0}
        self.copied = {}
        self.cursor = 0
        self.live_at_commit = None
        self.last_update = None

    def make_plan(self):
        plan = super().make_plan()
        if any(row.get(KEY) != "pim" or row.get(VALUE) != "gpu" for row in self.plan.values()):
            raise ValueError("Joint C comparison needs a naturally resident K-only plan")
        trailing=("projection","ffn_up","ffn_gate","ffn_down","attention_values")
        if self.migrate and self.copy_overlap=="gpu-tail":
            final=self.plan[self.spec.layers-1]
            if any(final.get(name)=="pim" for name in trailing):
                raise ValueError("GPU-tail remapping needs a GPU-only suffix after final AS; use serialized copying for a mixed suffix")
        return plan

    def initialize(self, model, cache):
        super().initialize(model, cache)
        layout = self.layouts[0, KEY]
        swaps, busy, ready = key_slots(layout, self.input_length, self.decode_steps)
        self.swaps, self.busy, self.ready = swaps, busy, ready
        self.n_words = layout.physical_cols // 16
        self.chunk_words = self.atu.params["grain_bytes"] // WORD_BYTES
        self.pim_clock = self.hw.pim["cycle_ticks"]
        # The resident data buffer stays fixed in both arms. Reserve and install
        # an equally sized second table even when no switch is requested.
        shadow = [self.layouts[i, KEY] for i in range(self.spec.layers)]
        if not self.use_atu:
            self.stats.gpu("c.active_table", "remap_setup", -1, self.atu.install_cost(shadow))
        self.stats.gpu("c.shadow_table", "remap_setup", -1, self.atu.install_cost(shadow))
        per_row = len(swaps) * self.n_words
        if self.copy_policy == "fill-idle":
            self.live_at_commit = WARMUP-1
        for chunks in (() if self.live_at_commit is not None
                       else range(1, self.decode_steps - WARMUP)):
            valid_rows = WARMUP + chunks - 2
            if ceil(valid_rows * per_row / self.chunk_words) == chunks:
                self.live_at_commit = valid_rows
                break
        if self.live_at_commit is None:
            raise ValueError("The window ends before a complete K migration can be observed")
        self.src, self.dst = slot_words(swaps, self.live_at_commit, self.n_words)
        self.proof.update(swaps=swaps, channels_before=sorted(busy), idle_channels=sorted(ready),
                          chunks_per_layer=ceil(self.src.size / self.chunk_words),
                          bytes_each_direction_per_layer=int(self.src.size * WORD_BYTES),
                          warmup_steps=WARMUP, layers=self.spec.layers,
                          chunk_bytes=int(self.chunk_words * WORD_BYTES),
                          scope="all naturally resident K tensors",
                          copy_overlap=self.copy_overlap,copy_policy=self.copy_policy)

    def dla_update(self, layout, position, values, kind):
        if kind == "k" and isinstance(layout, RemappedKeyLayout) and not self.use_atu:
            head = np.arange(layout.matrices)
            slots = head // layout.group * layout.channels_per_group + position // SLOT_ROWS
            # A 32-row half-slot is one 16KiB grain. Read the 32-bit physical
            # base from its first 32B entry using the trace model's 16-bit loads.
            grains = ceil(SLOT_ROWS*layout.physical_cols*2/self.atu.params["grain_bytes"])
            stride = grains * self.atu.params["entry_bytes"]
            kernel = Kernel("c.software_slot_lookup", values.size,
                            [("read", lambda ids: AUX + stride*slots[ids//values.shape[1]]),
                             ("read", lambda ids: AUX + stride*slots[ids//values.shape[1]]+2),
                             op("add")])
            key = ("joint_k_slot_lookup", layout.matrices, layout.cols, position)
            detail = self.hw.dla_model.profile(key,[kernel])
            self.stats.gpu("c.software_index", "dla", self.update_layer, self.hw.trace_cost(detail))
        receipt = super().dla_update(layout, position, values, kind)
        if self.phase == "decode" and kind == "k":
            self.last_update = receipt[:3]
        return receipt

    def kv_update(self, layer, k, v, start, cache):
        if self.phase != "decode":
            return super().kv_update(layer,k,v,start,cache)
        self.last_update = None
        self.update_layer = layer
        self.backend.reset_bank_counts()
        super().kv_update(layer,k,v,start,cache)
        if self.last_update is None:
            raise ValueError("K was not maintained on the selected route")
        words, masks, payload = self.last_update
        counts = self.backend.bank_counts()
        writes = counts[..., 1].sum(axis=1)
        if sum(writes) != len(words) or int(counts[...,0].sum()) or any(m != 65535 for m in masks):
            raise ValueError("Joint C study expected complete native K writes")
        channels = set(np.flatnonzero(writes))
        active = self.proof["commit_after_step"] is not None
        if self.token and channels != (self.busy | self.ready if active else self.busy):
            raise ValueError("The real foreground K channels disagree with the proposed layout")
        self.bank_events.append(dict(step=self.token,layer=layer,phase="foreground_k",
            active=int(active), writes=int(writes.sum()), reads=0,
            peak_channel=int(writes.max()), row_hits=int(counts[...,2].sum()),
            row_conflicts=int(counts[...,3].sum())))
        if not self.copied or active:
            return
        indices = [i for i, w in enumerate(words) if w in self.copied]
        if not indices:
            return
        # Full-word K writes can forward their produced 32B without a merge.
        shadow_words = [self.copied[words[i]] for i in indices]
        shadow_payload = np.asarray(payload, dtype=np.uint16).reshape(-1,16)[indices]
        before_mirror = self.backend.now()
        self._meta("shadow_index", layer, len(indices), 10*len(indices))
        begin = self.backend.now()
        self.backend.reset_bank_counts()
        self.backend.update(f"{layer}.{KEY}", shadow_words, [65535]*len(indices), shadow_payload)
        self._native("mirror", layer, begin, len(indices), 0)
        if self.feedback_rule != "static":
            self.mirror_ticks[layer,KEY] += self.backend.now() - before_mirror

    def _meta(self, name, layer, entries, bytes_accessed):
        params = self.atu.params
        cycles = ceil(entries / params["lookup_ports"]) * params["lookup_latency_cycles"]
        cycles += ceil(bytes_accessed / params["local_bytes_per_cycle"])
        begin = self.backend.now()
        self.backend.elapse(cycles * self.pim_clock)
        self.stats.record(f"c.{name}", "remap_metadata", layer,begin,self.backend.now(),
                          sram_bytes=bytes_accessed, mapping_entries=entries)

    def _native(self, name, layer, start, words, reads):
        counts = self.backend.bank_counts()
        expected = (reads, words)
        actual = tuple(int(counts[...,i].sum()) for i in (0,1))
        if actual != expected:
            raise ValueError(f"Native K {name} has wrong request count {actual}, expected {expected}")
        self.stats.record(f"c.{name}", "remap_transfer", layer,start,self.backend.now(),
                          read_bytes=reads*WORD_BYTES,write_bytes=words*WORD_BYTES)
        self.bank_events.append(dict(step=self.token,layer=layer,phase=name,active=0,
            writes=words,reads=reads,peak_channel=int(counts[...,:2].sum(axis=(1,2)).max()),
            row_hits=int(counts[...,2].sum()),row_conflicts=int(counts[...,3].sum())))

    def scores(self, layer, k, q):
        result = super().scores(layer,k,q)
        if layer == self.spec.layers-1:
            self.tail_start = self.backend.now()
        if (layer != self.spec.layers-1 or self.copy_overlap != "gpu-tail"
                or not self.migrate or self.token < WARMUP-1
                or self.proof["commit_after_step"] is not None):
            return result
        if self.open_window is not None:
            raise ValueError("An unfinished K copy window crossed a foreground query")
        start = self.backend.now()
        first_event = len(self.stats.events)
        self._copy_step(SimpleNamespace(length=k.shape[2]))
        end = self.backend.now()
        self.background_events.extend(self.stats.events[first_event:])
        del self.stats.events[first_event:]
        self.open_window = (start,end)
        # Native copy starts before the GPU-only suffix. The native device
        # keeps its future completion frontier while GPU operations advance
        # independently. The next token waits for both resources.
        self.backend.tick = start
        return result

    def finish_decode_step(self, cache):
        if self.tail_start is not None:
            self.previous_tail_ticks = self.backend.now()-self.tail_start
            self.tail_start = None
        if self.copy_overlap == "serialized":
            return self._copy_step(cache)
        if self.open_window is None:
            return
        start,end = self.open_window
        gpu_end = self.backend.now()
        if gpu_end < start:
            raise ValueError("The GPU suffix moved backwards in time")
        if end > gpu_end:
            self.backend.tick = end
            self.stats.record("c.exposed_tail","remap_exposed",-1,gpu_end,end)
        self.background_windows.append(dict(
            step=self.token,start_tick=start,native_end_tick=end,gpu_end_tick=gpu_end,
            native_ticks=end-start,gpu_suffix_ticks=gpu_end-start,
            hidden_ticks=min(end-start,gpu_end-start),exposed_ticks=max(0,end-gpu_end)))
        self.open_window = None

    def _copy_step(self, cache):
        if not self.migrate or self.token < WARMUP-1 or self.proof["commit_after_step"] is not None:
            return
        if self.copy_policy == "fill-idle":
            self.live_at_commit = cache.length-self.input_length
            source,target=slot_words(self.swaps,self.live_at_commit,self.n_words)
            added=~np.isin(source,self.src)
            if np.any(added):
                self.src=np.concatenate((self.src,source[added]))
                self.dst=np.concatenate((self.dst,target[added]))
        window_start = self.backend.now()
        while self.cursor < self.src.size:
            first,last = self.cursor,min(self.cursor+self.chunk_words,self.src.size)
            src,dst=self.src[first:last],self.dst[first:last]
            for layer in range(self.spec.layers):
                layout=self.layouts[layer,KEY]
                if first == 0:
                    entries=ceil(layout.physical_bytes/self.atu.params["grain_bytes"])
                    changed=2*len(self.swaps)*ceil(SLOT_ROWS*layout.physical_cols*2 /
                                                  self.atu.params["grain_bytes"])
                    self._meta("patch",layer,changed,(2*entries+changed)*self.atu.params["entry_bytes"])
                begin=self.backend.now()
                self.backend.reset_bank_counts()
                rd,wr=self.backend.copy_words(f"{layer}.{KEY}",src,dst)
                self._native("copy",layer,begin,src.size,src.size)
                if (rd+wr)*self.pim_clock > self.backend.now()-begin:
                    raise ValueError("K migration timing did not close")
            self.copied.update(zip(map(int,src),map(int,dst),strict=True))
            self.cursor=last
            if (self.copy_policy != "fill-idle"
                    or self.backend.now()-window_start >= self.previous_tail_ticks):
                break
        if self.cursor != self.src.size:
            return
        if cache.length - self.input_length != self.live_at_commit:
            raise ValueError("A K row could become visible without migration or mirroring")
        for layer in range(self.spec.layers):
            begin = self.backend.now()
            self.backend.reset_bank_counts()
            self.backend.clear_words(f"{layer}.{KEY}", self.src)
            self._native("clear", layer, begin, self.src.size, 0)
            self.layouts[layer,KEY] = RemappedKeyLayout(self.layouts[layer,KEY],
                                                        self.swaps,self.live_at_commit)
            begin = self.backend.now()
            self.backend.elapse(self.pim_clock)
            self.stats.record("c.publish", "sync", layer,begin,self.backend.now())
        self._output.cache_clear()
        self.proof["commit_after_step"] = self.token
        self.proof["copied_prefix_rows"] = self.live_at_commit
        self.proof["bytes_each_direction_per_layer"] = int(self.src.size*WORD_BYTES)

    def verify_key_layout(self, cache):
        if self.open_window is not None:
            raise ValueError("An unclosed K resource window remains")
        self.proof["background_windows"] = self.background_windows
        self.proof["background_ticks"] = sum(r["native_ticks"] for r in self.background_windows)
        self.proof["hidden_ticks"] = sum(r["hidden_ticks"] for r in self.background_windows)
        self.proof["exposed_ticks"] = sum(r["exposed_ticks"] for r in self.background_windows)
        if not self.migrate:
            return self.proof
        if self.proof["commit_after_step"] is None:
            raise ValueError("K shadow map did not become active")
        final_rows = cache.length-self.input_length
        old, new = slot_words(self.swaps, final_rows, self.n_words)
        for layer in range(self.spec.layers):
            layout = self.layouts[layer,KEY]
            expected = layout.image.view(np.uint16).reshape(-1,16)[new]
            name = f"{layer}.{KEY}"
            if (self.backend.read_words(name,new).tobytes() != expected.tobytes()
                    or np.any(self.backend.read_words(name,old))):
                raise ValueError(f"Native K data failed post-switch verification at layer {layer}")
            self.proof["verified_layers"] += 1
        self.proof["verified_words_per_layer"] = int(new.size)
        self.proof["native_bytes_each_direction"] = sum(
            r["reads"]*WORD_BYTES for r in self.bank_events if r["phase"]=="copy")
        return self.proof

