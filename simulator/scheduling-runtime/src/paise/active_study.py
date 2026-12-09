"""Full decode with shared attention timing and native result selection."""

from dataclasses import replace
from functools import lru_cache
from math import ceil

import numpy as np

from .ablation_reviewer import packed_attention
from .active_output import AttentionOutput
from .atu_pipeline import AtuRequestPipeline
from .atu_streaming import streamed_input
from .experiment import PaiseExecutor
from .feedback_rule_study import feedback_score
from .r2c2_feedback import EMAFeedback
from .scheduler import StaticScheduler


ATTENTION = ("attention_scores", "attention_values")
FC = ("qkv", "projection", "ffn_up", "ffn_down")


class ActiveStudyExecutor(PaiseExecutor):
    """Use the original model graph and prepare both PIM frontends on demand."""

    def __init__(self, *args, frontend, output_path, atu_parameters, native_profile=None,
                 verify_pim=False, feedback_rule="static", feedback_window=16,
                 feedback_smoothing=.8, **kwargs):
        super().__init__(*args, **kwargs)
        self.frontend = frontend
        self.use_atu = frontend != "dla"
        self.output_path = output_path
        self.atu = AtuRequestPipeline(self.hw, atu_parameters)
        if self.atu.cycle_ticks != self.hw.pim["cycle_ticks"]:
            raise ValueError("ATU and PIM cycles must agree for this bridge")
        self.backend.compact_updates = self.use_atu
        self.native_profile = native_profile
        self.verify_pim = verify_pim
        self.pim_reference_checks = 0
        self.fc_initial_weight_checks = 0
        self.feedback_rule = feedback_rule
        self.feedback_window = feedback_window
        self.feedback_smoothing = feedback_smoothing
        self.feedback_states = {}
        self.feedback_rows = []
        self.static_scores = {}
        self.mirror_ticks = {}
        self._gpu_override = None

    def make_plan(self):
        if self.offload_policy != "auto":
            return super().make_plan()
        if self.native_profile is None:
            raise ValueError("The auto policy needs an independent native attention profile")

        scheduler = StaticScheduler(self.spec, self.hw, self.input_length, self.batch)
        layouts = self.geometry()
        self.layout_types = {name: type(layout) for name, layout in layouts.items()}
        self.layout_specs = {
            name: (l.matrices, l.rows, l.cols, l.channels, l.group)
            for name, l in layouts.items()
        }
        decisions = []
        for name,profile in self.native_profile.items():
            layout = layouts[name]
            source = layout.matrices*layout.rows*layout.cols*2
            if name in ATTENTION:
                source = (self.input_length - 1) * layout.matrices * self.spec.head_dim * 2
            decisions.append(scheduler.decide(name, layout, profile["gpu_ticks"], profile["pim_ticks"],
                                             profile["load_ticks"], source, profile["runtime_ticks"]))
        self.static_scores = {d.operator: d.incentive_ticks for d in decisions}
        report = scheduler.allocate(decisions)
        self.plan = {int(i): row for i, row in report["plan"].items()}
        return dict(report, candidate_operators=list(self.native_profile),
                    observations="independent native profiles; supplied candidates enter the original allocator")

    def initialize(self, model, cache):
        super().initialize(model, cache)
        if self.verify_pim:
            for (layer,name),layout in self.layouts.items():
                if name in FC:
                    weight=model.weight(layer,name,layout.rows,layout.cols)
                    expected=np.broadcast_to(weight,(self.batch,layout.rows,layout.cols))
                    if layout.unpack().tobytes()!=expected.tobytes():
                        raise ValueError(f"Initial FC layout disagrees with weight at {name}, layer {layer}")
                    self.fc_initial_weight_checks+=1
        if self.use_atu and self.layouts:
            self.stats.gpu("atu.table_install", "atu_setup", -1,
                           self.atu.install_cost(self.layouts.values()))

    @lru_cache(maxsize=256)
    def _output(self, name, context):
        layout = next(l for (_, operator), l in self.layouts.items() if operator == name)
        return AttentionOutput.from_layout(layout, context)

    @lru_cache(maxsize=256)
    def _query_profile(self, name, columns):
        layout = next(l for (_, operator), l in self.layouts.items() if operator == name)
        data = streamed_input(layout, np.ones((layout.matrices, columns), dtype=np.float16), columns)
        lanes = np.count_nonzero(data.reshape(data.shape[0], -1, 16), axis=-1).astype(np.uint8)
        groups = np.arange(data.shape[0], dtype=np.uint32) // layout.channels_per_group
        templates = groups[:, None] * lanes.shape[1] + np.arange(lanes.shape[1], dtype=np.uint32)
        _, first = np.unique(templates, return_index=True)
        if lanes.ravel()[first].sum() != layout.matrices * columns:
            raise ValueError("Query templates do not represent all active lanes")

        cost = self.atu.input_cost(layout, columns)
        p = self.atu.params
        cycle = self.atu.cycle_ticks
        timing = (ceil(cost.upper_ticks / cycle), ceil((cost.memory_ticks + cost.descriptor_ticks) / cycle),
                  p["word_queue_depth"], p["lookup_latency_cycles"] + 2,
                  p["fp16_lanes_per_cycle"], p["local_bytes_per_cycle"], ceil(1 / p["lookup_ports"]))
        return templates, lanes, timing

    def is_pim(self, name, layer):
        return self._gpu_override != (layer, name) and super().is_pim(name, layer)

    def scores(self, layer, k, q):
        return self._dispatch_attention(ATTENTION[0], layer, k, q, super().scores)

    def values(self, layer, v, prob):
        return self._dispatch_attention(ATTENTION[1], layer, v, prob, super().values)

    def _dispatch_attention(self, name, layer, cache, operand, gpu):
        return self._dispatch(
            name,layer,cache.shape[2],
            lambda: self._pim_attention(name,layer,cache,operand),
            lambda: gpu(layer,cache,operand))

    def linear(self,name,layer,x,w,bias=None):
        gpu=super().linear
        return self._dispatch(
            name,layer,self.input_length+self.token,
            lambda: self._pim_linear(name,layer,x,w,bias),
            lambda: gpu(name,layer,x,w,bias))

    def _dispatch(self,name,layer,context,native,gpu):
        if not self.is_pim(name, layer):
            return gpu()
        if self.feedback_rule == "static":
            return native()

        key = layer, name
        state = self.feedback_states.get(key)
        if state is None:
            state = EMAFeedback(self.feedback_smoothing, self.feedback_window)
            self.feedback_states[key] = state
        profile = self.native_profile[name]
        predicted = profile["pim_ticks"] + profile["runtime_ticks"]
        incentive = self.static_scores[name]
        old_eta = state.eta
        score = feedback_score(self.feedback_rule, incentive, predicted, profile["gpu_ticks"], old_eta)
        self.stats.gpu(name + ".placement", "scheduler", layer,
                       self.hw.cost(32, 8, 8, 1, descriptor=False))
        begin = self.backend.now()
        if score > 0:
            result = native()
            observed = self.backend.now() - begin + self.mirror_ticks.get(key,0)
            state.observe(observed, predicted)
            self.stats.gpu(name + ".feedback", "scheduler", layer,
                           self.hw.cost((self.feedback_window+2)*8, 24, self.feedback_window+12,
                                        1, descriptor=False))
            resource = "pim"
        else:
            # The resident mirror is kept current by the normal KV update before
            # this invocation, even when the feedback policy chooses the GPU.
            self._gpu_override = key
            try:
                result = gpu()
            finally:
                self._gpu_override = None
            resource = "gpu"
            observed = None
        self.feedback_rows.append(dict(
            token=self.token, layer=layer, operator=name, context=context,
            static_incentive_ticks=incentive, predicted_pim_ticks=predicted,
            corrected_incentive_ticks=score, resource=resource, observed_pim_ticks=observed,
            eta_before=old_eta, eta_after=state.eta, samples=state.observations,
            updates=state.updates, resident_mirror_ticks=self.mirror_ticks.get(key,0),
        ))
        return result

    def _pim_linear(self,name,layer,x,w,bias):
        if name not in FC or self.output_path != "active":
            raise ValueError("FC native study uses a qualified operator and compact output")
        self.note(name,layer,x.shape,weight_shape=list(w.shape))
        layout=self.layouts[layer,name]
        vector=x.reshape(self.batch,w.shape[1])
        templates,lanes,timing=self._query_profile(name,layout.cols)
        if self.use_atu:
            packed=streamed_input(layout,vector,layout.cols)
        else:
            packed=self.dla_inputs(layout,vector)
            if self.verify_pim and packed.tobytes()!=streamed_input(layout,vector,layout.cols).tobytes():
                raise ValueError("FC DLA and logical input disagree at "+name)
            self.transform_cost(name+".input",layer,layout,vector.nbytes,"input")
        output=self._output(name,layout.rows)
        mode=int(self.use_atu)
        if self.frontend=="atu_forward":
            mode=3
        start=self.backend.now()
        partial,receipt=self.backend.query(
            f"{layer}.{name}",packed,timing,templates,lanes,layout.physical_rows,
            selected=output.rows,gated=mode)
        self._query_events(name,layer,start,receipt,packed.nbytes)
        result=output.reduce(partial,bias)
        self.stats.gpu(name+".reduce","fused_reduce",layer,output.cost(self.hw,bias))
        if self.verify_pim:
            biases=None if bias is None else np.broadcast_to(bias,(self.batch,layout.rows))
            expected=packed_attention(layout,packed,layout.rows,biases)
            if result.tobytes()!=expected.tobytes() or not np.isfinite(result).all():
                raise ValueError(f"Native FC disagreement at {name}, layer {layer}")
            self.pim_reference_checks+=1
        return result.reshape(x.shape[:-1]+(w.shape[0],))

    def _pim_attention(self, name, layer, cache, operand):
        self.note(name, layer, cache.shape)
        layout = self.layouts[layer, name]
        context = cache.shape[2]
        as_op = name == ATTENTION[0]
        prefix = "as" if as_op else "av"
        columns = layout.cols if as_op else context
        vector = operand[:, :, 0, :].reshape(layout.matrices, columns)
        templates, lane_work, timing = self._query_profile(name, columns)
        output = self._output(name, context)
        if self.use_atu:
            packed = streamed_input(layout, vector, columns)
        else:
            padded = np.pad(vector, ((0, 0), (0, layout.cols - columns)))
            packed = self.dla_inputs(layout, padded, columns)
            self.transform_cost(prefix + ".input", layer, layout, vector.nbytes, "input")
        selected = output.rows if self.output_path == "active" else None
        start = self.backend.now()
        timing_mode = int(self.use_atu)
        if self.frontend == "atu_forward":
            timing_mode = 2 if as_op else 3
        partial, receipt = self.backend.query(
            f"{layer}.{name}", packed, timing, templates, lane_work,
            layout.physical_rows, selected=selected, gated=timing_mode,
        )
        self._query_events(prefix, layer, start, receipt, packed.nbytes)

        if selected is None:
            active_rows = context if as_op else None
            self.transform_cost(prefix + ".output", layer, layout, 0, "output", active_rows)
            result = self.dla_reduce(layout, partial, active_rows)
        else:
            result = output.reduce(partial)
            self.stats.gpu(prefix + ".reduce", "fused_reduce", layer, output.cost(self.hw))

        if self.verify_pim:
            reference = packed_attention(layout, packed, context if as_op else None)
            if reference.tobytes() != result.tobytes() or not np.isfinite(result).all():
                raise ValueError(f"Native numerical disagreement at {name}, layer {layer}, context {context}")
            self.pim_reference_checks += 1
        return result.reshape(self.batch, self.spec.heads, 1, -1)

    def _query_events(self, prefix, layer, start, receipt, input_bytes):
        elapsed, kernel, readout, returned, grf_words, output_words, producer, barriers, signature = receipt
        cycle = self.hw.pim["cycle_ticks"]
        alignment = (self.backend.now() - start) - elapsed * cycle
        wait = alignment + (elapsed - kernel - readout - returned) * cycle
        if wait < 0 or grf_words * 32 != input_bytes:
            raise ValueError("Native query timeline or GRF traffic does not close")
        if wait:
            self.stats.record(prefix + ".align", "sync", layer, start, start+wait)
            start += wait
        self.stats.record(prefix + ".kernel", "pim_compute", layer, start, start+kernel*cycle,
                          input_upload_bytes=input_bytes, producer_ready_cycles=producer,
                          front_end=self.frontend, native_grf_signature=signature, barriers=barriers)
        start += kernel*cycle
        for suffix, duration in (("pim_read", readout), ("link_return", returned)):
            if suffix == "link_return":
                start = self.return_link_start(prefix, layer, start, duration*cycle, output_words*32)
            end = start + duration*cycle
            self.stats.record(prefix + "." + suffix, "transfer", layer, start, end,
                              read_bytes=output_words*32, transfer_resource=suffix)
            start = end
        if start != self.backend.now():
            raise ValueError("Native service tick mismatch")

    def return_link_start(self, prefix, layer, arrival, native_ticks, output_bytes):
        return arrival

    def dla_update(self, layout, position, values, kind):
        if self.frontend == "dla" or self.phase != "decode":
            return super().dla_update(layout, position, values, kind)
        update = layout.k_update if kind == "k" else layout.v_update
        words, masks, payload = update(position, values)
        if sum(int(mask).bit_count() for mask in masks) != values.size:
            raise ValueError("Masked update omitted a logical FP16 value")
        params = self.atu.params
        cycle = self.atu.cycle_ticks
        base = self.atu.update_cost(words, values)
        grain_words = params["grain_bytes"] // 32
        lookup = ceil(len({word // grain_words for word in words}) / params["lookup_ports"])
        sparse_bytes = len(words) * 10 + values.nbytes
        service = max(lookup, ceil(values.size / params["fp16_lanes_per_cycle"]),
                      ceil(sparse_bytes / params["local_bytes_per_cycle"]))
        window = ceil(len(words) / params["word_queue_depth"]) * (params["lookup_latency_cycles"] + 2)
        ticks = ceil((base.memory_ticks + base.descriptor_ticks) / cycle) * cycle + (service + window) * cycle
        preparation = replace(base, write_bytes=sparse_bytes, compute_ticks=(service+window)*cycle,
                              lower_ticks=ticks, upper_ticks=ticks)
        merge = self.hw.trace_cost(self.hw.dla_model.merge(masks))
        return words, masks, payload, preparation, merge

    def kv_update(self, layer, k, v, start, cache):
        first = len(self.stats.events)
        super().kv_update(layer, k, v, start, cache)
        if self.use_atu:
            for event in self.stats.events[first:]:
                if event["name"] in ("kv.k.index", "kv.v.index"):
                    event["category"] = "atu"
        if self.feedback_rule != "static" and self.phase == "decode":
            for name, kind in zip(ATTENTION, ("k", "v"), strict=True):
                if super().is_pim(name, layer):
                    self.mirror_ticks[layer, name] = sum(
                        event["duration_ticks"] for event in self.stats.events[first:]
                        if event["name"].startswith(f"kv.{kind}.")
                    )
