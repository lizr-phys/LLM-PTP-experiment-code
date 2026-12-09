"""Run full GPT-2 decode with separately switchable ATU, feedback and remapping.

The device clock replays qualified PIM service phases at matched geometry.
Host arithmetic executes the packed PIM path and checks it independently.
"""
from collections import Counter
import math

import numpy as np

from .ablation_pilot import NAMES, PREFIX, PilotExecutor
from .atu_streaming import StreamedAtuIngress, streamed_input
from .model import FunctionalExecutor
from .ptp_chunked_remap import ChunkTranslatedActiveShadow
from .ptp_fixture import FixtureCostModel, VRemapFixture


def packed_attention(layout, inputs, active_rows, bias=None):
    """Execute all packed rows and padded input tiles with the PIM FP16 rounds."""
    words = layout.physical_cols // 16
    arrays = layout.image.reshape(-1, 64, words, 16)
    vectors = inputs.reshape(-1, words, 16)
    accum = np.zeros(arrays.shape[:2] + (16,), np.float16)
    for parity in (0, 1):
        for tile in range(parity, words // 8, 2):
            for word in range(tile * 8, tile * 8 + 8):
                product = (arrays[:, :, word].astype(np.float32) *
                           vectors[:, None, word].astype(np.float32)).astype(np.float16)
                accum = (accum.astype(np.float32) +
                         product.astype(np.float32)).astype(np.float16)
    return layout.reduce(accum.view(np.uint16), active_rows, bias)


class MappedValues(VRemapFixture):
    """Read the physical image under one table generation, including padding."""

    def __init__(self, layout, grain_bytes, first_position):
        super().__init__(layout, grain_bytes, first_position)
        self.fabric = ChunkTranslatedActiveShadow(self.fabric.active, self.memory, self.ledger)
        self.translator.fabric = self.fabric
        if first_position % 16 == 15:
            raise ValueError("Fixture needs a remaining update in the copied word")

    def packed_image(self):
        with self.fabric.request() as lease:
            table = lease.table
            words = table.words_per_grain
            if self.layout.physical_bytes != self.grains * words * 32:
                raise ValueError("Packed fixture must be grain aligned")
            frames = np.array([table.resolve(g * words) // words
                               for g in range(self.grains)], dtype=np.int64)
            initialized = self.memory.initialized.reshape(-1, words)[frames]
            if not initialized.all():
                raise ValueError("PIM read includes an uninitialized frame")
            image = self.memory.data.reshape(-1, words, 32)[frames]
            self.ledger.record("read.active", "sram_lookups", len(frames))
            self.ledger.record("read.data", "pim_read_bytes", image.nbytes)
            return image.view(np.float16).reshape(self.layout.image.shape), len(frames)


class ReviewerExecutor(PilotExecutor):
    def __init__(self, spec, hardware, stats, plan, arm, batch, profile, reference_class):
        super().__init__(spec, hardware, stats, plan, dict(arm, C=False),
                         batch, profile["evaluation"], reference_class)
        if arm["C"] and not arm["A"]:
            raise ValueError("The four requested ATU groups share the same mapping interface")
        self.arm = arm
        self.profile = profile
        self.stream = StreamedAtuIngress(hardware, plan["A_assumptions"])
        if arm["A"] and arm.get("atu_path", "streamed") == "streamed":
            self.atu = self.stream
        self.fixture_cost = FixtureCostModel(hardware, plan["C_fixture"])
        self.fixture = None
        self.migration_work = Counter()
        self.migration_ticks = Counter()
        self.migration_records = []
        self.paths = {}
        self.static_priors = {}
        self.actual_costs = {}
        self.mapped_pim_activity = Counter()
        self.atu_work_before_decode = {}

    def component(self, name, bytes_count=None, direction=None):
        event = self.service["components"][name]
        if bytes_count and event[direction + "_bytes"] != [bytes_count]:
            raise ValueError(f"Unmatched PIM traffic for {name}, bytes={bytes_count}")
        if bytes_count and not event["samples"]:
            raise ValueError(f"No measured service for {name}")
        return event["nominal_ticks"]

    def initialize_pilot(self, cache):
        self.set_phase("initialization")
        geometry = self.geometry()
        self.footprint = self.atu.footprint({name: geometry[name] for name in NAMES},
                                             self.spec.layers)
        for layer in range(self.spec.layers):
            for name in NAMES:
                base = geometry[name]
                layout = type(base)(base.matrices, base.rows, base.cols, base.channels,
                                    base.group)
                data = np.zeros((layout.matrices, layout.rows, layout.cols), np.float16)
                if name == NAMES[0]:
                    data[:, :cache.length] = cache.k[layer, :, :, :cache.length].reshape(
                        layout.matrices, cache.length, self.spec.head_dim)
                else:
                    data[:, :, :cache.length] = cache.v[layer, :, :, :cache.length].reshape(
                        layout.matrices, cache.length, self.spec.head_dim).transpose(0, 2, 1)
                layout.pack(data)
                self.layouts[(layer, name)] = layout
                active = cache.length * layout.matrices * self.spec.head_dim
                entries = math.ceil(layout.physical_bytes /
                                    self.atu.p["management_granularity_bytes"])
                if self.arm["A"]:
                    if self.atu is self.stream:
                        prepare = self.stream.stream_cost(
                            active * 2, active, layout.physical_bytes,
                            layout.physical_bytes, 0, entries
                        )
                    else:
                        prepare = self.atu.cost(active * 2, layout.physical_bytes,
                                                active, 0, entries)
                    self.stats.gpu(name + ".initial_atu", "atu", layer, prepare)
                else:
                    event = self.service["initialization"][name + ".initial_dla"]
                    if event["read_bytes"] != [active * 2]:
                        raise ValueError("Initial DLA context or batch differs")
                    self.emit(name + ".initial_dla", "dla", layer, event["nominal_ticks"])
                event = self.service["initialization"][name + ".initial_store.load"]
                if event["write_bytes"] != [layout.physical_bytes]:
                    raise ValueError("Initial PIM load has different geometry")
                self.emit(name + ".initial_store.load", "transfer", layer,
                          event["nominal_ticks"], write_bytes=layout.physical_bytes)
                wait = self.service["initialization"].get(name + ".initial_store.wait")
                if wait:
                    self.emit(name + ".initial_store.wait", "sync", layer,
                              wait["nominal_ticks"])
        if self.arm["A"]:
            entries = self.footprint["mapping_entries"]
            size = entries * self.atu.p["mapping_entry_bytes"]
            ticks = entries * self.hw.pim["cycle_ticks"] + math.ceil(
                size * self.hw.tick_hz / (self.hw.gpu["gpu_pim_bandwidth_GBs"] * 1e9)
            )
            self.emit("atu.table_initialize", "atu", 0, ticks, write_bytes=size)
        value_layout = self.layouts[(0, NAMES[1])]
        self.fixture = MappedValues(value_layout, self.contract["C_fixture"][
            "management_granularity_bytes"], self.contract["input_length"])
        self.fixture.verify(value_layout.image, -1, "initialization")
        self.footprint["spare_bytes"] = self.fixture.grains * self.fixture.grain_bytes
        self.footprint["total_reserved_bytes"] = self.footprint["resident_physical_bytes"] + \
            self.footprint["spare_bytes"]
        self.footprint["accounted_sram_bytes"] += self.contract["C_fixture"][
            "control_metadata_bytes"]
        if self.footprint["total_reserved_bytes"] > self.hw.pim["memory_mib"] * 2**20:
            raise ValueError("PIM reservation exceeds configured capacity")
        if self.footprint["accounted_sram_bytes"] > self.atu.p["sram_budget_bytes"]:
            raise ValueError("Mapping tables and staging exceed the declared SRAM budget")
        rows = sum(layout.span_rows for layout in self.layouts.values())
        rows += value_layout.span_rows
        if rows > self.hw.pim["data_rows"]:
            raise ValueError("Resident layouts and spare image exceed native row capacity")
        self.footprint["reserved_row_spans"] = rows
        self.atu_work_before_decode = dict(self.atu.work)
        # Precompute only shape-based costs. Side-effect-free register state.
        for context in range(self.contract["input_length"],
                             self.contract["input_length"] + self.contract["output_length"]):
            for name in NAMES:
                self.operator_costs(name, context)
        self.initialized = True

    def gpu_op(self, name, layer, value, **extra):
        if name == "argmax":
            extra["write_bytes"] = int(np.prod(value.shape[:-1])) * 8
        return super().gpu_op(name, layer, value, **extra)

    def mapping_ticks(self, name, layer):
        if self.arm["A"] and layer == 0 and name == NAMES[1]:
            return self.fixture_cost.common_mac_lookup_ticks(self.fixture.grains)
        return 0

    def operator_costs(self, name, context):
        key = (name, context)
        if key not in self.paths:
            layout = self.layouts[(0, name)]
            active = layout.cols if name == NAMES[0] else context
            source = layout.matrices * active * 2
            # The common frozen placement uses the streamed-ATU prediction
            # across all arms, including the same-route DLA comparator.
            stream_work = self.stream.work.copy()
            optimized = self.stream.input_cost(layout, active)
            self.stream.work = stream_work
            if not self.arm["A"]:
                prep = self.estimate_transform(layout, source, "input")
            elif self.atu is self.stream:
                prep = optimized
            else:
                old_work = self.atu.work.copy()
                prep = self.atu.input_cost(layout, active)
                self.atu.work = old_work
            active_rows = context if name == NAMES[0] else None
            reduce = self.estimate_transform(layout, 0, "output", active_rows)
            prefix = PREFIX[name]
            phases = (".wait", ".kernel", ".readback")
            predicted_service = sum(self.profile["training"]["components"][
                prefix + suffix]["nominal_ticks"] for suffix in phases)
            evaluated_service = sum(self.component(prefix + suffix) for suffix in phases)
            self.paths[key] = (prep, reduce, active_rows)
            self.static_priors[key] = optimized.upper_ticks + reduce.upper_ticks + predicted_service
            self.actual_costs[key] = prep.upper_ticks + reduce.upper_ticks + evaluated_service
        return self.paths[key]

    def choose(self, layer, name, context):
        self.operator_costs(name, context)
        mapping = self.fixture_cost.common_mac_lookup_ticks(self.fixture.grains) \
            if layer == 0 and name == NAMES[1] else 0
        prediction = (self.static_priors[(name, context)] + mapping) * \
            (1 + self.contract["B_assumptions"]["initial_prediction_bias"])
        gpu = self.gpu_attention_cost(name, context).upper_ticks
        state = self.feedback[(layer, name)]
        score = state.eta * prediction
        resource = "pim" if score < gpu else "gpu"
        self.stats.gpu(name + ".decision", "scheduler", layer,
                       self.hw.cost(32, 8, 8, 1, descriptor=False))
        return resource, prediction, gpu, state.eta

    def charge_migration(self, start):
        prices, work = self.fixture_cost.incremental(self.fixture.ledger.events[start:])
        for category, ticks in prices.items():
            self.emit("fixture." + category, category, 0, ticks, incremental_C=True)
        self.migration_work.update(work)
        self.migration_ticks.update(prices)

    def kv_update(self, layer, key, value, start, cache):
        super().kv_update(layer, key, value, start, cache)
        if self.phase == "decode" and layer == 0 and self.arm["A"]:
            begin = len(self.fixture.ledger.events)
            self.fixture.update(start, value[:, :, 0, :].reshape(-1, self.spec.head_dim))
            self.charge_migration(begin)
            self.fixture.verify(self.layouts[(0, NAMES[1])].image, self.token,
                                "foreground_update")

    def attention(self, name, layer, tensor, query):
        gpu_method = FunctionalExecutor.scores if name == NAMES[0] else FunctionalExecutor.values
        context = tensor.shape[2]
        if self.phase != "decode":
            result = gpu_method(self, layer, tensor, query)
            self.stats.gpu(name, "gpu_compute", layer,
                           self.gpu_attention_cost(name, context, query.shape[2]))
            return result
        resource, predicted, gpu, eta = self.choose(layer, name, context)
        modeled_pim = self.actual_costs[(name, context)] + self.mapping_ticks(name, layer)
        before = self.backend.now()
        if resource == "gpu":
            result = gpu_method(self, layer, tensor, query)
            self.stats.gpu(name, "gpu_compute", layer, self.gpu_attention_cost(name, context))
        else:
            result = self.run_packed_pim(layer, name, tensor, query)
        actual = self.backend.now() - before
        if actual != (modeled_pim if resource == "pim" else gpu):
            raise ValueError("Selected operator cost does not close")
        state = self.feedback[(layer, name)]
        if self.arm["B"] and resource == "pim":
            state.observe(actual, predicted)
            window = self.contract["B_assumptions"]["window"]
            self.stats.gpu(name + ".feedback", "scheduler", layer,
                           self.hw.cost((window + 2) * 8, 24, window + 12, 1,
                                        descriptor=False))
        self.decisions.append(dict(
            token=self.token, layer=layer, operator=name, context=context,
            resource=resource, predicted_pim_ticks=predicted, gpu_ticks=gpu,
            actual_ticks=actual, eta_before=eta, eta_after=state.eta,
            observations=state.observations, updates=state.updates,
            uncorrected_resource="pim" if predicted < gpu else "gpu",
            offline_matched_profile_pim_ticks=modeled_pim,
            offline_excess_ticks=actual - min(gpu, modeled_pim),
        ))
        return result

    def run_packed_pim(self, layer, name, tensor, query):
        self.note(name, layer, tensor.shape)
        context = tensor.shape[2]
        layout = self.layouts[(layer, name)]
        active = layout.cols if name == NAMES[0] else context
        vectors = query[:, :, 0, :].reshape(layout.matrices, active)
        padded = np.pad(vectors, ((0, 0), (0, layout.cols - active)))
        reference_input = layout.inputs(padded)
        if self.atu is self.stream:
            inputs = streamed_input(layout, vectors, active)
        else:
            inputs = reference_input
        if inputs.tobytes() != reference_input.tobytes():
            raise ValueError("Streamed ATU changed a packed query lane")
        self.checks["packed_input_bitwise"] += 1
        prepare, reduction, active_rows = self.operator_costs(name, context)
        if self.arm["A"]:
            prepare = self.atu.input_cost(layout, active)
        prefix = PREFIX[name]
        self.stats.gpu(prefix + ".input", "atu" if self.arm["A"] else "dla", layer, prepare)
        if layer == 0 and name == NAMES[1] and self.arm["A"]:
            image, lookups = self.fixture.packed_image()
            self.emit("av.mapped_grains", "atu", layer,
                      self.fixture_cost.common_mac_lookup_ticks(lookups), lookups=lookups)
            original_image = layout.image
            try:
                layout.image = image
                result = packed_attention(layout, inputs, active_rows)
            finally:
                layout.image = original_image
            self.mapped_pim_activity[str(self.fixture.fabric.active.generation)] += 1
        else:
            result = packed_attention(layout, inputs, active_rows)
        result = result.reshape(self.batch, self.spec.heads, 1,
                                 context if name == NAMES[0] else self.spec.head_dim)
        reference = self.oracle.scores(layer, tensor, query) if name == NAMES[0] \
            else self.oracle.values(layer, tensor, query)
        if not np.isfinite(result).all() or result.tobytes() != reference.tobytes():
            raise ValueError(f"Packed PIM arithmetic mismatch at {name}/L{layer}/S{context}")
        self.checks["packed_pim_bitwise"] += 1
        for suffix, category in ((".wait", "sync"), (".kernel", "pim_compute"),
                                 (".readback", "transfer")):
            phase = self.service["components"][prefix + suffix]
            fields = {}
            if suffix == ".kernel":
                if phase["input_upload_bytes"] != [inputs.nbytes]:
                    raise ValueError("Native MAC input shape differs")
                fields["input_upload_bytes"] = inputs.nbytes
            if suffix == ".readback":
                if phase["read_bytes"] != [layout.physical_rows * 32]:
                    raise ValueError("Native readback shape differs")
                fields["read_bytes"] = phase["read_bytes"][0]
            self.emit(prefix + suffix, category, layer,
                      phase["nominal_ticks"], **fields)
        self.stats.gpu(prefix + ".output", "fused_output", layer, reduction)
        return result

    def after_token(self, token):
        if not self.arm["C"]:
            return
        begin = len(self.fixture.ledger.events)
        poll = self.hw.cost(8, 0, 4, 1, descriptor=False)
        self.stats.gpu("fixture.trigger_poll", "remap_sync", 0, poll)
        self.migration_ticks["remap_sync"] += poll.upper_ticks
        parameters = self.contract["C_fixture"]
        if token == parameters["trigger_after_token"]:
            self.fixture.prepare()
        if self.fixture.fabric.shadow is not None:
            self.fixture.fabric.copy_step(parameters["copy_chunk_words"])
            self.fixture.verify(self.layouts[(0, NAMES[1])].image, token, "copy_chunk")
            if self.fixture.fabric.state == "ready":
                self.fixture.fabric.activate()
        self.charge_migration(begin)
        self.migration_records.append(dict(
            token=token, generation=self.fixture.fabric.active.generation,
            copied_words=self.fixture.fabric.copied_words,
            state=self.fixture.fabric.state,
        ))
