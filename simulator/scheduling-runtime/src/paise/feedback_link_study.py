"""Matched resident-K feedback with a finite concurrent return-link workload."""

from fractions import Fraction
from math import ceil, prod

from .c_key_migration import ResidentKeyStudyExecutor
from .feedback_rule_study import feedback_score
from .r2c2_feedback import EMAFeedback


def peer_workload(mode):
    if mode not in ("idle", "peer_export", "peer_export_sharded"):
        raise ValueError("Unknown shared return workload")
    counts = {"idle": 0, "peer_export": 4, "peer_export_sharded": 16}
    shards = 4 if mode == "peer_export_sharded" else 1
    geometry = dict(batch=1, layers=32//shards, kv_heads=32, context=4096, head_dim=128, element_bytes=2)
    return dict(policy="equal-share fluid service, independent return direction",
                peer_count=counts[mode],
                bytes_per_peer=2*prod(geometry.values()), tensor_geometry=geometry,
                shape_label=("8-layer shard of a 32-layer Llama2-7B KV shape; four shards per snapshot"
                             if shards > 1 else "Llama2-7B KV shape only"),
                release="first measured decode step; one finite export per peer")


class SharedReturnLane:
    """Conserve link service between one foreground stream and equal finite peers."""

    def __init__(self, clock_hz, cycle_ticks, bandwidth_gbs, peer_count, bytes_per_peer, start):
        if min(clock_hz, cycle_ticks, bandwidth_gbs, bytes_per_peer) <= 0 or peer_count < 0:
            raise ValueError("Invalid return-link capacity or competing work")
        self.cycle_ticks = cycle_ticks
        self.bytes_per_cycle = Fraction(str(bandwidth_gbs))*10**9*cycle_ticks/clock_hz
        self.peer_count = peer_count
        self.initial = peer_count*self.solo_ticks(bytes_per_peer)
        self.remaining = self.initial
        self.start = self.cursor = start
        self.solo = self.contended = self.foreground = 0

    def solo_ticks(self, byte_count):
        if byte_count < 0:
            raise ValueError("Negative transfer extent")
        return ceil(byte_count/self.bytes_per_cycle)*self.cycle_ticks

    def serve(self, arrival, native_ticks, output_bytes):
        if arrival < self.cursor or native_ticks != self.solo_ticks(output_bytes):
            raise ValueError("The return request disagrees with the native link timeline or rate")
        idle_work = min(arrival-self.cursor, self.remaining)
        self.remaining -= idle_work
        before = self.remaining
        extra = min(self.peer_count*native_ticks, before)
        self.remaining -= extra
        self.solo += idle_work
        self.contended += extra
        self.foreground += native_ticks
        self.cursor = arrival + native_ticks + extra
        return dict(arrival_tick=arrival, completion_tick=self.cursor, bytes=output_bytes,
                    native_ticks=native_ticks, extra_ticks=extra, peer_ticks_before=before,
                    peer_ticks_after=self.remaining, peer_ticks_since_previous=idle_work)

    def summary(self, end):
        if end < self.cursor:
            raise ValueError("Return request extends beyond decode completion")
        tail = min(end-self.cursor, self.remaining)
        remaining = self.remaining-tail
        peers = self.solo+tail+self.contended
        elapsed = end-self.start
        if self.initial != peers+remaining or self.foreground+peers > elapsed:
            raise ValueError("Finite link work or physical bandwidth was exceeded")
        return dict(start_tick=self.start, end_tick=end, decode_ticks=elapsed,
                    charged_native_ticks=self.foreground, foreground_contention_ticks=self.contended,
                    peer_service_during_foreground_ticks=self.contended,
                    peer_service_outside_foreground_ticks=self.solo+tail,
                    peer_initial_ticks=self.initial, peer_remaining_ticks=remaining,
                    link_idle_ticks=elapsed-self.foreground-peers)


class FeedbackLinkStudyExecutor(ResidentKeyStudyExecutor):
    """Compare real device dispatch while both arms retain the same K mirrors."""

    def __init__(self, *args, return_workload, **kwargs):
        super().__init__(*args, **kwargs)
        self.return_workload = return_workload
        self.return_lane = None
        self.return_rows = []
        self.gpu_since_sample = {}

    def start_return_lane(self):
        workload = self.return_workload
        occupied = sum(layout.physical_bytes for layout in self.layouts.values())
        occupied += workload["peer_count"]*workload["bytes_per_peer"]
        if occupied > self.hw.pim["memory_mib"]*1024**2:
            raise ValueError("Modeled peer caches exceed PIM capacity")
        self.return_lane = SharedReturnLane(self.hw.tick_hz, self.hw.pim["cycle_ticks"],
            self.hw.gpu["gpu_pim_bandwidth_GBs"], workload["peer_count"],
            workload["bytes_per_peer"], self.backend.now())

    def return_link_start(self, prefix, layer, arrival, native_ticks, output_bytes):
        if self.phase != "decode":
            return arrival
        receipt = self.return_lane.serve(arrival, native_ticks, output_bytes)
        extra = receipt["extra_ticks"]
        self.return_rows.append(dict(token=self.token, layer=layer, operator=prefix, **receipt))
        if extra:
            self.backend.elapse(extra)
            self.stats.record(prefix+".return_contention", "link_contention", layer, arrival, arrival+extra)
        return arrival+extra

    def _dispatch(self, name, layer, context, native, gpu):
        if self.feedback_rule == "static" or not self.is_pim(name, layer):
            return super()._dispatch(name, layer, context, native, gpu)
        if self.feedback_rule != "resident_scoped_subtract":
            raise ValueError("Shared-link feedback needs an explicit resident scope")
        key = layer, name
        state = self.feedback_states.get(key)
        if state is None:
            state = EMAFeedback(self.feedback_smoothing, self.feedback_window)
            self.feedback_states[key] = state
        profile = self.native_profile[name]
        predicted = profile["pim_ticks"] + profile["runtime_ticks"] - profile["common_kv_ticks"]
        gpu_prediction = profile["gpu_ticks"]
        incentive = gpu_prediction-predicted
        if incentive <= 0:
            raise ValueError("Idle calibration does not support the starting resident placement")
        old_eta = state.eta
        score = feedback_score("algorithm1_subtract", incentive, predicted, gpu_prediction, old_eta)
        probe = score <= 0 and self.gpu_since_sample.get(key,0) >= self.feedback_window
        self.stats.gpu(name+".placement", "scheduler", layer, self.hw.cost(40,16,12,1,descriptor=False))
        begin = self.backend.now()
        if score > 0 or probe:
            result = native()
            observed = self.backend.now()-begin
            state.observe(observed, predicted)
            self.gpu_since_sample[key] = 0
            self.stats.gpu(name+".feedback", "scheduler", layer,
                           self.hw.cost((self.feedback_window+2)*8,24,self.feedback_window+12,
                                        1,descriptor=False))
            resource = "pim"
        else:
            self._gpu_override = key
            try:
                result = gpu()
            finally:
                self._gpu_override = None
            self.gpu_since_sample[key] = self.gpu_since_sample.get(key,0)+1
            observed = None
            resource = "gpu"
        self.feedback_rows.append(dict(token=self.token, layer=layer, operator=name, context=context,
            static_incentive_ticks=incentive, predicted_pim_ticks=predicted, predicted_gpu_ticks=gpu_prediction,
            corrected_incentive_ticks=score, resource=resource, observed_pim_ticks=observed,
            eta_before=old_eta, eta_after=state.eta, samples=state.observations, updates=state.updates,
            resident_mirror_ticks=self.mirror_ticks.get(key,0), forced_probe=int(probe)))
        return result
