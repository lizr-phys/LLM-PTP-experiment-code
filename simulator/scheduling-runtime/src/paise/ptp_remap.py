"""External-plan Active/Shadow prototype with metered incremental data copies.

All calls are serialized functional events. A chunk runs only after foreground
leases drain; writes BETWEEN chunks remain legal and mirror already copied
words. No target layout, trigger policy, GPU/PIM overlap or gem5 timing is chosen.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from .ptp_address import GrainTable, TableEntry, MappingFault, WORD_BYTES, LANES
from .ptp_resources import integer, mapping_table_bytes


class WouldBlock(RuntimeError):
    pass


@dataclass(eq=False)
class _Lease:
    table: GrainTable
    owner: object


class ActiveShadow:
    def __init__(self, table, store, ledger):
        if store.ledger is not ledger:
            raise ValueError("store and translator must share one work ledger")
        self.store = store
        self.ledger = ledger
        self._validate_budget(table)
        self._active = table
        self._shadow = None
        self._leases = {}
        self._changed = ()
        self._change_index = {}
        self._cursor = 0
        self.state = "idle"
        self.completed_migrations = 0
        self.ledger.record("mapping.initialization", "table_entry_writes", len(table.entries))

    @property
    def active(self):
        return self._active

    @property
    def shadow(self):
        return self._shadow

    @property
    def copied_words(self):
        return self._cursor

    @property
    def total_copy_words(self):
        return len(self._changed) * self.active.words_per_grain

    def _validate_budget(self, table):
        for entry in table.entries.values():
            end = (entry.physical_grain + 1) * table.words_per_grain
            if end > self.store.capacity_words:
                raise MappingFault("table exceeds the SAME fixed physical-word budget")

    @contextmanager
    def request(self):
        lease = _Lease(self.active, self)
        self._leases[id(lease)] = lease
        try:
            yield lease
        finally:
            self._leases.pop(id(lease), None)

    def _check_lease(self, lease):
        if self._leases.get(id(lease)) is not lease or lease.owner is not self:
            raise MappingFault("closed/foreign request lease")
        if lease.table is not self.active:
            raise MappingFault("request cannot combine mapping generations")

    def _drain(self, operation):
        self.ledger.record(operation, "drain_checks", 1)
        if self._leases:
            raise WouldBlock("foreground requests must complete; wait latency is unresolved")

    def _lookups(self, table, words, operation):
        grains = {word // table.words_per_grain for word in words}
        self.ledger.record(operation, "sram_lookups", len(grains))

    def read_many(self, lease, words):
        self._check_lease(lease)
        words = list(dict.fromkeys(integer(w, "packed_word") for w in words))
        addresses = {word: lease.table.resolve(word) for word in words}
        self._lookups(lease.table, words, "read.active")
        return {word: self.store.read(address, "read.data")
                for word, address in addresses.items()}

    def _already_copied(self, word):
        if self.shadow is None:
            return False
        grain, offset = divmod(word, self.active.words_per_grain)
        index = self._change_index.get(grain)
        return index is not None and index * self.active.words_per_grain + offset < self._cursor

    def write_many(self, lease, patches):
        self._check_lease(lease)
        active_addresses = {}
        normalized = {}
        # Validate the ENTIRE request before any word is modified.
        for word, (mask, payload) in patches.items():
            word = integer(word, "packed_word")
            mask = integer(mask, "lane mask", 1)
            payload = bytes(payload)
            if mask > 65535 or len(payload) != WORD_BYTES:
                raise ValueError("mask/payload must describe one complete physical word")
            active_addresses[word] = lease.table.resolve(word)
            normalized[word] = (mask, payload)
        # Failed initialization must not partially apply a multi-word update.
        for word, (mask, _) in normalized.items():
            if mask != 65535:
                self.store.require_initialized(active_addresses[word])
        self._lookups(lease.table, normalized, "write.active")
        mirrors = {word: self.shadow.resolve(word) for word in normalized
                   if self._already_copied(word)}
        if mirrors:
            self._lookups(self.shadow, mirrors, "write.shadow")
        for word, (mask, payload) in normalized.items():
            address = active_addresses[word]
            if mask == 65535:
                data = payload
            else:
                data = bytearray(self.store.read(address, "write.rmw"))
                for lane in range(LANES):
                    if mask & (1 << lane):
                        data[lane*2:lane*2+2] = payload[lane*2:lane*2+2]
                data = bytes(data)
                self.ledger.record("write.merge", "masked_merge_words", 1)
            self.store.write(address, data, "write.active")
            if word in mirrors:
                # The complete merged word is already available. No second RMW
                # read is needed; its extra routing and whole-word write are billed.
                self.ledger.record("write.shadow", "mirror_route_bytes", WORD_BYTES)
                self.store.write(mirrors[word], data, "write.shadow", "mirror_write_bytes")

    def prepare(self, replacements, target_validator=None):
        if self.state != "idle":
            raise ValueError("finish or abort the current migration first")
        if not callable(target_validator):
            raise ValueError("explicit target plan and target legality validator required")
        replacements = dict(replacements)
        if not replacements:
            raise ValueError("no target plan; user M3 layout is still pending")
        entries = dict(self.active.entries)
        occupied = {entry.physical_grain for entry in entries.values()}
        changed = {}
        for grain, target in replacements.items():
            grain = integer(grain, "logical grain")
            target = integer(target, "target physical grain")
            if grain not in entries or not entries[grain].valid:
                raise MappingFault("migration requires an existing valid source grain")
            old = entries[grain]
            if target == old.physical_grain:
                continue
            if target in occupied:
                raise MappingFault("prototype requires spare targets; in-place cycles unsupported")
            entries[grain] = TableEntry(target, old.kind, old.valid)
            changed[grain] = target
        if not changed:
            raise ValueError("identity plan does not perform a migration")
        shadow = GrainTable(self.active.granularity_bytes, entries,
                            self.active.generation + 1)
        self._validate_budget(shadow)
        # External policy must separately establish hardware/layout legality.
        target_validator(self.active, shadow)
        self._shadow = shadow
        self._changed = tuple(sorted(changed))
        self._change_index = {grain: i for i, grain in enumerate(self._changed)}
        self._cursor = 0
        self.state = "prepared"
        self.ledger.record("mapping.prepare", "plan_builds", 1)
        self.ledger.record("mapping.clone", "table_entry_copies", len(entries))
        self.ledger.record("mapping.patch", "table_entry_writes", len(changed))

    def copy_step(self, max_words):
        max_words = integer(max_words, "max_words", 1)
        if self.state not in ("prepared", "copying"):
            raise ValueError("no pending migration data")
        self._drain("migration.before_chunk")
        stop = min(self._cursor + max_words, self.total_copy_words)
        self.state = "copying"
        try:
            while self._cursor < stop:
                index, offset = divmod(self._cursor, self.active.words_per_grain)
                word = self._changed[index] * self.active.words_per_grain + offset
                self.ledger.record("migration.translate", "sram_lookups", 2)
                data = self.store.read(self.active.resolve(word), "migration.copy",
                                       "migration_read_bytes")
                self.store.write(self.shadow.resolve(word), data, "migration.copy",
                                 "migration_write_bytes")
                self._cursor += 1
            self.ledger.record("migration.progress", "migration_progress_updates", 1)
        except Exception:
            self.abort()
            raise
        if self._cursor == self.total_copy_words:
            self.state = "ready"
        return dict(copied_words=self._cursor, total_words=self.total_copy_words,
                    state=self.state)

    def activate(self):
        if self.state != "ready":
            raise ValueError("cannot activate an incomplete shadow image")
        self._drain("mapping.before_switch")
        self.ledger.record("mapping.activate", "table_switches", 1)
        self.ledger.record("mapping.retire", "retired_grains", len(self._changed))
        self._active = self.shadow
        self._reset_pending()
        self.completed_migrations += 1

    def _reset_pending(self):
        self._shadow = None
        self._changed = ()
        self._change_index = {}
        self._cursor = 0
        self.state = "idle"

    def abort(self):
        if self.shadow is not None:
            self.ledger.record("migration.abort", "migration_aborts", 1)
        # Old active data is authoritative throughout; partial targets stay
        # unreachable. This is NOT an erase/free operation with hidden timing.
        self._reset_pending()

    def footprint(self, entry_bits=None):
        return dict(
            mapping_entries_per_table=len(self.active.entries), table_copies=2,
            table_bytes=None if entry_bits is None else mapping_table_bytes(
                len(self.active.entries), entry_bits, 2),
            entry_bits=entry_bits, physical_capacity_bytes=self.store.capacity_words*WORD_BYTES,
            source_grains=len(self._changed), scratch_payload_bytes=WORD_BYTES,
            extra_control_metadata_bytes=None,
            note="32B streaming payload only; table descriptors/control metadata remain unresolved",
        )

