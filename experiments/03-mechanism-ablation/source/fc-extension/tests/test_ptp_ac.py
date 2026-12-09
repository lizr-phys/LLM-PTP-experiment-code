"""Functional A/C checks only: no gem5 process and no performance experiment."""
import random
import struct
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paise.layout import Layout, ColumnSequentialLayout
from paise.ptp_resources import WorkLedger, ServiceRule, UnspecifiedCost, mapping_table_bytes
from paise.ptp_address import (AddressTranslator, LayoutRouter, GrainTable, TableEntry,
                               WordStore, MappingFault, UninitializedRead, pim_word_address)
from paise.ptp_remap import ActiveShadow, WouldBlock


def fixture(layout, data, granularity, spare=2):
    ledger = WorkLedger()
    image = layout.pack(data).tobytes()
    grains = (len(image) + granularity - 1) // granularity
    table = GrainTable(granularity, {i: TableEntry(i) for i in range(grains)})
    memory = WordStore((grains + spare) * table.words_per_grain, ledger)
    memory.initialize(table, image)
    fabric = ActiveShadow(table, memory, ledger)
    return AddressTranslator(LayoutRouter(layout), fabric), fabric, memory, ledger


def small_fabric():
    ledger = WorkLedger()
    table = GrainTable(64, {0: TableEntry(0), 1: TableEntry(1)})
    memory = WordStore(8, ledger)
    image = b"".join(bytes([20 + i]) * 32 for i in range(4))
    memory.initialize(table, image)
    return ActiveShadow(table, memory, ledger), memory, ledger


def functional_target_validator(old, new):
    # TEST ONLY: capacity/injectivity are checked by the engine. This is NOT a
    # validator for legal PIM MAC command geometry or a user-selected M3 layout.
    if old.granularity_bytes != new.granularity_bytes:
        raise ValueError("test target changed its management granularity")


def inspect_image(fabric, memory, nbytes):
    return b"".join(memory.inspect(fabric.active.resolve(i))
                    for i in range(nbytes // 32))


def patch(lane, bits):
    payload = bytearray(32)
    struct.pack_into("<H", payload, lane * 2, bits)
    return (1 << lane, payload)


class AddressTests(unittest.TestCase):
    def test_k_routing_and_kv_updates_match_existing_layout_bitwise(self):
        for granularity in (32, 16384):
            with self.subTest(granularity=granularity):
                layout = Layout(5, 65, 17, 2, 4)
                data = ((np.arange(5*65*17).reshape(5,65,17) % 31)-15).astype(np.float16)/32
                atu, fabric, memory, _ = fixture(layout, data, granularity)
                np.testing.assert_array_equal(
                    np.frombuffer(atu.read(0, data.nbytes), np.uint16), data.view(np.uint16).ravel())
                for position in (0, 63, 64):
                    values = np.full((5,17), (position+1)/128, np.float16)
                    atu.kv_update("k", position, values)
                    layout.k_update(position, values)
                    self.assertEqual(inspect_image(fabric, memory, layout.physical_bytes),
                                     layout.image.tobytes())

    def test_transposed_v_updates_cross_word_and_256_column_boundaries(self):
        layout = ColumnSequentialLayout(2, 3, 260, 1, 1)
        data = ((np.arange(1560).reshape(2,3,260) % 13)-6).astype(np.float16)/16
        atu, fabric, memory, _ = fixture(layout, data, 32)
        for position in (15,16,255,256,259):
            values = np.full((2,3), (position+1)/512, np.float16)
            atu.kv_update("v", position, values)
            layout.v_update(position, values)
            self.assertEqual(inspect_image(fabric,memory,layout.physical_bytes),
                             layout.image.tobytes())

    def test_masked_write_preserves_other_lanes_and_bills_rmw(self):
        data = np.arange(16,dtype=np.float16).reshape(1,1,16)
        atu, fabric, memory, ledger = fixture(Layout(1,1,16,1,1),data,32)
        before = ledger.totals()
        atu.write(2, struct.pack("<H",0x8000))  # preserve the negative-zero bit pattern
        after = ledger.totals()
        expected = data.view(np.uint16).copy().ravel()
        expected[1] = 0x8000
        np.testing.assert_array_equal(np.frombuffer(atu.read(0,32),np.uint16),expected)
        self.assertEqual(after.get("pim_read_bytes",0)-before.get("pim_read_bytes",0),32)
        self.assertEqual(after["pim_write_bytes"]-before["pim_write_bytes"],32)
        self.assertEqual(after["masked_merge_words"]-before.get("masked_merge_words",0),1)

    def test_full_word_write_has_no_unnecessary_old_word_read(self):
        atu, _, _, ledger = fixture(Layout(1,1,16,1,1),
                                    np.zeros((1,1,16),np.float16),32)
        before = ledger.totals().get("pim_read_bytes",0)
        bits = np.arange(16,dtype=np.uint16) | 0x7c00
        atu.write(0,bits.tobytes())
        self.assertEqual(ledger.totals().get("pim_read_bytes",0),before)
        self.assertEqual(atu.read(0,32),bits.tobytes())

    def test_management_granularity_does_not_remove_lane_routing_work(self):
        counts = []
        for granularity in (32,16384):
            atu, _, _, ledger = fixture(Layout(1,1,32,1,1),
                                       np.zeros((1,1,32),np.float16),granularity)
            before = ledger.totals()
            atu.write(0,np.arange(32,dtype=np.float16).tobytes())
            after = ledger.totals()
            counts.append((after["sram_lookups"]-before.get("sram_lookups",0),
                           after["fp16_lane_routes"]-before.get("fp16_lane_routes",0)))
        self.assertEqual(counts,[(2,32),(1,32)])

    def test_invalid_or_duplicate_request_has_no_partial_write(self):
        atu, fabric, memory, _ = fixture(Layout(1,1,16,1,1),
                                        np.zeros((1,1,16),np.float16),32)
        before = inspect_image(fabric,memory,atu.router.layout.physical_bytes)
        bad = [lambda: atu.write(1,b"\x00\x00"),
               lambda: atu.read(0,33),
               lambda: atu.write_lanes([(0,1),(16,2)]),
               lambda: atu.write_lanes([(0,1),(0,2)]),
               lambda: atu.write_lanes([(0,65536)]),
               lambda: atu.kv_update("k",0,np.zeros((1,16),np.float32))]
        for call in bad:
            with self.assertRaises((ValueError,TypeError)):
                call()
        self.assertEqual(before,inspect_image(fabric,memory,len(before)))

    def test_invalid_entry_and_uninitialized_data_fail_explicitly(self):
        table = GrainTable(32,{0:TableEntry(0,valid=False)})
        with self.assertRaises(MappingFault):
            table.resolve(0)
        memory = WordStore(1,WorkLedger())
        with self.assertRaises(UninitializedRead):
            memory.read(0,"test")
        with self.assertRaises(ValueError):
            GrainTable(None,{0:TableEntry(0)})

    def test_zero_padding_initialization_is_not_free(self):
        layout = Layout(1,1,1,1,4)
        _, _, _, ledger = fixture(layout,np.ones((1,1,1),np.float16),16384)
        self.assertEqual(ledger.totals()["pim_write_bytes"],layout.physical_bytes)

    def test_physical_address_fields_match_backend_geometry_and_fig13(self):
        from paise.paper import decode_aquabolt
        expected = {
            0:(0,0,12,0), 8:(0,1,12,0), 16:(0,0,14,0),
            32:(0,0,12,8), 32*8:(0,2,12,0),
            32*64:(1,0,12,0), 32*64*2:(0,0,16,0),
        }
        for word,fields in expected.items():
            location = pim_word_address(word,7,512,2,12)
            self.assertEqual(tuple(location[k] for k in ("channel","bank","row","column")),fields)
            decoded = decode_aquabolt(location["address"])
            self.assertEqual(decoded["offset"],14)
            for key in ("channel","rank","bank","row","column"):
                self.assertEqual(decoded[key],location[key])
        addresses = {pim_word_address(word,0,512,2,12)["address"]
                     for word in range(2*64*32*2)}
        self.assertEqual(len(addresses),2*64*32*2)
        with self.assertRaises(ValueError):
            pim_word_address(0,0,512,2,13)

    def test_router_keeps_image_lane_ownership(self):
        for group in (1,4):
            layout = Layout(5,65,17,2,group)
            router = LayoutRouter(layout)
            visited = set()
            for element in range(router.elements):
                address = router.route(element)
                self.assertNotIn(address,visited)
                visited.add(address)


class RemapTests(unittest.TestCase):
    def test_updates_before_after_copy_and_before_switch_are_preserved(self):
        fabric, memory, ledger = small_fabric()
        expected = [bytearray(memory.inspect(i)) for i in range(4)]
        fabric.prepare({0:2,1:3},functional_target_validator)
        fabric.copy_step(1)  # word0 copied, word1 is not copied yet
        for word,lane,bits in ((0,3,0x3456),(1,4,0x789a)):
            with fabric.request() as lease:
                fabric.write_many(lease,{word:patch(lane,bits)})
            struct.pack_into("<H",expected[word],lane*2,bits)
        with self.assertRaises(ValueError):
            fabric.activate()
        fabric.copy_step(100)
        self.assertEqual(fabric.state,"ready")
        with fabric.request() as lease:
            fabric.write_many(lease,{0:patch(15,0x1357)})
        struct.pack_into("<H",expected[0],30,0x1357)
        self.assertEqual(fabric.active.generation,0)
        fabric.activate()
        self.assertEqual(fabric.active.generation,1)
        self.assertEqual(fabric.completed_migrations,1)
        for word,data in enumerate(expected):
            self.assertEqual(memory.inspect(fabric.active.resolve(word)),bytes(data))
        totals = ledger.totals()
        self.assertEqual(totals["migration_read_bytes"],128)
        self.assertEqual(totals["migration_write_bytes"],128)
        self.assertEqual(totals["mirror_write_bytes"],64)

    def test_copy_and_switch_wait_for_inflight_requests(self):
        fabric, _, _ = small_fabric()
        fabric.prepare({0:2},functional_target_validator)
        with fabric.request() as lease:
            with self.assertRaises(WouldBlock):
                fabric.copy_step(1)
            self.assertEqual(fabric.read_many(lease,[0])[0],bytes([20])*32)
        fabric.copy_step(2)
        with fabric.request():
            with self.assertRaises(WouldBlock):
                fabric.activate()
        fabric.activate()
        with self.assertRaises(MappingFault):
            fabric.read_many(lease,[0])

    def test_read_uses_active_until_complete_activation(self):
        fabric, memory, _ = small_fabric()
        fabric.prepare({0:2},functional_target_validator)
        fabric.copy_step(1)
        self.assertEqual(fabric.active.entries[0].physical_grain,0)
        self.assertEqual(memory.inspect(4),memory.inspect(0))
        with fabric.request() as lease:
            self.assertEqual(fabric.read_many(lease,[0])[0],memory.inspect(0))
        fabric.copy_step(1)
        fabric.activate()
        self.assertEqual(fabric.active.entries[0].physical_grain,2)

    def test_target_capacity_alias_and_missing_policy_are_rejected(self):
        fabric, _, _ = small_fabric()
        for plan,validator in (({0:1},functional_target_validator),
                               ({0:2,1:2},functional_target_validator),
                               ({0:4},functional_target_validator),
                               ({0:2},None),
                               ({},functional_target_validator),
                               ({0:0},functional_target_validator)):
            with self.subTest(plan=plan):
                with self.assertRaises(ValueError):
                    fabric.prepare(plan,validator)
                self.assertEqual(fabric.state,"idle")
                self.assertEqual(fabric.active.generation,0)

    def test_user_validator_can_reject_before_any_state_change(self):
        fabric, _, _ = small_fabric()
        def reject(old,new):
            raise ValueError("user PIM layout constraints not satisfied")
        with self.assertRaises(ValueError):
            fabric.prepare({0:2},reject)
        self.assertIsNone(fabric.shadow)

    def test_abort_keeps_old_data_and_stops_mirroring(self):
        fabric, memory, _ = small_fabric()
        fabric.prepare({0:2},functional_target_validator)
        fabric.copy_step(1)
        before = memory.inspect(4)
        fabric.abort()
        with fabric.request() as lease:
            fabric.write_many(lease,{0:patch(0,9)})
        self.assertEqual(memory.inspect(4),before)
        self.assertEqual(fabric.active.entries[0].physical_grain,0)

    def test_failed_copy_aborts_instead_of_publishing_partial_data(self):
        ledger = WorkLedger()
        table = GrainTable(64,{0:TableEntry(0)})
        memory = WordStore(4,ledger)
        memory.write(0,bytes([7])*32,"partial_test_initialization")
        fabric = ActiveShadow(table,memory,ledger)
        fabric.prepare({0:1},functional_target_validator)
        with self.assertRaises(UninitializedRead):
            fabric.copy_step(2)
        self.assertEqual(fabric.state,"idle")
        self.assertEqual(fabric.active.entries[0].physical_grain,0)
        self.assertEqual(ledger.totals()["migration_aborts"],1)

    def test_second_migration_can_reuse_retired_source_after_drain(self):
        fabric, memory, _ = small_fabric()
        fabric.prepare({0:2},functional_target_validator)
        fabric.copy_step(2); fabric.activate()
        fabric.prepare({0:0},functional_target_validator)
        fabric.copy_step(2); fabric.activate()
        self.assertEqual(fabric.active.generation,2)
        self.assertEqual(memory.inspect(0),bytes([20])*32)

    def test_randomized_interleaving_matches_canonical_bytes(self):
        for seed in (7,11,23):
            rng = random.Random(seed)
            fabric,memory,_ = small_fabric()
            expected = [bytearray(memory.inspect(i)) for i in range(4)]
            fabric.prepare({0:2,1:3},functional_target_validator)
            for step in range(40):
                word,lane,bits = rng.randrange(4),rng.randrange(16),rng.randrange(65536)
                with fabric.request() as lease:
                    fabric.write_many(lease,{word:patch(lane,bits)})
                struct.pack_into("<H",expected[word],lane*2,bits)
                if fabric.state != "ready" and (step % 3 == 0):
                    fabric.copy_step(1)
                for index,data in enumerate(expected):
                    self.assertEqual(memory.inspect(fabric.active.resolve(index)),bytes(data))
            self.assertEqual(fabric.state,"ready")
            fabric.activate()
            for index,data in enumerate(expected):
                self.assertEqual(memory.inspect(fabric.active.resolve(index)),bytes(data))

    def test_table_snapshot_is_immutable_and_foreign_lease_fails(self):
        fabric,_,_ = small_fabric()
        other,_,_ = small_fabric()
        with self.assertRaises(TypeError):
            fabric.active.entries[0] = TableEntry(3)
        with other.request() as lease:
            with self.assertRaises(MappingFault):
                fabric.read_many(lease,[0])


class ResourceTests(unittest.TestCase):
    def test_unknown_cost_is_null_and_cannot_be_reported_as_zero(self):
        ledger = WorkLedger()
        ledger.record("copy","migration_read_bytes",64)
        result = ledger.estimate()
        self.assertIsNone(result["total_ticks"])
        self.assertEqual(result["unresolved_resources"],["migration_read_bytes"])
        with self.assertRaises(UnspecifiedCost):
            ledger.require_complete({})

    def test_explicit_toy_rules_obey_pipeline_and_serial_sum(self):
        # Arithmetic test constants only; not research hardware parameters.
        ledger = WorkLedger()
        ledger.record("read","read",96)
        ledger.record("lookup","lookup",3)
        rules = {"read":ServiceRule(32,2,5,2),"lookup":ServiceRule(1,1,3,1)}
        result = ledger.require_complete(rules)
        self.assertEqual(result["known_component_ticks"],{"lookup":5,"read":7})
        self.assertEqual(result["total_ticks"],12)
        self.assertFalse(result["formal_performance_ready"])

    def test_invalid_service_rules_and_counts_are_rejected(self):
        for values in ((32,0,1,1),(32,1,0,1),(32,1,1,0),(32,1,1,1.5)):
            with self.assertRaises(ValueError):
                ServiceRule(*values)
        with self.assertRaises(ValueError):
            WorkLedger().record("bad","bytes",-1)

    def test_capacity_accounts_for_two_tables_without_invented_entry_width(self):
        self.assertEqual(mapping_table_bytes(3,17),14)
        fabric,_,_ = small_fabric()
        self.assertIsNone(fabric.footprint()["table_bytes"])
        self.assertEqual(fabric.footprint(64)["table_bytes"],32)
        self.assertEqual(fabric.footprint()["scratch_payload_bytes"],32)
        with self.assertRaises(ValueError):
            mapping_table_bytes(3,None)


if __name__ == "__main__":
    unittest.main()

