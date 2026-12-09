"""Re-run physical integration cases for the changed engine, plus grain edges."""
import unittest
from unittest.mock import patch
from test_ptp_fixture import FixtureBridgeTests
from paise.ptp_chunked_remap import ChunkTranslatedActiveShadow
from paise.ptp_address import GrainTable,TableEntry,WordStore,UninitializedRead
from paise.ptp_resources import WorkLedger

class ChunkedBridgeTests(FixtureBridgeTests):
    def make(self):
        with patch("paise.ptp_fixture.ActiveShadow",ChunkTranslatedActiveShadow):
            return super().make()

class GrainBoundaryTests(unittest.TestCase):
    def test_cross_grain_chunk_resolves_each_base_once_and_mirrors_exactly(self):
        ledger=WorkLedger();table=GrainTable(64,{0:TableEntry(0),1:TableEntry(1)})
        store=WordStore(8,ledger)
        store.initialize(table,b"".join(bytes([i+5])*32 for i in range(4)))
        fabric=ChunkTranslatedActiveShadow(table,store,ledger)
        fabric.prepare({0:2,1:3},lambda old,new:None)
        start=len(ledger.events);fabric.copy_step(3)
        lookups=sum(e.units for e in ledger.events[start:] if e.operation=="migration.translate")
        self.assertEqual(lookups,4)
        self.assertEqual(fabric.copied_words,3)
        payload=bytearray(32);payload[0:2]=b"\x34\x12"
        with fabric.request() as lease:fabric.write_many(lease,{2:(1,payload),3:(1,payload)})
        self.assertEqual(store.inspect(6),store.inspect(2))
        fabric.copy_step(1);fabric.activate()
        for logical in range(4):
            expected=bytearray(bytes([logical+5])*32)
            if logical>=2:expected[0:2]=b"\x34\x12"
            self.assertEqual(store.inspect(fabric.active.resolve(logical)),bytes(expected))
        copies=[e for e in ledger.events if e.operation=="migration.copy"]
        self.assertEqual(sum(e.units for e in copies if e.resource=="migration_read_bytes"),128)
        self.assertEqual(sum(e.units for e in copies if e.resource=="migration_write_bytes"),128)
    def test_failed_copy_never_publishes_a_partial_shadow(self):
        ledger=WorkLedger();table=GrainTable(64,{0:TableEntry(0)});store=WordStore(4,ledger)
        store.write(0,bytes([9])*32,"partial")
        fabric=ChunkTranslatedActiveShadow(table,store,ledger)
        fabric.prepare({0:1},lambda old,new:None)
        with self.assertRaises(UninitializedRead):fabric.copy_step(2)
        self.assertEqual(fabric.state,"idle");self.assertEqual(fabric.active.generation,0)
        self.assertEqual(store.inspect(0),bytes([9])*32)
        self.assertEqual(ledger.totals().get("table_switches",0),0)
        self.assertEqual(ledger.totals()["migration_aborts"],1)
if __name__=="__main__":unittest.main()
