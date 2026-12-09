"""Cache immutable grain translations WITHIN a quiescent copy chunk.

This changes executed lookup operations, not the latency of a lookup. Identical
32B reads/writes, copy cursor, foreground mirroring and switch protocol remain.
"""
from .ptp_remap import ActiveShadow
from .ptp_resources import integer

class ChunkTranslatedActiveShadow(ActiveShadow):
    def copy_step(self,max_words):
        max_words=integer(max_words,"max_words",1)
        if self.state not in ("prepared","copying"):raise ValueError("no pending migration data")
        self._drain("migration.before_chunk")
        stop=min(self._cursor+max_words,self.total_copy_words)
        self.state="copying"
        try:
            while self._cursor<stop:
                index,offset=divmod(self._cursor,self.active.words_per_grain)
                grain=self._changed[index]
                span=min(stop-self._cursor,self.active.words_per_grain-offset)
                # Tables are immutable and no foreground lease is live in this
                # synchronous chunk; a contiguous grain has linear word offsets.
                base=grain*self.active.words_per_grain
                source=self.active.resolve(base);target=self.shadow.resolve(base)
                self.ledger.record("migration.translate","sram_lookups",2)
                for local in range(offset,offset+span):
                    data=self.store.read(source+local,"migration.copy","migration_read_bytes")
                    self.store.write(target+local,data,"migration.copy","migration_write_bytes")
                    self._cursor+=1
            self.ledger.record("migration.progress","migration_progress_updates",1)
        except Exception:
            self.abort();raise
        if self._cursor==self.total_copy_words:self.state="ready"
        return dict(copied_words=self._cursor,total_words=self.total_copy_words,state=self.state)
