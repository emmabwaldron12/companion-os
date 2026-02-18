import time
import numpy as np
from companion_embed import EmbeddingTable, EmbeddingTableConfig


class TestExpiry:
    def test_entry_accessible_before_ttl(self, ttl_table, random_vec):
        vec = random_vec()
        ttl_table.put(1, vec)
        # Immediate access should work
        assert ttl_table.get(1) is not None

    def test_sweep_removes_expired(self, ttl_table, random_vec):
        vec = random_vec()
        ttl_table.put(1, vec)
        assert len(ttl_table) == 1

        # Wait for TTL to expire (ttl_seconds=2)
        time.sleep(3)
        removed = ttl_table.sweep_expired()
        assert removed >= 1
        assert len(ttl_table) == 0

    def test_lazy_expiry_on_get(self, ttl_table, random_vec):
        vec = random_vec()
        ttl_table.put(1, vec)

        # Wait for TTL to expire
        time.sleep(3)
        # get() should trigger lazy removal
        assert ttl_table.get(1) is None

    def test_touch_resets_ttl(self, ttl_table, random_vec):
        vec = random_vec()
        ttl_table.put(1, vec)

        # Access before expiry to reset TTL
        time.sleep(1)
        assert ttl_table.get(1) is not None  # resets last_accessed

        # Wait another second — should still be alive (TTL=2, reset 1s ago)
        time.sleep(1)
        assert ttl_table.get(1) is not None

    def test_no_expiry_when_ttl_zero(self, basic_table, random_vec):
        vec = random_vec()
        basic_table.put(1, vec)
        # No TTL set, sweep should remove nothing
        removed = basic_table.sweep_expired()
        assert removed == 0
        assert basic_table.get(1) is not None
