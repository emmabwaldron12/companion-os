import numpy as np
from companion_embed import EmbeddingTable, EmbeddingTableConfig


class TestFrequencyFilter:
    def test_below_threshold_filtered(self, freq_table, random_vec):
        vec = random_vec()
        # threshold=3, first two puts should be filtered
        assert freq_table.put(1, vec) is False
        assert freq_table.put(1, vec) is False
        assert freq_table.get(1) is None
        assert len(freq_table) == 0

    def test_meets_threshold_stored(self, freq_table, random_vec):
        vec = random_vec()
        freq_table.put(1, vec)  # count=1
        freq_table.put(1, vec)  # count=2
        assert freq_table.put(1, vec) is True  # count=3, meets threshold
        assert freq_table.get(1) is not None
        assert len(freq_table) == 1

    def test_different_keys_independent(self, freq_table, random_vec):
        vec = random_vec()
        # Key 1: 3 puts
        for _ in range(3):
            freq_table.put(1, vec)
        # Key 2: only 1 put
        freq_table.put(2, vec)

        assert 1 in freq_table
        assert 2 not in freq_table

    def test_no_filtering_when_threshold_zero(self, basic_table, random_vec):
        vec = random_vec()
        assert basic_table.put(1, vec) is True
        assert basic_table.get(1) is not None

    def test_stats_track_filtered(self, freq_table, random_vec):
        vec = random_vec()
        freq_table.put(1, vec)  # filtered
        freq_table.put(2, vec)  # filtered
        stats = freq_table.stats()
        assert stats.total_filtered == 2
