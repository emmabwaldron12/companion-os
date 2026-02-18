import numpy as np
import pytest
from companion_embed import EmbeddingTable, EmbeddingTableConfig


class TestBasicOperations:
    def test_put_and_get(self, basic_table, random_vec):
        vec = random_vec()
        assert basic_table.put(1, vec) is True
        result = basic_table.get(1)
        assert result is not None
        np.testing.assert_array_almost_equal(result, vec)

    def test_get_nonexistent(self, basic_table):
        assert basic_table.get(999) is None

    def test_delete(self, basic_table, random_vec):
        basic_table.put(1, random_vec())
        assert basic_table.delete(1) is True
        assert basic_table.get(1) is None
        assert basic_table.delete(1) is False

    def test_contains(self, basic_table, random_vec):
        basic_table.put(42, random_vec())
        assert 42 in basic_table
        assert 43 not in basic_table

    def test_len(self, basic_table, random_vec):
        assert len(basic_table) == 0
        basic_table.put(1, random_vec())
        basic_table.put(2, random_vec())
        assert len(basic_table) == 2

    def test_update_overwrites(self, basic_table):
        vec1 = np.ones(8, dtype=np.float32)
        vec2 = np.ones(8, dtype=np.float32) * 2
        basic_table.put(1, vec1)
        basic_table.put(1, vec2)
        result = basic_table.get(1)
        np.testing.assert_array_almost_equal(result, vec2)
        assert len(basic_table) == 1


class TestGradientUpdate:
    def test_gradient_update(self, basic_table):
        vec = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32)
        grad = np.ones(8, dtype=np.float32) * 0.1
        basic_table.put(1, vec)

        assert basic_table.update_gradient(1, grad, lr=1.0) is True
        result = basic_table.get(1)
        expected = vec + 0.1
        np.testing.assert_array_almost_equal(result, expected)

    def test_gradient_nonexistent(self, basic_table):
        grad = np.ones(8, dtype=np.float32)
        assert basic_table.update_gradient(999, grad, lr=0.1) is False

    def test_gradient_dimension_mismatch(self, basic_table, random_vec):
        basic_table.put(1, random_vec())
        with pytest.raises(ValueError):
            basic_table.update_gradient(1, np.ones(4, dtype=np.float32), lr=0.1)


class TestBatchOperations:
    def test_batch_put_and_get(self, basic_table):
        keys = np.array([1, 2, 3], dtype=np.uint64)
        vecs = np.random.randn(3, 8).astype(np.float32)
        results = basic_table.put_batch(keys, vecs)
        assert results == [True, True, True]

        batch = basic_table.get_batch(keys)
        assert batch.shape == (3, 8)
        np.testing.assert_array_almost_equal(batch, vecs)

    def test_batch_get_missing(self, basic_table):
        keys = np.array([1, 2, 3], dtype=np.uint64)
        batch = basic_table.get_batch(keys)
        assert batch.shape == (3, 8)
        assert np.all(np.isnan(batch))


class TestTouchedKeys:
    def test_drain_touched(self, basic_table, random_vec):
        basic_table.put(1, random_vec())
        basic_table.put(2, random_vec())
        touched = basic_table.drain_touched()
        assert set(touched) == {1, 2}
        # Second drain should be empty
        assert len(basic_table.drain_touched()) == 0

    def test_drain_touched_with_values(self, basic_table, random_vec):
        v1 = random_vec()
        basic_table.put(1, v1)
        keys, vecs = basic_table.drain_touched_with_values()
        assert len(keys) == 1
        assert keys[0] == 1
        np.testing.assert_array_almost_equal(vecs[0], v1)


class TestStats:
    def test_stats(self, basic_table, random_vec):
        basic_table.put(1, random_vec())
        basic_table.get(1)
        stats = basic_table.stats()
        assert stats.entries == 1
        assert stats.total_puts == 1
        assert stats.total_gets == 1

    def test_load_factor(self, basic_table, random_vec):
        assert basic_table.load_factor == 0.0
        for i in range(10):
            basic_table.put(i, random_vec())
        assert basic_table.load_factor > 0

    def test_memory_usage(self, basic_table, random_vec):
        basic_table.put(1, random_vec())
        assert basic_table.memory_usage_bytes > 0


class TestManyEntries:
    def test_scale(self, basic_table):
        n = 1000
        for i in range(n):
            vec = np.full(8, float(i), dtype=np.float32)
            basic_table.put(i, vec)
        assert len(basic_table) == n
        for i in range(n):
            result = basic_table.get(i)
            assert result is not None
            assert result[0] == float(i)
