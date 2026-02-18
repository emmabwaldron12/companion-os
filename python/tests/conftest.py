import pytest
import numpy as np
from companion_embed import EmbeddingTable, EmbeddingTableConfig


@pytest.fixture
def basic_config():
    return EmbeddingTableConfig(embedding_dim=8, initial_capacity=64)


@pytest.fixture
def basic_table(basic_config):
    return EmbeddingTable(basic_config)


@pytest.fixture
def freq_config():
    return EmbeddingTableConfig(
        embedding_dim=8,
        initial_capacity=64,
        frequency_threshold=3,
        cms_epsilon=0.01,
        cms_delta=0.01,
    )


@pytest.fixture
def freq_table(freq_config):
    return EmbeddingTable(freq_config)


@pytest.fixture
def ttl_config():
    return EmbeddingTableConfig(
        embedding_dim=8,
        initial_capacity=64,
        ttl_seconds=2,
    )


@pytest.fixture
def ttl_table(ttl_config):
    return EmbeddingTable(ttl_config)


@pytest.fixture
def random_vec():
    def _make(dim=8):
        return np.random.randn(dim).astype(np.float32)
    return _make
