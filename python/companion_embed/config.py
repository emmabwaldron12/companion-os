from dataclasses import dataclass
from companion_embed._native import EmbeddingTableConfig as _NativeConfig


@dataclass
class EmbeddingTableConfig:
    """Configuration for an EmbeddingTable.

    Args:
        embedding_dim: Dimension of each embedding vector.
        initial_capacity: Number of unique keys before first rehash.
        ttl_seconds: Time-to-live for entries. 0 = no expiry.
        frequency_threshold: Minimum observation count before storing. 0 = store all.
        cms_epsilon: Count-min sketch error rate (only if frequency_threshold > 0).
        cms_delta: Count-min sketch error probability.
        max_load_factor: Cuckoo table rehash threshold.
        rehash_growth_factor: Cuckoo table growth factor on rehash.
        init_strategy: How to initialize new vectors.
            "zero", "uniform:low:high", or "normal:mean:std".
    """

    embedding_dim: int
    initial_capacity: int = 65_536
    ttl_seconds: int = 0
    frequency_threshold: int = 0
    cms_epsilon: float = 0.001
    cms_delta: float = 0.01
    max_load_factor: float = 0.5
    rehash_growth_factor: float = 2.0
    init_strategy: str = "zero"

    def _to_native(self) -> _NativeConfig:
        return _NativeConfig(
            embedding_dim=self.embedding_dim,
            initial_capacity=self.initial_capacity,
            ttl_seconds=self.ttl_seconds,
            frequency_threshold=self.frequency_threshold,
            cms_epsilon=self.cms_epsilon,
            cms_delta=self.cms_delta,
            max_load_factor=self.max_load_factor,
            rehash_growth_factor=self.rehash_growth_factor,
            init_strategy=self.init_strategy,
        )
