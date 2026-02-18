from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Optional, List, Tuple

from companion_embed._native import EmbeddingTable as _NativeTable
from companion_embed.config import EmbeddingTableConfig


class EmbeddingTable:
    """Collisionless embedding table with cuckoo hashing.

    Wraps the native Rust implementation with numpy convenience methods.

    Example::

        config = EmbeddingTableConfig(embedding_dim=128, ttl_seconds=86400)
        table = EmbeddingTable(config)

        table.put(42, np.random.randn(128).astype(np.float32))
        vec = table.get(42)  # np.ndarray or None
    """

    def __init__(self, config: EmbeddingTableConfig) -> None:
        self._config = config
        self._native = _NativeTable(config._to_native())

    def get(self, key: int) -> Optional[NDArray[np.float32]]:
        """Lookup a single embedding. Returns 1-D numpy array or None."""
        return self._native.get(key)

    def get_batch(self, keys: NDArray[np.uint64]) -> NDArray[np.float32]:
        """Batch lookup. Returns (len(keys), dim) array. Missing rows are NaN."""
        return self._native.get_batch(np.asarray(keys, dtype=np.uint64))

    def put(self, key: int, vector: NDArray[np.float32]) -> bool:
        """Store an embedding. Returns True if stored, False if frequency-filtered."""
        return self._native.put(key, np.asarray(vector, dtype=np.float32))

    def put_batch(
        self, keys: NDArray[np.uint64], vectors: NDArray[np.float32]
    ) -> List[bool]:
        """Batch store. vectors shape: (len(keys), dim)."""
        return self._native.put_batch(
            np.asarray(keys, dtype=np.uint64),
            np.asarray(vectors, dtype=np.float32),
        )

    def get_or_create(self, key: int) -> Optional[NDArray[np.float32]]:
        """Lookup or create with the configured init strategy.

        Returns None only if frequency-filtered.
        """
        return self._native.get_or_create(key)

    def update_gradient(
        self, key: int, gradient: NDArray[np.float32], lr: float
    ) -> bool:
        """In-place SGD step: emb[key] += lr * gradient."""
        return self._native.update_gradient(
            key, np.asarray(gradient, dtype=np.float32), lr
        )

    def update_gradient_batch(
        self,
        keys: NDArray[np.uint64],
        gradients: NDArray[np.float32],
        lr: float,
    ) -> List[bool]:
        """Batch SGD step."""
        return self._native.update_gradient_batch(
            np.asarray(keys, dtype=np.uint64),
            np.asarray(gradients, dtype=np.float32),
            lr,
        )

    def delete(self, key: int) -> bool:
        """Delete an embedding. Returns True if it existed."""
        return self._native.delete(key)

    def sweep_expired(self) -> int:
        """Remove expired entries. Returns count removed."""
        return self._native.sweep_expired()

    def drain_touched(self) -> NDArray[np.uint64]:
        """Get and clear all modified keys since last drain."""
        keys = self._native.drain_touched()
        return np.array(keys, dtype=np.uint64)

    def drain_touched_with_values(
        self,
    ) -> Tuple[NDArray[np.uint64], NDArray[np.float32]]:
        """Get modified (keys, embeddings) and clear the touched set."""
        return self._native.drain_touched_with_values()

    def __contains__(self, key: int) -> bool:
        return self._native.contains(key)

    def __len__(self) -> int:
        return len(self._native)

    @property
    def load_factor(self) -> float:
        return self._native.load_factor

    @property
    def capacity(self) -> int:
        return self._native.capacity

    @property
    def memory_usage_bytes(self) -> int:
        return self._native.memory_usage_bytes

    @property
    def config(self) -> EmbeddingTableConfig:
        return self._config

    def stats(self):
        """Get aggregate statistics."""
        return self._native.stats()

    def __repr__(self) -> str:
        return repr(self._native)
