# CompanionOS

A companion AI memory system built on a **collisionless embedding table** with **cuckoo hashing**, inspired by [TikTok's Monolith](https://arxiv.org/abs/2209.07663).

## Key Features

- **Zero-collision embeddings** — every memory gets a unique vector via cuckoo hashing
- **O(1) worst-case lookup** — exactly 2 probes, deterministic latency
- **Frequency filtering** — count-min sketch gates admission, rare keys don't waste memory
- **TTL-based expiry** — memories decay naturally when not reinforced
- **Online gradient updates** — real-time learning from conversations
- **Incremental sync** — only modified embeddings are persisted

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full system design.

## Tech Stack

- **Rust** core — cuckoo hash table, count-min sketch, embedding table engine
- **Python** wrapper — numpy interop, ML-friendly API via PyO3/maturin

## Quick Start

```bash
# Install Rust + Python 3.10+
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
python -m venv .venv && source .venv/bin/activate
pip install maturin

# Build and install
maturin develop --release

# Run tests
cargo test --workspace     # Rust
pytest python/tests/       # Python
```

## Usage

```python
from companion_embed import EmbeddingTable, EmbeddingTableConfig
import numpy as np

config = EmbeddingTableConfig(
    embedding_dim=128,
    initial_capacity=65_536,
    ttl_seconds=86400,
    frequency_threshold=3,
)
table = EmbeddingTable(config)

table.put(42, np.random.randn(128).astype(np.float32))
vec = table.get(42)  # np.ndarray shape=(128,)
```
