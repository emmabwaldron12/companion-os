# CompanionOS — Collisionless Embedding Table Architecture

## Overview

CompanionOS uses a **collisionless embedding table** built on **cuckoo hashing** for its memory system, inspired by TikTok's [Monolith](https://arxiv.org/abs/2209.07663) recommendation system. Every user, conversation, preference, and memory fragment gets a unique embedding vector that is never conflated with another — eliminating the silent quality degradation caused by hash collisions in traditional embedding tables.

The core is written in **Rust** for performance, exposed to **Python** via PyO3/maturin for ML ergonomics and numpy interop.

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────┐
│  Python Layer  (companion_embed)                        │
│  ┌────────────┐  ┌──────────┐                           │
│  │  table.py   │  │ config.py│                           │
│  │  (Pythonic  │  │ (dataclass│                          │
│  │   wrapper)  │  │  config)  │                          │
│  └──────┬──────┘  └────┬─────┘                           │
│         │              │                                 │
│  ───────┴──────────────┴──────────────────────────────   │
│         PyO3 FFI Boundary  (_native module)              │
│  ┌──────────────────────────────────────────────────┐    │
│  │  companion-embed-py  (cdylib)                    │    │
│  │  PyEmbeddingTable, PyConfig, numpy conversions   │    │
│  └──────────────────┬───────────────────────────────┘    │
└─────────────────────┼───────────────────────────────────┘
                      │
┌─────────────────────┼───────────────────────────────────┐
│  Rust Core          │                                    │
│  ┌──────────────────┴───────────────────────────────┐   │
│  │  embedding-table                                  │   │
│  │  ┌─────────────┐ ┌────────────┐ ┌─────────────┐  │   │
│  │  │ EmbeddingTbl│ │ FreqGate   │ │ TouchedKeys │  │   │
│  │  │ (main API)  │ │ (admission)│ │ (sync track)│  │   │
│  │  └──────┬──────┘ └─────┬──────┘ └─────────────┘  │   │
│  │         │               │                          │   │
│  │  ┌──────┴──────┐ ┌─────┴──────────┐               │   │
│  │  │ Expiry/TTL  │ │ Gradient Update│               │   │
│  │  └─────────────┘ └────────────────┘               │   │
│  └──────────────────┬───────────────────────────────┘   │
│                     │                                    │
│  ┌──────────────────┴──────┐  ┌───────────────────────┐ │
│  │  cuckoo-table           │  │  count-min-sketch     │ │
│  │  CuckooTable<K,V>       │  │  CountMinSketch       │ │
│  │  (generic hash table)   │  │  (frequency counter)  │ │
│  │  - 2 tables + 2 hashes  │  │  - fixed memory       │ │
│  │  - eviction chains      │  │  - O(1) increment     │ │
│  │  - cycle detection      │  │  - approximate count  │ │
│  │  - auto rehash          │  │                       │ │
│  └─────────────────────────┘  └───────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

---

## Why Cuckoo Hashing?

Traditional embedding tables use `index = hash(feature_id) % table_size`. When unique IDs exceed the table size, multiple IDs **collide** and share the same embedding vector. TikTok's Monolith paper measured 7.73% collision rates for user IDs on MovieLens — hundreds of thousands of features with degraded representations.

**Cuckoo hashing** eliminates this entirely:

- **Every unique ID gets its own slot** — zero collisions, guaranteed.
- **O(1) worst-case lookup** — exactly 2 probes (one per table), deterministic latency.
- **O(1) amortized insert** — with eviction chains and automatic rehashing.
- **O(1) delete** — no tombstones, slot immediately reusable.
- **Dynamic sizing** — table grows as new IDs appear.

### How It Works

Two arrays `T0` and `T1` of equal size, two independent hash functions `h0` and `h1`. A key `k` lives at exactly one of: `T0[h0(k)]` or `T1[h1(k)]`.

**Lookup**: Check `T0[h0(k)]`, then `T1[h1(k)]`. Done. Two probes, always.

**Insert**: Try placing at `T0[h0(k)]`. If occupied, **evict** the occupant and place the new key. The evicted key tries `T1[h1(evicted)]`. If that's occupied too, evict again and bounce back to T0. This "cuckoo" chain continues until an empty slot is found or a cycle is detected (bounded at `6·ln(capacity)` steps), triggering a rehash with fresh hash seeds.

**Delete**: Find the key in T0 or T1, set slot to `None`. No tombstones needed.

---

## Monolith Features Adapted for CompanionOS

### 1. Frequency Filtering (Count-Min Sketch)

Before storing an embedding, a key must be observed >= `frequency_threshold` times. A **count-min sketch** (~54KB fixed memory) tracks approximate occurrence counts. Rare/one-off keys never get embeddings — this saves memory and avoids underfitting on sparse data.

**Companion AI mapping**: A user mentioning a topic once in passing doesn't create a persistent memory. Repeated mentions cross the threshold and earn a dedicated embedding.

### 2. Expirable Embeddings (TTL)

Each entry tracks a `last_accessed` timestamp. Two expiry mechanisms work together:
- **Lazy expiry**: On `get()`, check if the entry has expired → remove and return `None`.
- **Eager sweep**: Periodic `sweep_expired()` scans all entries, reclaiming memory.

TTL is configurable per table. **Companion AI mapping**: Episodic memories (what happened yesterday) decay faster; personality traits and core preferences persist longer.

### 3. Touched-Key Tracking (Incremental Sync)

A `HashSet<u64>` records every key modified since the last sync. `drain_touched_with_values()` returns only changed `(key, embedding)` pairs — no full-table dump needed.

**Companion AI mapping**: After a conversation, only the memories that changed get persisted to disk/cloud. Directly maps to Monolith's minute-level incremental parameter sync between Training-PS and Serving-PS.

### 4. Online Gradient Updates

```
embedding[key] += learning_rate * gradient
```

Supports real-time learning from conversations without batch retraining. The companion's understanding of the user updates immediately as interactions happen.

---

## Crate Structure

```
companion-os/
├── Cargo.toml                          # Workspace root
├── pyproject.toml                      # Maturin build config
│
├── crates/
│   ├── cuckoo-table/                   # Generic cuckoo hash table
│   │   └── src/
│   │       ├── lib.rs                  # Public re-exports
│   │       ├── table.rs               # CuckooTable<K,V> core implementation
│   │       ├── hash.rs                # SipHash pair (h0, h1) with reseeding
│   │       └── error.rs              # CuckooError enum
│   │
│   ├── count-min-sketch/              # Probabilistic frequency filter
│   │   └── src/
│   │       └── lib.rs                 # CountMinSketch struct
│   │
│   ├── embedding-table/              # Composes cuckoo + sketch for embeddings
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── table.rs              # EmbeddingTable (main API)
│   │       ├── entry.rs              # EmbeddingEntry (vector + metadata)
│   │       ├── config.rs             # EmbeddingTableConfig
│   │       ├── expiry.rs             # TTL sweep logic
│   │       └── touched_keys.rs       # Dirty-key tracking for sync
│   │
│   └── companion-embed-py/           # PyO3 bindings (cdylib)
│       └── src/
│           ├── lib.rs                # #[pymodule] _native
│           ├── py_table.rs           # #[pyclass] EmbeddingTable
│           ├── py_config.rs          # #[pyclass] Config
│           └── conversions.rs        # numpy <-> &[f32] helpers
│
└── python/
    ├── companion_embed/              # Pythonic wrapper layer
    │   ├── __init__.py
    │   ├── table.py                  # EmbeddingTable wrapper with numpy
    │   └── config.py                 # Dataclass configuration
    └── tests/
        ├── test_table.py
        ├── test_frequency_filter.py
        └── test_expiry.py
```

---

## API Quick Reference

### Rust — EmbeddingTable

```rust
let config = EmbeddingTableConfig {
    embedding_dim: 128,
    initial_capacity: 65_536,
    ttl_seconds: 86_400,        // 24h expiry
    frequency_threshold: 3,      // seen 3x before stored
    ..Default::default()
};
let mut table = EmbeddingTable::new(config);

// Store & retrieve
table.put(user_id, &embedding_vec)?;
let vec: Option<&[f32]> = table.get(user_id);

// Online learning
table.update_gradient(user_id, &gradient, 0.01)?;

// Incremental sync
let changed: Vec<(u64, Vec<f32>)> = table.drain_touched_with_values();

// Memory management
let removed: usize = table.sweep_expired();
```

### Python — companion_embed

```python
from companion_embed import EmbeddingTable, EmbeddingTableConfig

config = EmbeddingTableConfig(
    embedding_dim=128,
    initial_capacity=65_536,
    ttl_seconds=86400,
    frequency_threshold=3,
)
table = EmbeddingTable(config)

# Store/retrieve (numpy arrays)
table.put(user_id, np.random.randn(128).astype(np.float32))
vec = table.get(user_id)  # np.ndarray or None

# Batch ops
vecs = table.get_batch(np.array([1, 2, 3], dtype=np.uint64))

# Online learning
table.update_gradient(user_id, gradient, lr=0.01)

# Sync only what changed
keys, embeddings = table.drain_touched_with_values()

# Maintenance
removed = table.sweep_expired()
```

---

## Memory Budget

| Scale | Embeddings | Dim | Memory |
|-------|-----------|-----|--------|
| Small | 65K | 128 | ~50 MB |
| Medium | 250K | 128 | ~190 MB |
| Large | 1M | 128 | ~750 MB |
| XL | 1M | 256 | ~1.4 GB |

Per-entry breakdown at dim=128: 72 bytes inline metadata + 512 bytes heap (128 × 4-byte floats) = ~584 bytes. Count-min sketch: ~54 KB fixed. Scales linearly with entry count.

---

## References

- [Monolith: Real Time Recommendation System With Collisionless Embedding Table](https://arxiv.org/abs/2209.07663) — Liu et al., ORSUM@RecSys 2022
- [Cuckoo Hashing](https://en.wikipedia.org/wiki/Cuckoo_hashing) — Pagh & Rodler, 2001
- [Count-Min Sketch](https://en.wikipedia.org/wiki/Count%E2%80%93min_sketch) — Cormode & Muthukrishnan, 2005
- [ByteDance Monolith Source](https://github.com/bytedance/monolith)
- [PyO3 User Guide](https://pyo3.rs/)
- [maturin](https://www.maturin.rs/)
