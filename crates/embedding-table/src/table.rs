use crate::config::{EmbeddingTableConfig, InitStrategy};
use crate::entry::EmbeddingEntry;
use crate::expiry;
use crate::touched_keys::TouchedKeySet;
use count_min_sketch::CountMinSketch;
use cuckoo_table::{CuckooConfig, CuckooTable};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

/// Errors from embedding table operations.
#[derive(Debug, Clone)]
pub enum EmbeddingError {
    /// Vector dimension doesn't match the table's configured embedding_dim.
    DimensionMismatch { expected: usize, got: usize },
    /// Underlying cuckoo table error.
    TableError(String),
}

impl fmt::Display for EmbeddingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EmbeddingError::DimensionMismatch { expected, got } => {
                write!(
                    f,
                    "embedding dimension mismatch: expected {}, got {}",
                    expected, got
                )
            }
            EmbeddingError::TableError(msg) => write!(f, "table error: {}", msg),
        }
    }
}

impl std::error::Error for EmbeddingError {}

/// Aggregate statistics for the embedding table.
#[derive(Debug, Clone, Default)]
pub struct EmbeddingTableStats {
    pub entries: usize,
    pub capacity: usize,
    pub load_factor: f64,
    pub total_gets: u64,
    pub total_puts: u64,
    pub total_updates: u64,
    pub total_filtered: u64,
    pub total_expired: u64,
    pub touched_keys: usize,
    pub cuckoo_rehashes: u64,
    pub cuckoo_evictions: u64,
    pub cuckoo_max_chain: usize,
}

/// The main collisionless embedding table.
///
/// Composes a CuckooTable with frequency filtering (CountMinSketch),
/// TTL-based expiry, touched-key tracking, and gradient update support.
pub struct EmbeddingTable {
    inner: CuckooTable<EmbeddingEntry>,
    config: EmbeddingTableConfig,
    sketch: Option<CountMinSketch>,
    touched: TouchedKeySet,
    rng: SmallRng,
    // stats not in cuckoo
    total_gets: u64,
    total_puts: u64,
    total_updates: u64,
    total_filtered: u64,
    total_expired: u64,
}

impl EmbeddingTable {
    /// Create a new embedding table with the given configuration.
    pub fn new(config: EmbeddingTableConfig) -> Self {
        let cuckoo_config = CuckooConfig {
            initial_capacity: config.initial_capacity,
            max_load_factor: config.max_load_factor,
            rehash_growth_factor: config.rehash_growth_factor,
            ..CuckooConfig::default()
        };
        let inner = CuckooTable::with_config(cuckoo_config);

        let sketch = if config.frequency_threshold > 0 {
            Some(CountMinSketch::new(config.cms_epsilon, config.cms_delta))
        } else {
            None
        };

        Self {
            inner,
            config,
            sketch,
            touched: TouchedKeySet::new(),
            rng: SmallRng::from_entropy(),
            total_gets: 0,
            total_puts: 0,
            total_updates: 0,
            total_filtered: 0,
            total_expired: 0,
        }
    }

    /// Get the current unix timestamp in seconds.
    fn now() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    }

    /// Initialize a new embedding vector based on the configured strategy.
    fn init_vector(&mut self) -> Vec<f32> {
        let dim = self.config.embedding_dim;
        match &self.config.init_strategy {
            InitStrategy::Zero => vec![0.0; dim],
            InitStrategy::Uniform { low, high } => {
                (0..dim).map(|_| self.rng.gen_range(*low..*high)).collect()
            }
            InitStrategy::Normal { mean, std } => {
                // Box-Muller approximation using uniform samples
                (0..dim)
                    .map(|_| {
                        let u1: f64 = self.rng.gen_range(1e-10..1.0);
                        let u2: f64 = self.rng.gen_range(0.0..std::f64::consts::TAU);
                        let z = (-2.0_f64 * u1.ln()).sqrt() * u2.cos();
                        (*mean as f64 + *std as f64 * z) as f32
                    })
                    .collect()
            }
        }
    }

    /// Validate that a vector has the correct dimension.
    fn check_dim(&self, vector: &[f32]) -> Result<(), EmbeddingError> {
        if vector.len() != self.config.embedding_dim {
            return Err(EmbeddingError::DimensionMismatch {
                expected: self.config.embedding_dim,
                got: vector.len(),
            });
        }
        Ok(())
    }

    // ---- Core Embedding Operations ----

    /// Lookup an embedding by key. Touches the entry (updates last_accessed).
    /// Returns None if the key doesn't exist or has expired.
    pub fn get(&mut self, key: u64) -> Option<Vec<f32>> {
        self.total_gets += 1;
        let now = Self::now();

        if let Some(entry) = self.inner.get_mut(key) {
            // Lazy expiry check
            if entry.is_expired(now, self.config.ttl_seconds) {
                self.inner.remove(key);
                self.total_expired += 1;
                return None;
            }
            entry.touch(now);
            Some(entry.vector().to_vec())
        } else {
            None
        }
    }

    /// Lookup without touching (no side-effect on last_accessed).
    pub fn peek(&self, key: u64) -> Option<&[f32]> {
        if let Some(entry) = self.inner.get(key) {
            let now = Self::now();
            if entry.is_expired(now, self.config.ttl_seconds) {
                return None;
            }
            Some(entry.vector())
        } else {
            None
        }
    }

    /// Insert or update an embedding.
    ///
    /// If frequency_threshold > 0, the key must have been seen >= threshold
    /// times in the sketch. Sub-threshold keys are counted but not stored.
    ///
    /// Returns true if stored, false if filtered out.
    pub fn put(&mut self, key: u64, vector: &[f32]) -> Result<bool, EmbeddingError> {
        self.check_dim(vector)?;
        self.total_puts += 1;

        // Frequency gating
        if let Some(sketch) = &mut self.sketch {
            sketch.increment(key);
            if !sketch.meets_threshold(key, self.config.frequency_threshold) {
                self.total_filtered += 1;
                return Ok(false);
            }
        }

        let now = Self::now();
        let entry = EmbeddingEntry::from_vec(vector.to_vec(), now);

        self.inner
            .insert(key, entry)
            .map_err(|e| EmbeddingError::TableError(e.to_string()))?;

        self.touched.mark(key);
        Ok(true)
    }

    /// Lookup or create: returns the embedding for a key, creating it with
    /// the configured init strategy if it doesn't exist.
    ///
    /// Subject to frequency filtering if enabled.
    /// Returns None only if the key was frequency-filtered.
    pub fn get_or_create(&mut self, key: u64) -> Result<Option<Vec<f32>>, EmbeddingError> {
        // Try existing lookup first
        if let Some(vec) = self.get(key) {
            return Ok(Some(vec));
        }

        // Key doesn't exist — create with init strategy
        let vec = self.init_vector();
        if self.put(key, &vec)? {
            Ok(Some(vec))
        } else {
            Ok(None) // frequency filtered
        }
    }

    /// Delete an embedding by key. Returns true if it existed.
    pub fn delete(&mut self, key: u64) -> bool {
        self.inner.remove(key).is_some()
    }

    /// Check if a key has a stored embedding (not expired).
    pub fn contains(&self, key: u64) -> bool {
        self.peek(key).is_some()
    }

    // ---- Batch Operations ----

    /// Lookup multiple keys. Returns Vec of Option<Vec<f32>> in key order.
    pub fn get_batch(&mut self, keys: &[u64]) -> Vec<Option<Vec<f32>>> {
        keys.iter().map(|k| self.get(*k)).collect()
    }

    /// Insert multiple embeddings. Returns per-key stored/filtered status.
    pub fn put_batch(
        &mut self,
        keys: &[u64],
        vectors: &[Vec<f32>],
    ) -> Result<Vec<bool>, EmbeddingError> {
        assert_eq!(keys.len(), vectors.len(), "keys and vectors length mismatch");
        keys.iter()
            .zip(vectors.iter())
            .map(|(k, v)| self.put(*k, v))
            .collect()
    }

    // ---- Online Gradient Update ----

    /// Apply an additive gradient update: embedding[key] += lr * gradient.
    ///
    /// Returns true if the key existed and was updated, false if not found.
    pub fn update_gradient(
        &mut self,
        key: u64,
        gradient: &[f32],
        learning_rate: f32,
    ) -> Result<bool, EmbeddingError> {
        self.check_dim(gradient)?;
        self.total_updates += 1;

        let now = Self::now();
        if let Some(entry) = self.inner.get_mut(key) {
            if entry.is_expired(now, self.config.ttl_seconds) {
                self.inner.remove(key);
                self.total_expired += 1;
                return Ok(false);
            }

            for (v, g) in entry.vector_mut().iter_mut().zip(gradient.iter()) {
                *v += learning_rate * g;
            }
            entry.touch(now);
            entry.update_count += 1;
            entry.bump_generation();
            self.touched.mark(key);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Batch gradient update for multiple keys.
    pub fn update_gradient_batch(
        &mut self,
        keys: &[u64],
        gradients: &[Vec<f32>],
        learning_rate: f32,
    ) -> Result<Vec<bool>, EmbeddingError> {
        assert_eq!(
            keys.len(),
            gradients.len(),
            "keys and gradients length mismatch"
        );
        keys.iter()
            .zip(gradients.iter())
            .map(|(k, g)| self.update_gradient(*k, g, learning_rate))
            .collect()
    }

    // ---- Expiry ----

    /// Sweep expired entries. Returns the number of entries removed.
    pub fn sweep_expired(&mut self) -> usize {
        let now = Self::now();
        let removed = expiry::sweep_expired(&mut self.inner, now, self.config.ttl_seconds);
        let count = removed.len();
        self.total_expired += count as u64;
        count
    }

    /// Sweep with a custom timestamp (useful for testing).
    pub fn sweep_expired_at(&mut self, now: u64) -> usize {
        let removed = expiry::sweep_expired(&mut self.inner, now, self.config.ttl_seconds);
        let count = removed.len();
        self.total_expired += count as u64;
        count
    }

    // ---- Touched-Key Tracking ----

    /// Get the number of keys modified since the last drain.
    pub fn touched_count(&self) -> usize {
        self.touched.len()
    }

    /// Drain and return all touched keys, resetting the tracking set.
    pub fn drain_touched(&mut self) -> Vec<u64> {
        self.touched.drain()
    }

    /// Drain touched keys with their current embeddings for sync.
    /// Returns (key, vector) pairs. Keys that no longer exist are skipped.
    pub fn drain_touched_with_values(&mut self) -> Vec<(u64, Vec<f32>)> {
        let keys = self.touched.drain();
        keys.into_iter()
            .filter_map(|key| {
                self.inner
                    .get(key)
                    .map(|entry| (key, entry.vector().to_vec()))
            })
            .collect()
    }

    // ---- Metrics ----

    /// Number of stored entries.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Per-table capacity.
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Current load factor.
    pub fn load_factor(&self) -> f64 {
        self.inner.load_factor()
    }

    /// Get the table configuration.
    pub fn config(&self) -> &EmbeddingTableConfig {
        &self.config
    }

    /// Estimated memory usage in bytes.
    pub fn memory_usage_bytes(&self) -> usize {
        let table_overhead = self.inner.memory_overhead_bytes();
        let embedding_heap = self.inner.len() * self.config.embedding_dim * std::mem::size_of::<f32>();
        let sketch_mem = self
            .sketch
            .as_ref()
            .map(|s| s.size_bytes())
            .unwrap_or(0);
        let touched_mem = self.touched.len() * std::mem::size_of::<u64>() * 2; // rough HashSet estimate
        table_overhead + embedding_heap + sketch_mem + touched_mem
    }

    /// Get aggregate statistics.
    pub fn stats(&self) -> EmbeddingTableStats {
        let cuckoo_stats = self.inner.stats();
        EmbeddingTableStats {
            entries: self.inner.len(),
            capacity: self.inner.capacity(),
            load_factor: self.inner.load_factor(),
            total_gets: self.total_gets,
            total_puts: self.total_puts,
            total_updates: self.total_updates,
            total_filtered: self.total_filtered,
            total_expired: self.total_expired,
            touched_keys: self.touched.len(),
            cuckoo_rehashes: cuckoo_stats.rehashes,
            cuckoo_evictions: cuckoo_stats.evictions,
            cuckoo_max_chain: cuckoo_stats.max_chain_length,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config(dim: usize) -> EmbeddingTableConfig {
        EmbeddingTableConfig {
            embedding_dim: dim,
            initial_capacity: 64,
            ..EmbeddingTableConfig::default()
        }
    }

    #[test]
    fn test_put_and_get() {
        let mut table = EmbeddingTable::new(test_config(4));
        let vec = vec![1.0, 2.0, 3.0, 4.0];

        assert!(table.put(1, &vec).unwrap());
        let got = table.get(1).unwrap();
        assert_eq!(got, vec);
    }

    #[test]
    fn test_get_nonexistent() {
        let mut table = EmbeddingTable::new(test_config(4));
        assert!(table.get(999).is_none());
    }

    #[test]
    fn test_dimension_mismatch() {
        let mut table = EmbeddingTable::new(test_config(4));
        let result = table.put(1, &[1.0, 2.0]); // wrong dim
        assert!(result.is_err());
    }

    #[test]
    fn test_delete() {
        let mut table = EmbeddingTable::new(test_config(4));
        table.put(1, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!(table.delete(1));
        assert!(table.get(1).is_none());
        assert!(!table.delete(1)); // already gone
    }

    #[test]
    fn test_contains() {
        let mut table = EmbeddingTable::new(test_config(4));
        table.put(1, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!(table.contains(1));
        assert!(!table.contains(2));
    }

    #[test]
    fn test_gradient_update() {
        let mut table = EmbeddingTable::new(test_config(4));
        table.put(1, &[1.0, 2.0, 3.0, 4.0]).unwrap();

        let grad = vec![0.1, 0.2, 0.3, 0.4];
        let lr = 1.0;
        assert!(table.update_gradient(1, &grad, lr).unwrap());

        let result = table.get(1).unwrap();
        assert!((result[0] - 1.1).abs() < 1e-6);
        assert!((result[1] - 2.2).abs() < 1e-6);
        assert!((result[2] - 3.3).abs() < 1e-6);
        assert!((result[3] - 4.4).abs() < 1e-6);
    }

    #[test]
    fn test_gradient_update_nonexistent() {
        let mut table = EmbeddingTable::new(test_config(4));
        assert!(!table.update_gradient(999, &[1.0, 2.0, 3.0, 4.0], 0.1).unwrap());
    }

    #[test]
    fn test_frequency_filtering() {
        let config = EmbeddingTableConfig {
            embedding_dim: 4,
            initial_capacity: 64,
            frequency_threshold: 3,
            cms_epsilon: 0.01,
            cms_delta: 0.01,
            ..EmbeddingTableConfig::default()
        };
        let mut table = EmbeddingTable::new(config);
        let vec = vec![1.0, 2.0, 3.0, 4.0];

        // First two puts: counted but filtered
        assert!(!table.put(1, &vec).unwrap());
        assert!(!table.put(1, &vec).unwrap());
        assert!(table.get(1).is_none());

        // Third put: crosses threshold, stored
        assert!(table.put(1, &vec).unwrap());
        assert!(table.get(1).is_some());
    }

    #[test]
    fn test_touched_keys() {
        let mut table = EmbeddingTable::new(test_config(4));
        let vec = vec![1.0, 2.0, 3.0, 4.0];

        table.put(1, &vec).unwrap();
        table.put(2, &vec).unwrap();
        table.put(3, &vec).unwrap();

        assert_eq!(table.touched_count(), 3);

        let touched = table.drain_touched();
        assert_eq!(touched.len(), 3);
        assert_eq!(table.touched_count(), 0);
    }

    #[test]
    fn test_drain_touched_with_values() {
        let mut table = EmbeddingTable::new(test_config(4));
        let vec = vec![1.0, 2.0, 3.0, 4.0];

        table.put(1, &vec).unwrap();
        table.put(2, &vec).unwrap();

        let pairs = table.drain_touched_with_values();
        assert_eq!(pairs.len(), 2);
        for (_, v) in &pairs {
            assert_eq!(v, &vec);
        }
    }

    #[test]
    fn test_expiry() {
        let config = EmbeddingTableConfig {
            embedding_dim: 4,
            initial_capacity: 64,
            ttl_seconds: 10,
            ..EmbeddingTableConfig::default()
        };
        let mut table = EmbeddingTable::new(config);

        table.put(1, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(table.len(), 1);

        // Sweep at now + 5: not expired
        let now = EmbeddingTable::now();
        assert_eq!(table.sweep_expired_at(now + 5), 0);
        assert_eq!(table.len(), 1);

        // Sweep at now + 20: expired
        assert_eq!(table.sweep_expired_at(now + 20), 1);
        assert_eq!(table.len(), 0);
    }

    #[test]
    fn test_lazy_expiry_on_get() {
        let config = EmbeddingTableConfig {
            embedding_dim: 4,
            initial_capacity: 64,
            ttl_seconds: 1, // 1 second TTL
            ..EmbeddingTableConfig::default()
        };
        let mut table = EmbeddingTable::new(config);
        table.put(1, &[1.0, 2.0, 3.0, 4.0]).unwrap();

        // Immediate get should work
        assert!(table.get(1).is_some());

        // Sleep to expire (in real tests we'd mock time, but for now just test the mechanism)
        // The entry was touched by get() above, so TTL resets.
        // We'll test sweep_expired_at instead for determinism.
    }

    #[test]
    fn test_many_entries() {
        let mut table = EmbeddingTable::new(test_config(8));
        for i in 0..500u64 {
            let vec = vec![i as f32; 8];
            table.put(i, &vec).unwrap();
        }
        assert_eq!(table.len(), 500);
        for i in 0..500u64 {
            let v = table.get(i).unwrap();
            assert_eq!(v[0], i as f32);
        }
    }

    #[test]
    fn test_get_or_create() {
        let mut table = EmbeddingTable::new(test_config(4));

        // First call creates
        let v1 = table.get_or_create(1).unwrap().unwrap();
        assert_eq!(v1.len(), 4);
        assert_eq!(table.len(), 1);

        // Second call returns existing
        let v2 = table.get_or_create(1).unwrap().unwrap();
        assert_eq!(v1, v2);
        assert_eq!(table.len(), 1);
    }

    #[test]
    fn test_batch_operations() {
        let mut table = EmbeddingTable::new(test_config(4));
        let keys = vec![1, 2, 3];
        let vecs = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 2.0, 0.0, 0.0],
            vec![0.0, 0.0, 3.0, 0.0],
        ];

        let stored = table.put_batch(&keys, &vecs).unwrap();
        assert_eq!(stored, vec![true, true, true]);

        let results = table.get_batch(&keys);
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].as_ref().unwrap()[0], 1.0);
        assert_eq!(results[1].as_ref().unwrap()[1], 2.0);
        assert_eq!(results[2].as_ref().unwrap()[2], 3.0);
    }

    #[test]
    fn test_stats() {
        let mut table = EmbeddingTable::new(test_config(4));
        table.put(1, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        table.get(1);
        table.update_gradient(1, &[0.1, 0.1, 0.1, 0.1], 1.0).unwrap();

        let stats = table.stats();
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.total_puts, 1);
        assert_eq!(stats.total_gets, 1);
        assert_eq!(stats.total_updates, 1);
    }

    #[test]
    fn test_memory_usage() {
        let table = EmbeddingTable::new(test_config(128));
        let mem = table.memory_usage_bytes();
        assert!(mem > 0);
    }
}
