/// Configuration for an EmbeddingTable.
#[derive(Debug, Clone)]
pub struct EmbeddingTableConfig {
    /// Dimension of each embedding vector.
    pub embedding_dim: usize,

    /// Initial capacity (number of unique keys before first rehash).
    pub initial_capacity: usize,

    /// Time-to-live in seconds. Entries not accessed within this window
    /// are eligible for eviction. 0 means no expiry.
    pub ttl_seconds: u64,

    /// Minimum frequency count before an embedding is persisted.
    /// Keys seen fewer times are tracked in the sketch but not stored.
    /// 0 means no frequency filtering.
    pub frequency_threshold: u32,

    /// Count-min sketch error rate. Only used if frequency_threshold > 0.
    pub cms_epsilon: f64,

    /// Count-min sketch error probability. Only used if frequency_threshold > 0.
    pub cms_delta: f64,

    /// Max load factor for the underlying cuckoo table.
    pub max_load_factor: f64,

    /// Cuckoo table rehash growth factor.
    pub rehash_growth_factor: f64,

    /// Initialization strategy for new embeddings.
    pub init_strategy: InitStrategy,
}

/// How to initialize new embedding vectors.
#[derive(Debug, Clone)]
pub enum InitStrategy {
    /// All zeros.
    Zero,
    /// Uniform random in [low, high).
    Uniform { low: f32, high: f32 },
    /// Gaussian with given mean and standard deviation.
    Normal { mean: f32, std: f32 },
}

impl Default for EmbeddingTableConfig {
    fn default() -> Self {
        Self {
            embedding_dim: 128,
            initial_capacity: 65_536,
            ttl_seconds: 0,
            frequency_threshold: 0,
            cms_epsilon: 0.001,
            cms_delta: 0.01,
            max_load_factor: 0.5,
            rehash_growth_factor: 2.0,
            init_strategy: InitStrategy::Zero,
        }
    }
}
