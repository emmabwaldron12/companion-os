/// A single embedding entry stored in the cuckoo table.
/// Contains the vector, timestamps, and metadata for TTL/sync.
#[derive(Debug, Clone)]
pub struct EmbeddingEntry {
    /// The embedding vector (length = embedding_dim).
    pub(crate) vector: Vec<f32>,
    /// Unix timestamp (seconds) when this entry was last accessed.
    pub(crate) last_accessed: u64,
    /// Unix timestamp when this entry was created.
    pub(crate) created_at: u64,
    /// Number of times this entry was read via get().
    pub(crate) access_count: u64,
    /// Number of gradient updates applied.
    pub(crate) update_count: u64,
    /// Generation counter — incremented on every mutation.
    /// Used by touched-key tracking to detect changes since last sync.
    pub(crate) generation: u64,
}

impl EmbeddingEntry {
    /// Create a zero-initialized entry.
    pub fn new(dim: usize, now: u64) -> Self {
        Self {
            vector: vec![0.0; dim],
            last_accessed: now,
            created_at: now,
            access_count: 0,
            update_count: 0,
            generation: 0,
        }
    }

    /// Create from an existing vector.
    pub fn from_vec(vector: Vec<f32>, now: u64) -> Self {
        Self {
            vector,
            last_accessed: now,
            created_at: now,
            access_count: 0,
            update_count: 0,
            generation: 0,
        }
    }

    /// Get the embedding vector.
    #[inline]
    pub fn vector(&self) -> &[f32] {
        &self.vector
    }

    /// Get mutable reference to the embedding vector.
    #[inline]
    pub fn vector_mut(&mut self) -> &mut [f32] {
        &mut self.vector
    }

    /// Check if this entry has expired.
    #[inline]
    pub fn is_expired(&self, now: u64, ttl_seconds: u64) -> bool {
        ttl_seconds > 0 && now.saturating_sub(self.last_accessed) > ttl_seconds
    }

    /// Update the last_accessed timestamp and increment access count.
    #[inline]
    pub fn touch(&mut self, now: u64) {
        self.last_accessed = now;
        self.access_count += 1;
    }

    /// Increment the generation counter (marks as modified for sync).
    #[inline]
    pub fn bump_generation(&mut self) {
        self.generation += 1;
    }

    pub fn last_accessed(&self) -> u64 {
        self.last_accessed
    }

    pub fn created_at(&self) -> u64 {
        self.created_at
    }

    pub fn access_count(&self) -> u64 {
        self.access_count
    }

    pub fn update_count(&self) -> u64 {
        self.update_count
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }
}
