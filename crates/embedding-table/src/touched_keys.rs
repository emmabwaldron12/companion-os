use std::collections::HashSet;

/// Tracks which keys have been modified since the last sync.
///
/// Implemented as a HashSet<u64> for exact key enumeration.
/// drain() returns all modified keys and clears the set.
#[derive(Debug, Clone, Default)]
pub struct TouchedKeySet {
    keys: HashSet<u64>,
}

impl TouchedKeySet {
    pub fn new() -> Self {
        Self {
            keys: HashSet::new(),
        }
    }

    /// Mark a key as modified.
    #[inline]
    pub fn mark(&mut self, key: u64) {
        self.keys.insert(key);
    }

    /// Check if a key has been modified since last drain.
    pub fn contains(&self, key: u64) -> bool {
        self.keys.contains(&key)
    }

    /// Drain all touched keys, clearing the set. Returns the keys.
    pub fn drain(&mut self) -> Vec<u64> {
        self.keys.drain().collect()
    }

    /// Number of touched keys.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Whether no keys have been touched.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Clear without returning keys.
    pub fn clear(&mut self) {
        self.keys.clear();
    }
}
