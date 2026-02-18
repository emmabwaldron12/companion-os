use rand::Rng;
use siphasher::sip::SipHasher13;
use std::hash::Hasher;

/// A pair of independent hash functions for the two cuckoo tables.
/// Uses SipHash-1-3 with two different key pairs for speed + good distribution.
#[derive(Debug, Clone)]
pub struct SipHashPair {
    key0: (u64, u64),
    key1: (u64, u64),
}

impl SipHashPair {
    /// Create a new hash pair with random seeds.
    pub fn new() -> Self {
        let mut rng = rand::thread_rng();
        Self {
            key0: (rng.gen(), rng.gen()),
            key1: (rng.gen(), rng.gen()),
        }
    }

    /// Create with explicit seeds (for deterministic testing).
    pub fn with_seeds(key0: (u64, u64), key1: (u64, u64)) -> Self {
        Self { key0, key1 }
    }

    /// Hash for table 0.
    #[inline]
    pub fn h0(&self, key: u64) -> u64 {
        let mut hasher = SipHasher13::new_with_keys(self.key0.0, self.key0.1);
        hasher.write_u64(key);
        hasher.finish()
    }

    /// Hash for table 1.
    #[inline]
    pub fn h1(&self, key: u64) -> u64 {
        let mut hasher = SipHasher13::new_with_keys(self.key1.0, self.key1.1);
        hasher.write_u64(key);
        hasher.finish()
    }

    /// Create a new pair with fresh random seeds (for rehashing).
    pub fn reseeded(&self) -> Self {
        Self::new()
    }
}

impl Default for SipHashPair {
    fn default() -> Self {
        Self::new()
    }
}

/// Hash a u64 key for use with the count-min sketch (arbitrary bytes variant).
/// Uses SipHash-1-3 with a given seed.
#[inline]
pub fn sip_hash_with_seed(key: u64, seed_k0: u64, seed_k1: u64) -> u64 {
    let mut hasher = SipHasher13::new_with_keys(seed_k0, seed_k1);
    hasher.write_u64(key);
    hasher.finish()
}
