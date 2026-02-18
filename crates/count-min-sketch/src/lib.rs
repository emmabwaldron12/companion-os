use rand::Rng;
use siphasher::sip::SipHasher13;
use std::hash::Hasher;

/// A Count-Min Sketch for approximate frequency counting.
///
/// Uses `depth` independent hash functions over a `width`-column array.
/// Space: `depth * width` u32 counters.
///
/// Guarantees:
/// - `estimate(key) >= true_count(key)` always (never undercounts)
/// - `estimate(key) <= true_count(key) + epsilon * total_count` with probability `1 - delta`
#[derive(Debug, Clone)]
pub struct CountMinSketch {
    counters: Vec<Vec<u32>>,
    seeds: Vec<(u64, u64)>,
    width: usize,
    depth: usize,
    total_count: u64,
}

impl CountMinSketch {
    /// Create from desired error bounds.
    ///
    /// - `epsilon`: error factor (smaller = more accurate, more memory).
    ///   Typical: 0.001 to 0.01.
    /// - `delta`: error probability (smaller = more confident, more rows).
    ///   Typical: 0.01 to 0.1.
    pub fn new(epsilon: f64, delta: f64) -> Self {
        assert!(epsilon > 0.0, "epsilon must be positive");
        assert!(delta > 0.0 && delta < 1.0, "delta must be in (0, 1)");

        let width = (std::f64::consts::E / epsilon).ceil() as usize;
        let depth = (1.0 / delta).ln().ceil() as usize;
        Self::with_dimensions(width.max(1), depth.max(1))
    }

    /// Create with explicit dimensions.
    pub fn with_dimensions(width: usize, depth: usize) -> Self {
        assert!(width > 0, "width must be positive");
        assert!(depth > 0, "depth must be positive");

        let mut rng = rand::thread_rng();
        let seeds: Vec<(u64, u64)> = (0..depth).map(|_| (rng.gen(), rng.gen())).collect();
        let counters = vec![vec![0u32; width]; depth];

        Self {
            counters,
            seeds,
            width,
            depth,
            total_count: 0,
        }
    }

    /// Hash a key for a given row.
    #[inline]
    fn hash_for_row(&self, key: u64, row: usize) -> usize {
        let (k0, k1) = self.seeds[row];
        let mut hasher = SipHasher13::new_with_keys(k0, k1);
        hasher.write_u64(key);
        (hasher.finish() % self.width as u64) as usize
    }

    /// Increment the count for a key. Returns the new estimated count.
    pub fn increment(&mut self, key: u64) -> u32 {
        self.total_count += 1;
        let mut min_count = u32::MAX;
        for row in 0..self.depth {
            let col = self.hash_for_row(key, row);
            self.counters[row][col] = self.counters[row][col].saturating_add(1);
            min_count = min_count.min(self.counters[row][col]);
        }
        min_count
    }

    /// Estimate the count of a key (minimum across all rows).
    /// Never undercounts: `estimate(key) >= true_count(key)`.
    pub fn estimate(&self, key: u64) -> u32 {
        let mut min_count = u32::MAX;
        for row in 0..self.depth {
            let col = self.hash_for_row(key, row);
            min_count = min_count.min(self.counters[row][col]);
        }
        min_count
    }

    /// Check if estimated count meets or exceeds a threshold.
    pub fn meets_threshold(&self, key: u64, threshold: u32) -> bool {
        self.estimate(key) >= threshold
    }

    /// Reset all counters to zero.
    pub fn clear(&mut self) {
        for row in &mut self.counters {
            for cell in row.iter_mut() {
                *cell = 0;
            }
        }
        self.total_count = 0;
    }

    /// Total number of increment operations performed.
    pub fn total_count(&self) -> u64 {
        self.total_count
    }

    /// Width (columns per row).
    pub fn width(&self) -> usize {
        self.width
    }

    /// Depth (number of hash functions / rows).
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Memory usage in bytes (counters only).
    pub fn size_bytes(&self) -> usize {
        self.depth * self.width * std::mem::size_of::<u32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_increment_and_estimate() {
        let mut sketch = CountMinSketch::with_dimensions(1000, 5);

        for _ in 0..100 {
            sketch.increment(42);
        }
        for _ in 0..50 {
            sketch.increment(99);
        }

        // Never undercounts
        assert!(sketch.estimate(42) >= 100);
        assert!(sketch.estimate(99) >= 50);
        // Unseen key should be 0 (with high probability for small N)
        assert_eq!(sketch.estimate(12345), 0);
    }

    #[test]
    fn test_meets_threshold() {
        let mut sketch = CountMinSketch::with_dimensions(1000, 5);

        for _ in 0..5 {
            sketch.increment(1);
        }
        assert!(sketch.meets_threshold(1, 5));
        assert!(!sketch.meets_threshold(1, 6));
        assert!(!sketch.meets_threshold(999, 1));
    }

    #[test]
    fn test_clear() {
        let mut sketch = CountMinSketch::with_dimensions(100, 3);
        sketch.increment(1);
        sketch.increment(2);
        assert!(sketch.estimate(1) >= 1);

        sketch.clear();
        assert_eq!(sketch.estimate(1), 0);
        assert_eq!(sketch.total_count(), 0);
    }

    #[test]
    fn test_from_error_bounds() {
        let sketch = CountMinSketch::new(0.001, 0.01);
        // width = ceil(e / 0.001) = 2719
        // depth = ceil(ln(1/0.01)) = ceil(4.605) = 5
        assert!(sketch.width() >= 2718);
        assert!(sketch.depth() >= 5);
    }

    #[test]
    fn test_total_count() {
        let mut sketch = CountMinSketch::with_dimensions(100, 3);
        sketch.increment(1);
        sketch.increment(2);
        sketch.increment(1);
        assert_eq!(sketch.total_count(), 3);
    }

    #[test]
    fn test_accuracy_under_load() {
        let mut sketch = CountMinSketch::new(0.01, 0.01);
        let heavy_key = 42u64;
        let heavy_count = 10_000u32;

        // Insert heavy hitter
        for _ in 0..heavy_count {
            sketch.increment(heavy_key);
        }
        // Insert noise
        for i in 1000..2000u64 {
            sketch.increment(i);
        }

        let est = sketch.estimate(heavy_key);
        assert!(est >= heavy_count);
        // With epsilon=0.01, error <= 0.01 * 11000 = 110
        assert!(
            est <= heavy_count + 200,
            "estimate {} too far from true count {}",
            est,
            heavy_count
        );
    }

    #[test]
    fn test_size_bytes() {
        let sketch = CountMinSketch::with_dimensions(1000, 5);
        assert_eq!(sketch.size_bytes(), 1000 * 5 * 4); // 20KB
    }
}
