use std::fmt;

#[derive(Debug, Clone)]
pub enum CuckooError {
    /// Eviction chain formed a cycle. Rehash was attempted but failed.
    CycleDetected,
    /// Rehash failed after maximum attempts with fresh hash seeds.
    RehashFailed { attempts: u32 },
}

impl fmt::Display for CuckooError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CuckooError::CycleDetected => {
                write!(f, "cuckoo insert cycle detected; rehash required")
            }
            CuckooError::RehashFailed { attempts } => {
                write!(f, "rehash failed after {} attempts", attempts)
            }
        }
    }
}

impl std::error::Error for CuckooError {}
