use crate::entry::EmbeddingEntry;
use cuckoo_table::CuckooTable;

/// Sweep the table and remove all expired entries.
/// Returns the keys that were removed.
///
/// This is O(n) over all slots. Call periodically, not on every access.
pub fn sweep_expired(
    table: &mut CuckooTable<EmbeddingEntry>,
    now: u64,
    ttl_seconds: u64,
) -> Vec<u64> {
    if ttl_seconds == 0 {
        return Vec::new();
    }

    // Collect expired keys first, then remove them.
    // We can't remove while iterating, so two-pass approach.
    let expired_keys: Vec<u64> = table
        .iter()
        .filter(|(_, entry)| entry.is_expired(now, ttl_seconds))
        .map(|(key, _)| key)
        .collect();

    for key in &expired_keys {
        table.remove(*key);
    }

    expired_keys
}
