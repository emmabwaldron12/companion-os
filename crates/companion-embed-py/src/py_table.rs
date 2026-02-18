use crate::conversions;
use crate::py_config::PyEmbeddingTableConfig;
use embedding_table::EmbeddingTable;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

#[pyclass(name = "TableStats")]
pub struct PyTableStats {
    #[pyo3(get)]
    pub entries: usize,
    #[pyo3(get)]
    pub capacity: usize,
    #[pyo3(get)]
    pub load_factor: f64,
    #[pyo3(get)]
    pub total_gets: u64,
    #[pyo3(get)]
    pub total_puts: u64,
    #[pyo3(get)]
    pub total_updates: u64,
    #[pyo3(get)]
    pub total_filtered: u64,
    #[pyo3(get)]
    pub total_expired: u64,
    #[pyo3(get)]
    pub touched_keys: usize,
    #[pyo3(get)]
    pub cuckoo_rehashes: u64,
    #[pyo3(get)]
    pub cuckoo_evictions: u64,
    #[pyo3(get)]
    pub cuckoo_max_chain: usize,
}

#[pymethods]
impl PyTableStats {
    fn __repr__(&self) -> String {
        format!(
            "TableStats(entries={}, capacity={}, load_factor={:.4}, puts={}, gets={}, updates={})",
            self.entries,
            self.capacity,
            self.load_factor,
            self.total_puts,
            self.total_gets,
            self.total_updates,
        )
    }
}

#[pyclass(name = "EmbeddingTable")]
pub struct PyEmbeddingTable {
    inner: EmbeddingTable,
    dim: usize,
}

#[pymethods]
impl PyEmbeddingTable {
    #[new]
    fn new(config: &PyEmbeddingTableConfig) -> PyResult<Self> {
        let dim = config.inner.embedding_dim;
        Ok(Self {
            inner: EmbeddingTable::new(config.inner.clone()),
            dim,
        })
    }

    /// Lookup embedding, returns numpy array or None.
    fn get<'py>(
        &mut self,
        py: Python<'py>,
        key: u64,
    ) -> PyResult<Option<Bound<'py, PyArray1<f32>>>> {
        Ok(self
            .inner
            .get(key)
            .map(|v| conversions::vec_to_array1(py, v)))
    }

    /// Batch lookup. Returns 2D numpy array (num_keys x dim). Missing rows are NaN.
    fn get_batch<'py>(
        &mut self,
        py: Python<'py>,
        keys: PyReadonlyArray1<'py, u64>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let keys_vec = conversions::array1_u64_to_vec(keys);
        let results = self.inner.get_batch(&keys_vec);

        let mut flat = Vec::with_capacity(keys_vec.len() * self.dim);
        for result in results {
            match result {
                Some(v) => flat.extend_from_slice(&v),
                None => flat.extend(std::iter::repeat(f32::NAN).take(self.dim)),
            }
        }
        Ok(conversions::flat_to_array2(py, flat, keys_vec.len(), self.dim))
    }

    /// Insert embedding from numpy array. Returns True if stored, False if filtered.
    fn put(&mut self, key: u64, vector: PyReadonlyArray1<'_, f32>) -> PyResult<bool> {
        let vec = conversions::array1_to_vec(vector);
        self.inner
            .put(key, &vec)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Batch insert from 2D numpy array.
    fn put_batch(
        &mut self,
        keys: PyReadonlyArray1<'_, u64>,
        vectors: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Vec<bool>> {
        let keys_vec = conversions::array1_u64_to_vec(keys);
        let vecs = conversions::array2_to_vecs(vectors);
        self.inner
            .put_batch(&keys_vec, &vecs)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Apply gradient update: emb[key] += lr * gradient.
    fn update_gradient(
        &mut self,
        key: u64,
        gradient: PyReadonlyArray1<'_, f32>,
        learning_rate: f32,
    ) -> PyResult<bool> {
        let grad = conversions::array1_to_vec(gradient);
        self.inner
            .update_gradient(key, &grad, learning_rate)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Batch gradient update.
    fn update_gradient_batch(
        &mut self,
        keys: PyReadonlyArray1<'_, u64>,
        gradients: PyReadonlyArray2<'_, f32>,
        learning_rate: f32,
    ) -> PyResult<Vec<bool>> {
        let keys_vec = conversions::array1_u64_to_vec(keys);
        let grads = conversions::array2_to_vecs(gradients);
        self.inner
            .update_gradient_batch(&keys_vec, &grads, learning_rate)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Delete an embedding by key.
    fn delete(&mut self, key: u64) -> bool {
        self.inner.delete(key)
    }

    /// Check if a key has a stored embedding.
    fn contains(&self, key: u64) -> bool {
        self.inner.contains(key)
    }

    /// Sweep expired entries. Returns number removed.
    fn sweep_expired(&mut self) -> usize {
        self.inner.sweep_expired()
    }

    /// Drain touched keys (returns list of u64 keys).
    fn drain_touched(&mut self) -> Vec<u64> {
        self.inner.drain_touched()
    }

    /// Drain touched keys with their embeddings.
    /// Returns (keys_array, embeddings_2d_array).
    fn drain_touched_with_values<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray1<u64>>, Bound<'py, PyArray2<f32>>)> {
        let pairs = self.inner.drain_touched_with_values();
        let n = pairs.len();

        let mut keys = Vec::with_capacity(n);
        let mut flat = Vec::with_capacity(n * self.dim);
        for (k, v) in pairs {
            keys.push(k);
            flat.extend_from_slice(&v);
        }

        Ok((
            conversions::vec_u64_to_array1(py, keys),
            conversions::flat_to_array2(py, flat, n, self.dim),
        ))
    }

    /// Get or create an embedding.
    fn get_or_create<'py>(
        &mut self,
        py: Python<'py>,
        key: u64,
    ) -> PyResult<Option<Bound<'py, PyArray1<f32>>>> {
        self.inner
            .get_or_create(key)
            .map(|opt| opt.map(|v| conversions::vec_to_array1(py, v)))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __contains__(&self, key: u64) -> bool {
        self.inner.contains(key)
    }

    #[getter]
    fn load_factor(&self) -> f64 {
        self.inner.load_factor()
    }

    #[getter]
    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    #[getter]
    fn memory_usage_bytes(&self) -> usize {
        self.inner.memory_usage_bytes()
    }

    fn stats(&self) -> PyTableStats {
        let s = self.inner.stats();
        PyTableStats {
            entries: s.entries,
            capacity: s.capacity,
            load_factor: s.load_factor,
            total_gets: s.total_gets,
            total_puts: s.total_puts,
            total_updates: s.total_updates,
            total_filtered: s.total_filtered,
            total_expired: s.total_expired,
            touched_keys: s.touched_keys,
            cuckoo_rehashes: s.cuckoo_rehashes,
            cuckoo_evictions: s.cuckoo_evictions,
            cuckoo_max_chain: s.cuckoo_max_chain,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "EmbeddingTable(entries={}, capacity={}, dim={}, load_factor={:.4})",
            self.inner.len(),
            self.inner.capacity(),
            self.dim,
            self.inner.load_factor(),
        )
    }
}
