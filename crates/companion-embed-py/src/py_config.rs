use embedding_table::{EmbeddingTableConfig, InitStrategy};
use pyo3::prelude::*;

#[pyclass(name = "EmbeddingTableConfig")]
#[derive(Clone)]
pub struct PyEmbeddingTableConfig {
    pub(crate) inner: EmbeddingTableConfig,
}

#[pymethods]
impl PyEmbeddingTableConfig {
    #[new]
    #[pyo3(signature = (
        embedding_dim,
        initial_capacity = 65536,
        ttl_seconds = 0,
        frequency_threshold = 0,
        cms_epsilon = 0.001,
        cms_delta = 0.01,
        max_load_factor = 0.5,
        rehash_growth_factor = 2.0,
        init_strategy = "zero"
    ))]
    fn new(
        embedding_dim: usize,
        initial_capacity: usize,
        ttl_seconds: u64,
        frequency_threshold: u32,
        cms_epsilon: f64,
        cms_delta: f64,
        max_load_factor: f64,
        rehash_growth_factor: f64,
        init_strategy: &str,
    ) -> PyResult<Self> {
        let strategy = match init_strategy {
            "zero" => InitStrategy::Zero,
            s if s.starts_with("uniform:") => {
                let parts: Vec<&str> = s.splitn(3, ':').collect();
                if parts.len() != 3 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "uniform format: 'uniform:low:high'",
                    ));
                }
                let low: f32 = parts[1]
                    .parse()
                    .map_err(|_| pyo3::exceptions::PyValueError::new_err("invalid low"))?;
                let high: f32 = parts[2]
                    .parse()
                    .map_err(|_| pyo3::exceptions::PyValueError::new_err("invalid high"))?;
                InitStrategy::Uniform { low, high }
            }
            s if s.starts_with("normal:") => {
                let parts: Vec<&str> = s.splitn(3, ':').collect();
                if parts.len() != 3 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "normal format: 'normal:mean:std'",
                    ));
                }
                let mean: f32 = parts[1]
                    .parse()
                    .map_err(|_| pyo3::exceptions::PyValueError::new_err("invalid mean"))?;
                let std: f32 = parts[2]
                    .parse()
                    .map_err(|_| pyo3::exceptions::PyValueError::new_err("invalid std"))?;
                InitStrategy::Normal { mean, std }
            }
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown init_strategy: '{}'. Use 'zero', 'uniform:low:high', or 'normal:mean:std'",
                    other
                )));
            }
        };

        Ok(Self {
            inner: EmbeddingTableConfig {
                embedding_dim,
                initial_capacity,
                ttl_seconds,
                frequency_threshold,
                cms_epsilon,
                cms_delta,
                max_load_factor,
                rehash_growth_factor,
                init_strategy: strategy,
            },
        })
    }

    #[getter]
    fn embedding_dim(&self) -> usize {
        self.inner.embedding_dim
    }

    #[getter]
    fn initial_capacity(&self) -> usize {
        self.inner.initial_capacity
    }

    #[getter]
    fn ttl_seconds(&self) -> u64 {
        self.inner.ttl_seconds
    }

    #[getter]
    fn frequency_threshold(&self) -> u32 {
        self.inner.frequency_threshold
    }

    fn __repr__(&self) -> String {
        format!(
            "EmbeddingTableConfig(embedding_dim={}, initial_capacity={}, ttl_seconds={}, frequency_threshold={})",
            self.inner.embedding_dim,
            self.inner.initial_capacity,
            self.inner.ttl_seconds,
            self.inner.frequency_threshold,
        )
    }
}
