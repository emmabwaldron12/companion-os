mod conversions;
mod py_config;
mod py_table;

use pyo3::prelude::*;

/// Native Python module for the collisionless embedding table.
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<py_table::PyEmbeddingTable>()?;
    m.add_class::<py_config::PyEmbeddingTableConfig>()?;
    m.add_class::<py_table::PyTableStats>()?;
    Ok(())
}
