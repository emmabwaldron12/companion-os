use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;

/// Extract a Vec<f32> from a 1-D numpy array.
pub fn array1_to_vec(arr: PyReadonlyArray1<'_, f32>) -> Vec<f32> {
    arr.as_slice().unwrap().to_vec()
}

/// Extract a Vec<u64> from a 1-D numpy array.
pub fn array1_u64_to_vec(arr: PyReadonlyArray1<'_, u64>) -> Vec<u64> {
    arr.as_slice().unwrap().to_vec()
}

/// Create a 1-D numpy array from a Vec<f32>.
pub fn vec_to_array1<'py>(py: Python<'py>, v: Vec<f32>) -> Bound<'py, PyArray1<f32>> {
    PyArray1::from_vec(py, v)
}

/// Create a 2-D numpy array from a flat Vec<f32> with given shape.
pub fn flat_to_array2<'py>(
    py: Python<'py>,
    data: Vec<f32>,
    _rows: usize,
    cols: usize,
) -> Bound<'py, PyArray2<f32>> {
    PyArray2::from_vec2(
        py,
        &data.chunks(cols).map(|c| c.to_vec()).collect::<Vec<_>>(),
    )
    .unwrap()
}

/// Create a 1-D numpy array from a Vec<u64>.
pub fn vec_u64_to_array1<'py>(py: Python<'py>, v: Vec<u64>) -> Bound<'py, PyArray1<u64>> {
    PyArray1::from_vec(py, v)
}

/// Extract rows from a 2-D numpy array into Vec<Vec<f32>>.
pub fn array2_to_vecs(arr: PyReadonlyArray2<'_, f32>) -> Vec<Vec<f32>> {
    let shape = arr.shape();
    let rows = shape[0];
    let cols = shape[1];
    let flat = arr.as_slice().unwrap();
    (0..rows)
        .map(|r| flat[r * cols..(r + 1) * cols].to_vec())
        .collect()
}
