pub mod bayless_abrahamson_2018;
mod bayless_abrahamson_2018_coefficients {
    include!(concat!(
        env!("OUT_DIR"),
        "/bayless_abrahamson_2018_coefficients.rs"
    ));
}
pub mod campbell_bozorgnia_2014;
mod campbell_bozorgnia_2014_coefficients {
    include!(concat!(
        env!("OUT_DIR"),
        "/campbell_bozorgnia_2014_coefficients.rs"
    ));
}
pub mod sh1d;
pub mod site;
mod tests;

use pyo3::prelude::*;

#[pymodule]
mod _utils {
    use crate::bayless_abrahamson_2018;
    use crate::bayless_abrahamson_2018_coefficients;
    use crate::campbell_bozorgnia_2014;
    use crate::campbell_bozorgnia_2014_coefficients;
    use crate::sh1d;
    use crate::site::SiteProperties;

    use itertools::izip;
    use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
    use pyo3::prelude::*;

    fn collect_site_properties(
        vs30_py: PyReadonlyArray1<f64>,
        vs30_sim_py: PyReadonlyArray1<f64>,
        pga_py: PyReadonlyArray1<f64>,
    ) -> PyResult<Vec<SiteProperties>> {
        let vs30 = vs30_py.as_array();
        let vs30_sim = vs30_sim_py.as_array();
        let pga = pga_py.as_array();

        let len = vs30.len();
        if vs30_sim.len() != len || pga.len() != len {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "vs30, vs30_sim, and pga arrays must have the same length",
            ));
        }

        Ok(izip!(vs30.iter(), vs30_sim.iter(), pga.iter())
            .map(|(&vs30_one, &vs30_sim_one, &pga_one)| SiteProperties {
                vs30: vs30_one,
                vs30_sim: vs30_sim_one,
                pga: pga_one,
            })
            .collect())
    }

    #[pyfunction]
    fn _bayless_abrahamson_2018_eas<'py>(
        py: Python<'py>,
        vs30_py: PyReadonlyArray1<f64>,
        vs30_sim_py: PyReadonlyArray1<f64>,
        pga_py: PyReadonlyArray1<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let sites = collect_site_properties(vs30_py, vs30_sim_py, pga_py)?;
        Ok(bayless_abrahamson_2018::bayless_abrahamson_2018_eas(sites.as_slice()).into_pyarray(py))
    }

    #[pyfunction]
    fn _bayless_abrahamson_2018_frequencies<'py>(py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        // NOTE: This is different from `into_pyarray` in the following sense:
        // 1. Into pyarray :: Creates a numpy array with the backing
        // buffer in rust. If you change the values in that space then
        // it also changes the values in the rust world! This is ok
        // because it also *moves* the value so rust will guarantee
        // you don't use it after that.
        // 2. To pyarray :: Creates a numpy array allocated into
        // Python's heap using Numpy API. It does not move the data,
        // it instead copies the data.
        //
        // We can't move a static global, so we instead copy the array into numpy's memory via the API.
        bayless_abrahamson_2018_coefficients::FREQUENCIES.to_pyarray(py)
    }

    #[pyfunction]
    fn _campbell_bozorgnia_2014_frequencies<'py>(py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        campbell_bozorgnia_2014_coefficients::FREQUENCIES.to_pyarray(py)
    }

    #[pyfunction]
    fn _campbell_bozorgnia_2014<'py>(
        py: Python<'py>,
        vs30_py: PyReadonlyArray1<f64>,
        vs30_sim_py: PyReadonlyArray1<f64>,
        pga_py: PyReadonlyArray1<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let sites = collect_site_properties(vs30_py, vs30_sim_py, pga_py)?;
        Ok(campbell_bozorgnia_2014::campbell_bozorgnia_2014(sites.as_slice()).into_pyarray(py))
    }

    #[pyfunction]
    fn _sh1d_transfer_function<'py>(
        py: Python<'py>,
        frequencies_py: PyReadonlyArray1<f64>,
        thickness_py: PyReadonlyArray2<f64>,
        vs_py: PyReadonlyArray2<f64>,
        density_py: PyReadonlyArray2<f64>,
        damping_py: PyReadonlyArray2<f64>,
    ) -> Bound<'py, PyArray2<f64>> {
        let frequencies = frequencies_py.as_array();
        let thickness = thickness_py.as_array();
        let vs = vs_py.as_array();
        let density = density_py.as_array();
        let damping = damping_py.as_array();
        // Large batches take seconds, so let the caller's other threads run.
        py.detach(|| sh1d::sh1d_transfer_function(frequencies, thickness, vs, density, damping))
            .into_pyarray(py)
    }
}
