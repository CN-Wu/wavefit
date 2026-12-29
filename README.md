# wavefit

Research code for estimating a monochromatic complex optical field from transverse intensity profiles measured at known axial positions near a focus. The numerical propagation model is the scalar angular spectrum method (ASM); the retrieval routines use iterative amplitude constraints inspired by Gerchberg–Saxton (GS).

## Status

Experimental research software. The current implementation is **not** a certified high-NA, vectorial, broadband, or absolute radiometric wavefront reconstruction method. Five small synthetic contract checks passed on CuPy/CUDA (see audit for version and metrics). Measured-data reconstruction accuracy, high-NA validity and broader validation require separate evidence.

## Methods and references

- [Algorithm and propagation details, assumptions, references](docs/methods.md)
- [Implementation audit and validation status](docs/implementation-audit.md)
- [BibTeX references](docs/references.bib)

| Entry point | What it does |
| --- | --- |
| `wavefit.core.propagation.angular_spectrum_propagation` | Propagates a 2-D scalar field; returns `(field, padded_field_or_None)`. |
| `wavefit.core.propagation.angular_spectrum_propagation_batch` | Propagates one field to multiple axial positions; returns a list of cropped fields. |
| `wavefit.core.phase_retrieval.gerchberg_saxton` | Alternates amplitude constraints at two planes. |
| `wavefit.core.phase_retrieval.multi_plane_gs` | Sequential amplitude constraints at multiple planes, with optional heuristic regularization and relaxation. |
| `wavefit.io.hdf5` | HDF5 reading and experimental BeamGage intensity-calibration helper; calibration assumptions are not independently verified. |

## Setup and usage

Run from the repository root. Python, NumPy, SciPy, a CuPy build compatible with the installed NVIDIA CUDA runtime, Matplotlib, and (for HDF5 input) h5py are needed. Install exactly one suitable CuPy distribution; consult [CuPy installation instructions](https://docs.cupy.dev/en/stable/install.html). The repository currently has no package lock or validated CUDA version matrix.

```python
import cupy as cp
from wavefit.core.phase_retrieval import multi_plane_gs
from wavefit.core.propagation import angular_spectrum_propagation

# I0, I1, I2: calibrated, registered nonnegative 2-D intensity arrays,
# all with the same square-pixel sampling pitch.
# z values are signed metres relative to the desired reconstruction plane.
dx, wavelength = 5e-6, 532e-9
z_list = [0.0, -0.003, 0.003]
# Example call once actual arrays are loaded:
# E, residuals = multi_plane_gs(
#     [I0, I1, I2], z_list, dx, wavelength,
#     init_field=cp.sqrt(cp.asarray(I0, dtype=cp.float64)),
#     n_iter=200, relax=0.0, energy_normalize=False)
# Ez, _ = angular_spectrum_propagation(E, dx, wavelength, 0.001)
```

Use `python -m unittest test.test_contracts` for small assertion-based checks (requires CUDA/CuPy). The older `test/asa_test.py`, `test/gs_test.py`, and `test/mp_gs_test.py` are visual demonstrations, not comprehensive acceptance tests. `wavefit/pipeline.py` simulates intensity profiles; it does not itself perform a retrieval. `examples/data_usst.py` is a dataset-specific experimental script, requires sibling Hartmann and WaveOptics projects, and uses hard-coded crop, background and axial sampling settings; it is not a general command-line interface.

## How to cite

Cite the algorithm references appropriate to the method used, particularly Gerchberg & Saxton (1972), Fienup (1982), and Pedrini et al. (2005) for multi-plane intensity measurements. For use of this software, also record the repository URL and exact Git commit. No independent publication, release DOI, or physical performance certification is asserted here.
