# Implementation audit

Audit baseline: Git commit `187509b454d4c32cc16cd7f695caaa3e462fb81d` (main). Scope: repository's scalar propagation, two-/multi-plane retrieval, numerical demonstrations and experimental input assumptions. References are scientific background, not claims that the original code was derived verbatim from the listed papers.

## Findings and resolution

| Severity | Finding in baseline | Disposition |
|---|---|---|
| High | The single-plane propagation API returns a tuple, while two-plane GS and several demonstrations use it as a single array; two-plane GS fails. | Unpack consistently; finite output/near-amplitude contract tested. |
| High | Multi-plane `zip` silently drops unmatched measurements/distances and divides residual by original plane count. | Reject empty or unequal-length sequences; test rejection. |
| High | The example pipeline shifted the spectral transfer function but used an unshifted FFT; moreover it changed the plot coordinate from device to host inside the loop. | Reuse canonical ASM and convert plot coordinates once. Pipeline remains a forward model demo. |
| High | Multi-plane iterations use periodic unpadded propagation; the padded synthetic demo forward model and reconstruction are inconsistent. Two-plane padding/cropping also makes the backward operation non-invertible in general. | Document; require domain/padding/sampling refinement before numerical accuracy claims. |
| High | `safe=True` treats evanescent frequencies as unity, not a physical evanescent-wave solution; there is no propagation-distance bandlimit. | Document; do not silently change the propagation physics. |
| High | HIO-like rule clears outside-support feedback every iteration. It is not standard HIO. | Correct labeling and document; no algorithm change. |
| Medium | Relaxation uses the iteration-start field for every plane. `tol` enables stagnation but its value is ignored; default energy normalization uses initial norm. | Describe actual semantics; leave algorithm changes for controlled comparison. |
| High | Experimental USST script crops moving windows, uses constant background, hard-coded 3.69 μm pitch and relative axial positions; it estimates centroids but does not use them to register measurements. Fourier interpolation lacks the upsampling amplitude factor, assumes periodicity and clips negative ringing; it increases samples, not optical information. Peak-normalized comparison measures shape, not calibrated energy. | Document; need independently verified metadata, registration, interpolation and scale calibration. |
| High | BeamGage calibration helper assumes gain direction, exposure unit, gamma model and power multiplier; fallback can label counts or per-pixel power as `intensity_W_m2`. Zero/missing exposure and invalid metadata are not comprehensively handled. | Document as experimental only; do not use for absolute irradiance until verified against vendor metadata and calibration data. |
| Medium | Legacy tests plot or print results, compare unaligned complex fields, and lack acceptance assertions (global phase is unobservable). The repo lacks version-pinned dependencies, CI evidence and physical acceptance tolerances. | Add small assertion-based tests; legacy plots remain demonstrations. |

## Reproducible numerical logic checks

Cloud audit environment had NumPy/SciPy, but no CuPy/CUDA or h5py. To exercise arithmetic and control flow without pretending to validate CUDA, a temporary adapter mapped the CuPy calls used in the core to NumPy and the Gaussian filter to SciPy. No production fallback was added. Synthetic scalar Gaussian beam with phase $0.4(x/w)^2-0.15(y/w)^2$, $w=60$ μm, 64×64 pixels, pitch 5 μm, wavelength 532 nm, planes 0 and ±3 mm. All propagation tests used padding factor 1 unless noted. For phase comparison, align a single global phase to the known synthetic complex field.

| Metric | Baseline | Candidate |
|---|---:|---:|
| Zero-distance relative complex L2 | 2.98e-16 | 2.98e-16 |
| Forward/backward relative complex L2 (periodic) | 4.71e-16 | 4.71e-16 |
| Worst batch/single relative complex L2 | 1.35e-15 | 1.35e-15 |
| Two-plane GS, 20 iterations, zero phase start | interface exception | finite field; near-amplitude L2 1.07e-16; aligned complex L2 3.60e-2 |
| Multi-plane GS, 20 iterations, zero phase start | residual 3.376e-2 → 3.199e-4 | unchanged; aligned complex error 1.165e-3 |
| Multi-plane GS, exact initial field | residual 4.74e-16 | unchanged; aligned complex error 7.83e-16 |
| Missing axial distance | silently accepted | ValueError |

These are CPU numerical logic results using a common model for generation/reconstruction. They do not establish GPU performance, absolute phase accuracy, an experimental reconstruction, high-NA/vectorial validity, or convergence for arbitrary wavefronts. The two-plane near-amplitude metric is imposed by the algorithm and therefore is not independent accuracy evidence.

## Next validation gates

1. Execute `python -m unittest test.test_contracts` against real CuPy/CUDA; compare CPU and GPU using the same discretization and random seeds, record hardware/library versions. Re-run the legacy visual examples with noninteractive plotting and a consistent forward/inverse model.
2. Establish ASM sampling, crop and band-limit error vs a padded/reference propagator; use independent forward cases across NA and physical distance, not only same-model inversion.
3. Test GS across multiple phase/aberration families, starting estimates, axial spacing, noise, pixel mask, and omitted plane prediction; report amplitude and globally phase-aligned field errors separately. Use identical model constraints for any relaxation/HIO comparison.
4. For measured data, establish raw intensity linearity, actual pixel size, plane spacing and registration, energy/exposure normalization, detector masks and an independent phase or focal-region reference. Do not infer final wavefront accuracy from intensity residual alone.
