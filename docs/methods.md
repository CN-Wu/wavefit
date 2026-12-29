# Phase retrieval: model and algorithm provenance

## 1. Measurement and propagation model

The target is a sampled scalar complex amplitude $U_0(x,y)$ at a reference plane. Under monochromatic, coherent, homogeneous free-space propagation, the ideal measurements are $I_j=|P_{z_j}U_0|^2$, with the distances relative to that same plane. Measured intensities need a shared physical sampling pitch, registration, background treatment and compatible intensity scale; measured pixel counts alone need not obey this model.

The angular spectrum operator used in `wavefit/core/propagation.py` is

$$P_z U=\mathcal{F}^{-1}\left[\mathcal{F}(U)\exp(iz k_z)\right],\quad
k_z=\sqrt{k^2-(2\pi f_x)^2-(2\pi f_y)^2},\quad k=2\pi/\lambda.$$

The array axes are (row, column), both with pitch `dx` in metres. FFT and frequency grid are both unshifted. The full longitudinal propagation phase is retained. For propagating components with no crop or loss, $P_{-z}P_z$ is the identity (up to floating-point roundoff) on the discrete periodic domain. With padding followed by cropping, backward propagation is not a true inverse of the cropped operator: discarded field cannot be recovered. The optional padding expands each dimension to a power of two then crops back. Single propagation returns the cropped field and full padded field (or None); batch propagation returns only the cropped fields.

Current `safe=True` replaces negative $k_z^2$ with zero. This gives transfer factor one, not physically correct evanescent decay or explicit removal of evanescent components. At pitches much greater than $\lambda/2$ this clamp is inactive. With `safe=False`, negative propagation may amplify evanescent components. This is not the distance-dependent band-limited ASM of Matsushima and Shimobaba [6]. Convergence in window size, sampling, propagation distance and padding must be evaluated independently before physical interpretation. No vectorial polarization/longitudinal field or detector pixel-integration model is implemented.

## 2. Two-plane GS

Let $A_j=\sqrt{I_j}$ and define the amplitude replacement $Q_j(V)=A_j\exp(i\arg V)$.
For two parallel planes separated by $z$, the implementation is

$$U^{(n+1)}=Q_0 P_{-z} Q_1 P_z U^{(n)}.$$

The original GS paper [1] used image- and diffraction-plane intensities related by a Fourier transform. This implementation instead uses free-space ASM between transverse planes, a GS-type extension. It starts with zero phase (the random array is multiplied by zero), applies the near-plane amplitude at every iteration, and returns the reference-plane complex field. The default pad factor is 2; compare with larger windows to understand crop error. Input arrays must be finite nonnegative intensity of the same shape. The original GS and Fienup [2,3] are methodological background; this implementation is not a line-for-line reproduction of either paper.

## 3. Multiple-plane GS-type method

Multiple intensity observations can add constraints [4]. Starting from the current reference field $U$, the code visits planes in the supplied order and forms $V_j=P_{-z_j}Q_j(P_{z_j}U)$; it immediately updates the reference field before the next plane. The reconstruction is not an average of independently recovered per-plane fields. With default `relax=0` and `relax_mode='blend'`, each plane simply replaces the reference estimate by $V_j$. Multi-plane propagation currently uses pad factor 1 for both updates and residuals.

The following options are repository-specific heuristics, not direct reproductions of the cited articles:
- `blend`: $U\leftarrow(1-r)V_j+rU_{\mathrm{prev}}$, with $U_{\mathrm{prev}}$ fixed at the beginning of the iteration; not the immediately previous plane.
- `incr`: $U\leftarrow U_{\mathrm{prev}}+r(V_j-U_{\mathrm{prev}})$, so zero relaxation produces no update.
- `hio`: an HIO-like reference-plane update within/outside the supplied support. The subsequent unconditional multiplication by that support suppresses outside feedback at the end of every iteration. It must not be claimed as canonical Fienup HIO [2]. With no support the mode falls back to ordinary replacement.
- `smooth_phase_sigma` smooths real and imaginary parts of the unit phasor and renormalizes it (not a linear smoothing of unwrapped phase). This imposes a heuristic prior.
- `energy_normalize=True` resets total sampled reference-plane energy to the initial-field norm. The default initialization uses the mean measured amplitudes at different planes and random phase, so the norm need not equal the calibrated physical energy. For calibrated equal-energy inputs, consider a measured-energy initialization or disabling the normalization and test the effect.
- `tol` currently only enables a stagnation counter with `patience`; its numerical value is not used as a residual threshold.

Relaxation and multiresolution are studied in [5], but the present relaxation rules have not been validated against that implementation. A boolean support mask constrains the reference plane, not the detector; detector bad-pixel masks, saturation, noise weights and per-plane scale fitting are not implemented.

The reported residual uses the mean of relative **amplitude** L2 errors across observed planes, recomputed from the current iterate. This is not complex-field error or a direct phase-accuracy estimate. Low residual, or its monotonic decrease, does not establish uniqueness: independent initializations, withheld planes, noise sensitivity, global-phase-aligned synthetic field error and independent wavefront/focus measurements are needed [2,7].

## 4. Literature

1. R. W. Gerchberg and W. O. Saxton, “A Practical Algorithm for the Determination of Phase from Image and Diffraction Plane Pictures,” *Optik* **35**, 237–246 (1972). [Bibliographic record](https://cir.nii.ac.jp/crid/1570572699086834304?lang=en).
2. J. R. Fienup, “Phase retrieval algorithms: a comparison,” *Applied Optics* **21**, 2758–2769 (1982). [DOI](https://doi.org/10.1364/AO.21.002758). GS/ER/HIO and optimization comparison.
3. J. R. Fienup, “Phase retrieval algorithms: a personal tour [Invited],” *Applied Optics* **52**, 45–56 (2013). [DOI](https://doi.org/10.1364/AO.52.000045).
4. G. Pedrini, W. Osten and Y. Zhang, “Wave-front reconstruction from a sequence of interferograms recorded at different planes,” *Optics Letters* **30**, 833–835 (2005). [DOI](https://doi.org/10.1364/OL.30.000833). Multi-plane measurement approach.
5. K. Falaggis, T. Kozacki and M. Kujawinska, “Accelerated single-beam wavefront reconstruction techniques based on relaxation and multiresolution strategies,” *Optics Letters* **38**, 1660–1662 (2013). [DOI](https://doi.org/10.1364/OL.38.001660).
6. K. Matsushima and T. Shimobaba, “Band-Limited Angular Spectrum Method for Numerical Simulation of Free-Space Propagation in Far and Near Fields,” *Optics Express* **17**, 19662–19673 (2009). [DOI](https://doi.org/10.1364/OE.17.019662). Sampling and aliasing considerations; not an implemented band-limit method.
7. A. H. Barnett, C. L. Epstein, L. Greengard and J. Magland, *Geometry of the Phase Retrieval Problem*, Cambridge University Press (2022). [DOI](https://doi.org/10.1017/9781009003919). Mathematical conditioning, projections and stagnation.
8. J. R. Fienup, “Phase-retrieval algorithms for a complicated optical system,” *Applied Optics* **32**, 1737–1746 (1993). [DOI](https://doi.org/10.1364/AO.32.001737). More general propagation, apertures and bad detector pixels; not implemented as that generalized method.
9. T. D. Milster, “The Gerchberg-Saxton Phase Retrieval Algorithm and Related Variations,” in *Optical Holography* (2019), pp. 61–72. [DOI](https://doi.org/10.1016/B978-0-12-815467-0.00003-7). Accessible introductory explanation and variants.
10. C. Liu, S. Wang and S. P. Veetil, *Computational Optical Phase Imaging*, Springer (2022). [DOI](https://doi.org/10.1007/978-981-19-1641-0). Broader computational phase imaging.
