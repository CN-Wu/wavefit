"""Small software-contract checks; not an experimental accuracy benchmark."""
import unittest

try:
    import cupy as cp
    from wavefit.core.propagation import (
        angular_spectrum_propagation as propagate,
        angular_spectrum_propagation_batch as batch,
    )
    from wavefit.core.phase_retrieval import gerchberg_saxton, multi_plane_gs
except ImportError:
    cp = None


@unittest.skipIf(cp is None, "CuPy required")
class TestOpticalContracts(unittest.TestCase):
    def setUp(self):
        if hasattr(cp, "cuda"):
            try:
                cp.cuda.Device().use()
            except Exception as exc:
                self.skipTest(f"CUDA unavailable: {exc}")
        n = 64
        self.dx = 5e-6
        self.wl = 532e-9
        x = (cp.arange(n) - n // 2) * self.dx
        X, Y = cp.meshgrid(x, x)
        self.E = cp.exp(-(X**2 + Y**2)/(60e-6)**2) * cp.exp(
            1j * (0.4*(X/60e-6)**2 - 0.15*(Y/60e-6)**2)
        )
        self.z = 0.003

    def prop(self, E, z, pad_factor=1):
        return propagate(E, self.dx, self.wl, z, pad_factor=pad_factor)[0]

    def relative_error(self, a, b):
        return float(cp.linalg.norm(a-b)/cp.linalg.norm(b))

    def aligned_error(self, a, b):
        return self.relative_error(a*cp.exp(-1j*cp.angle(cp.vdot(b, a))), b)

    def test_zero_and_forward_backward_periodic(self):
        self.assertLess(self.relative_error(self.prop(self.E, 0.0), self.E), 1e-12)
        back = self.prop(self.prop(self.E, self.z), -self.z)
        self.assertLess(self.relative_error(back, self.E), 1e-12)

    def test_batch_matches_single(self):
        zs = [0.0, self.z, -self.z]
        for z, result in zip(zs, batch(self.E, self.dx, self.wl, zs)):
            self.assertLess(self.relative_error(result, self.prop(self.E, z)), 1e-12)

    def test_two_plane_returns_finite_field_and_correct_near_amplitude(self):
        # Shape and amplitude contract, not a phase-uniqueness claim.
        near = cp.abs(self.E)**2
        for pad in (1, 2):
            far = cp.abs(self.prop(self.E, self.z, pad))**2
            field = gerchberg_saxton(near, far, self.dx, self.wl, self.z,
                                    pad_factor=pad, n_iter=20, verbose=False)
            self.assertEqual(field.shape, self.E.shape)
            self.assertTrue(bool(cp.isfinite(field).all()))
            self.assertLess(self.relative_error(cp.abs(field), cp.sqrt(near)), 1e-12)

    def test_multiplane_exact_initial_field_is_fixed_point(self):
        zs = [0.0, self.z, -self.z]
        imgs = [cp.abs(self.prop(self.E, z))**2 for z in zs]
        out, residuals = multi_plane_gs(imgs, zs, self.dx, self.wl, n_iter=2,
                                        init_field=self.E)
        self.assertLess(self.aligned_error(out, self.E), 1e-12)
        self.assertLess(residuals[-1], 1e-12)

    def test_multiplane_rejects_missing_distances(self):
        imgs = [cp.abs(self.E)**2, cp.abs(self.prop(self.E, self.z))**2]
        with self.assertRaises(ValueError):
            multi_plane_gs(imgs, [0.0], self.dx, self.wl, n_iter=1)
        with self.assertRaises(ValueError):
            multi_plane_gs([], [], self.dx, self.wl, n_iter=1)


if __name__ == "__main__":
    unittest.main()
