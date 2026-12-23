"""Independent optimality, boundary, and pipeline checks for ADMM-TV."""
import unittest
import numpy as np
from scipy.sparse import eye, csr_array
from scipy.optimize import nnls
from gaia2d.recon.rl import ADMM_TV, _gradient, _gradient_adjoint
from gaia2d.recon.rl import build_A, reconstruct_from_scans
from gaia2d.recon.rl import reconstruct_epoch as reconstruct, build_epoch_A as projection_matrix


class ADMMTVTests(unittest.TestCase):
    def test_factored_operator_matches_explicit_weighted_solution(self):
        from scipy.sparse.linalg import aslinearoperator
        rng = np.random.default_rng(38)
        a = rng.uniform(size=(16, 9))
        a[:, 0] = 0.
        w = rng.uniform(.2, 2., 16)
        f = rng.normal(size=16)
        settings = dict(weights=w, tv_weight=.03, n_iter=2000,
                        tol=1e-7, cg_tol=1e-10, return_info=True)
        expected, ei = ADMM_TV(f, a, 3, **settings)
        actual, ai = ADMM_TV(f, aslinearoperator(a), 3,
                            weighted_normal_diag=(a*a).T@w, **settings)
        self.assertTrue(ei['converged'] and ai['converged'])
        np.testing.assert_allclose(actual, expected, atol=1e-8)
        self.assertEqual(actual[0], 0.)
        with self.assertRaises(ValueError):
            ADMM_TV(f, aslinearoperator(a), 3)
        with self.assertRaises(ValueError):
            ADMM_TV(f, aslinearoperator(a), 3, weighted_normal_diag=np.ones(8))

    def test_gradient_adjoint_and_boundaries(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(7, 7))
        y = rng.normal(size=(2, 7, 7))
        self.assertAlmostEqual(np.sum(_gradient(x)*y), np.sum(x*_gradient_adjoint(y)))
        np.testing.assert_array_equal(_gradient(np.ones((7, 7))), 0.)

    def test_analytic_two_pixel_fusion_and_positivity(self):
        # Two identical rows: for 0<lambda<1, each row's optimum is
        # [lambda, 2-lambda]. Vertical differences remain zero.
        f = np.array([0., 2., 0., 2.])
        x, info = ADMM_TV(f, eye(4), 2, tv_weight=.3, n_iter=1000,
                          tol=1e-8, atol=1e-9, cg_tol=1e-10, return_info=True)
        np.testing.assert_allclose(x, [.3, 1.7, .3, 1.7], atol=1e-6)
        self.assertTrue(info['converged'])
        self.assertAlmostEqual(info['objective'][-1], 1.02, places=6)
        x = ADMM_TV([-2., -1., 0., 3.], eye(4), 2, tv_weight=0., n_iter=500)
        np.testing.assert_allclose(x, [0., 0., 0., 3.], atol=1e-3)

    def test_weighted_unregularized_matches_independent_nnls(self):
        rng = np.random.default_rng(6)
        a = rng.uniform(size=(24, 9))
        f = rng.normal(size=24)
        w = rng.uniform(.1, 3, size=24)
        b = rng.uniform(size=24)
        expected = nnls(a*np.sqrt(w[:, None]), (f-b)*np.sqrt(w))[0]
        x, info = ADMM_TV(f, csr_array(a), 3, weights=w, background=b,
                          tv_weight=0., n_iter=2500, tol=1e-7, atol=1e-8,
                          return_info=True)
        self.assertTrue(info['converged'])
        np.testing.assert_allclose(x, expected, atol=1e-5)
        self.assertAlmostEqual(info['rms'][-1], np.sqrt(np.mean((a@x+b-f)**2)))

    def test_uncovered_pixels_and_inner_nonconvergence(self):
        a = eye(9).tolil(); a[:, 0] = 0
        x, info = ADMM_TV(np.ones(9), a.tocsr(), 3, n_iter=1,
                          cg_maxiter=1, cg_tol=1e-15, return_info=True)
        self.assertEqual(x[0], 0.)
        self.assertTrue(np.all(x >= 0))
        self.assertFalse(info['converged'])
        self.assertGreater(info['cg_status'][0], 0)

    def test_scan_and_native_pipeline(self):
        n = 8
        coords = np.linspace(-.2, .2, n, endpoint=False)+.05/2
        east, north = np.meshgrid(coords, coords)
        angles = np.arange(0., 180., 15.)
        a = build_A(east, north, np.deg2rad(angles), .05, len(angles), 1, 8)
        truth = np.zeros((n,n)); truth[2:5,3:6] = .3
        scans = (a@truth.ravel()).reshape(-1, 1, 8)
        image, info = reconstruct_from_scans(scans+.02, np.deg2rad(angles),
            fov=.4, pixel_size=.05, n_al=8, delta_eta=.05,
            method='admm_tv', background=np.full_like(scans,.02),
            tv_weight=.002, n_iter=1500, tol=1e-6, return_info=True)
        self.assertLess(np.linalg.norm(image-truth), .02)
        self.assertLess(info['rms'][-1], .01*info['rms'][0])
        for native in (False, True):
            profiles = [dict(angle=angle, scale=.05, centre=3.5,
                         observed=np.zeros((4,8) if native else 8),
                         background=np.full((4,8) if native else 8, .02),
                         **(dict(ac_scale=.1, ac_centre=1.5) if native else {}))
                        for angle in angles]
            matrix, _, _, _, covered = projection_matrix(profiles,.4,.05)
            full = np.zeros(covered.size); full[covered] = matrix@truth.ravel()
            offset = 0
            for p in profiles:
                size = p['observed'].size
                p['observed'] = full[offset:offset+size].reshape(p['observed'].shape)+.02
                offset += size
            result = reconstruct(profiles, fov=.4, pixel_size=.05, method='admm_tv',
                                 tv_weight=.002, n_iter=1500, tol=1e-6)
            np.testing.assert_allclose(result['observed'], full[covered], atol=1e-15)
            self.assertLess(np.linalg.norm(result['image']-truth), .02)
            self.assertTrue(result['solver_converged'])
            self.assertTrue(np.all(result['background']==0))

    def test_invalid_inputs(self):
        for kwargs in [dict(tv_weight=-1), dict(rho=0), dict(n_iter=0),
                       dict(weights=-1), dict(background=np.nan), dict(cg_maxiter=0)]:
            with self.assertRaises(ValueError):
                ADMM_TV(np.ones(4), eye(4), 2, **kwargs)
        with self.assertRaises(ValueError):
            ADMM_TV(np.ones(4), csr_array((4,4)), 2)


if __name__ == '__main__':
    unittest.main()
