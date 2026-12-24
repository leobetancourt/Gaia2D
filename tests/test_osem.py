"""Ordered-subsets EM against the paper's equations and against Richardson-Lucy."""
import unittest

import numpy as np

from gaia2d.recon import osem, rl


def scans(n_transits=24, side=20, pixel=.05, stars=((10, 10, 1000.), (14, 7, 300.))):
    """Noiseless 1D profiles of a few pixels, with two CCDs per transit."""
    profiles = []
    for t in range(n_transits):
        for ccd in range(2):
            profiles.append(dict(transit_id=100+t, angle=360.*t/n_transits+3*np.sin(t), scale=.059, centre=8.5+.3*ccd,
                                 observed=np.zeros(18), background=np.zeros(18), exposure_ratio=1.))
    A, _, _, _, covered = rl.build_epoch_A(profiles, side*pixel, pixel)
    truth = np.zeros((side, side))
    for i, j, flux in stars:
        truth[i, j] = flux
    transit = np.repeat([p['transit_id'] for p in profiles], 18)[covered]
    return A, A @ truth.ravel(), transit, {p['transit_id']: p['angle'] for p in profiles}, truth


class OSEMTests(unittest.TestCase):
    def test_subsets_are_whole_transits_with_balanced_angles(self):
        _, _, transit, angles, _ = scans()
        groups = osem.ordered_subsets(transit, angles, 4)
        self.assertEqual(sorted(np.concatenate(groups)), list(range(transit.size)))
        members = [set(transit[g]) for g in groups]
        self.assertEqual(sum(map(len, members)), len(angles))       # no transit is split
        for m in members:
            axes = np.sort([angles[t] % 180 for t in m])
            self.assertLess(np.diff(np.r_[axes, axes[0]+180]).max(), 60)
        with self.assertRaisesRegex(ValueError, 'number of transits'):
            osem.ordered_subsets(transit, angles, 25)

    def test_one_subset_is_richardson_lucy(self):
        A, F, transit, angles, truth = scans()
        for sigma in (0., .75):
            image, _ = osem.OS_EM(F, A, len(truth), osem.ordered_subsets(transit, angles, 1), 15, smooth_sigma_pix=sigma)
            expected = rl.Richardson_Lucy(F, A, len(truth), n_iter=15, clip_correction=100., smooth_sigma_pix=sigma,
                                          verbose=False)
            np.testing.assert_allclose(image, expected, rtol=1e-10, atol=1e-12)

    def test_matches_equation_2_written_out(self):
        A, F, transit, angles, truth = scans()
        groups = osem.ordered_subsets(transit, angles, 3)
        image, _ = osem.OS_EM(F, A, len(truth), groups, 2, smooth_sigma_pix=0., clip_correction=1e300)
        dense, x = A.toarray(), np.full(A.shape[1], F.mean())
        x[~(dense > 0).any(axis=0)] = 0
        for rows in groups*2:
            a, y = dense[rows], F[rows]
            mu = np.maximum(a @ x, 1e-12)
            seen = a.sum(axis=0) > 0
            x[seen] *= ((y/mu) @ a)[seen]/a.sum(axis=0)[seen]
        np.testing.assert_allclose(image, x, rtol=1e-9, atol=1e-12)

    def test_factored_operator_agrees_with_its_explicit_matrix(self):
        rng = np.random.default_rng(4)
        projection = rl.csr_array(rng.random((30, 25))*(rng.random((30, 25)) < .4))
        operator = rl.FactoredALProjection(rl.csr_array(rng.random((24, 30))*(rng.random((24, 30)) < .3)+.01), projection)
        F = operator @ rng.random(25)
        groups = [np.arange(k, 24, 3) for k in range(3)]
        explicit = rl.csr_array(operator @ np.eye(25))
        for sigma in (0., .5):
            np.testing.assert_allclose(osem.OS_EM(F, operator, 5, groups, 6, smooth_sigma_pix=sigma)[0],
                                       osem.OS_EM(F, explicit, 5, groups, 6, smooth_sigma_pix=sigma)[0], rtol=1e-8)

    def test_a_few_passes_fit_exact_data_like_many_iterations(self):
        A, F, transit, angles, truth = scans()
        def misfit(x): return np.sqrt(np.mean((A @ x-F)**2))
        fast, _ = osem.OS_EM(F, A, len(truth), osem.ordered_subsets(transit, angles, 6), 10, smooth_sigma_pix=0.)
        same_cost = rl.Richardson_Lucy(F, A, len(truth), n_iter=10, smooth_sigma_pix=0., verbose=False)
        same_updates = rl.Richardson_Lucy(F, A, len(truth), n_iter=60, smooth_sigma_pix=0., verbose=False)
        self.assertLess(misfit(fast), .5*misfit(same_cost))
        self.assertLess(misfit(fast), 1.5*misfit(same_updates))


if __name__ == '__main__':
    unittest.main()
