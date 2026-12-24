"""Candidate finding: Student-t aperture test, null-star thresholds and their p-values."""
import unittest
import warnings

import numpy as np

import gaia2d
from gaia2d import detection
from gaia2d.reconstruction import Reconstruction

PIX, SIDE = .02, 150


def star_field(companion=None, noise=0., seed=0):
    """Primary at the centre (sigma 30 mas), optional companion (east, north, flux ratio), noise."""
    c = (np.arange(SIDE)+.5)*PIX-SIDE*PIX/2
    e, n = np.meshgrid(c, c)
    blob = lambda e0, n0: np.exp(-((e-e0)**2+(n-n0)**2)/(2*.03**2))
    image = blob(0, 0)+1e-4
    if companion:
        image += companion[2]*blob(companion[0], companion[1])
    if noise:
        image += noise*np.abs(np.random.default_rng(seed).normal(size=image.shape))
    return image


def rec(image, g=18.):
    settings = dict(source_id=1, method='rl', psf='none', fov_arcsec=SIDE*PIX, pixel_size_arcsec=PIX)
    return Reconstruction(dict(image=image), settings, g_mag=g)


class ApertureTests(unittest.TestCase):
    def test_aperture_sum_matches_area_and_is_nan_off_image(self):
        flat = np.ones((SIDE, SIDE))
        area = np.pi*(.05/PIX)**2
        sums = detection.aperture_sums(flat, PIX, [0., .3, 1.49], [0., -.2, 0.])
        np.testing.assert_allclose(sums[:2], area, rtol=.01)
        self.assertTrue(np.isnan(sums[2]))

    def test_primary_position_is_subpixel(self):
        c = (np.arange(SIDE)+.5)*PIX-SIDE*PIX/2
        e, n = np.meshgrid(c, c)
        image = np.exp(-((e-.013)**2+(n+.007)**2)/(2*.03**2))
        east, north = detection.primary_position(image, PIX)
        self.assertAlmostEqual(east, .013, delta=.004)
        self.assertAlmostEqual(north, -.007, delta=.004)


class CandidateTests(unittest.TestCase):
    def test_companion_found_with_position_contrast_and_high_sigma(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            found = gaia2d.find_candidates(rec(star_field((.3, .2, 1e-2), noise=1e-4)), null_table=None)
        top = found[0]
        self.assertAlmostEqual(top['east'], .3, delta=.02)
        self.assertAlmostEqual(top['north'], .2, delta=.02)
        self.assertAlmostEqual(top['pa'], np.degrees(np.arctan2(.3, .2)), delta=3)
        self.assertAlmostEqual(top['delta_g'], 5., delta=.3)
        self.assertGreater(top['sigma_t'], 5)
        self.assertGreater(top['n_reference'], 10)
        self.assertTrue(np.isnan(top['threshold']))        # no matching table: NaN, with a warning
        rest = found[1:]
        self.assertTrue(np.all(rest['sigma_t'][np.isfinite(rest['sigma_t'])] < top['sigma_t']))

    def test_search_annulus_and_missing_table_warning(self):
        with self.assertWarns(UserWarning):
            found = gaia2d.find_candidates(rec(star_field((.3, .2, 1e-2), noise=1e-4)), search=(.1, .3))
        self.assertTrue(np.all((found['separation'] >= .1) & (found['separation'] <= .3)))
        self.assertNotIn(True, list(np.isclose(found['east'], .3, atol=.02) & np.isclose(found['north'], .2, atol=.02)))

    def test_null_threshold_far_and_pvalues(self):
        rng = np.random.default_rng(1)
        seps = detection.NULL_SEPARATIONS
        # null ring maxima: 200 single stars per bin, ~half the rings empty
        maxima = np.where(rng.random((400, len(seps))) < .5, 0, 10**rng.normal(-3, .2, (400, len(seps))))
        g = np.r_[np.full(200, 17.5), np.full(200, 19.5)]
        settings = dict(method='rl', psf='none', fov_arcsec=SIDE*PIX, pixel_size_arcsec=PIX)
        table = detection.null_table_from_maxima(maxima, g, settings)
        found = gaia2d.find_candidates(rec(star_field((.3, .2, 1e-2), noise=1e-4), g=17.2), null_table=table)
        top = found[0]
        j = int(np.argmin(abs(seps-top['separation'])))
        expected = np.quantile(maxima[:200, j], .99, method='higher')
        self.assertAlmostEqual(top['threshold'], expected, places=6)
        self.assertTrue(top['detected'])
        self.assertAlmostEqual(top['p_null'], 1/201)            # beyond every null: empirical floor
        self.assertLess(top['p_null_model'], 1e-6)              # the model extrapolates
        self.assertEqual(found.meta['null_table']['n_null'], 200)
        loose = gaia2d.find_candidates(rec(star_field((.3, .2, 1e-2), noise=1e-4), g=17.2), null_table=table, far=.2)
        with self.assertWarns(UserWarning):                     # G 18-19: no nulls in this table
            empty = gaia2d.find_candidates(rec(star_field((.3, .2, 1e-2), noise=1e-4), g=18.5), null_table=table)
        self.assertTrue(np.isnan(empty[0]['threshold']))
        self.assertLess(loose[0]['threshold'], top['threshold'])

    def test_null_pvalues_limits(self):
        null = np.r_[np.zeros(95), np.full(5, .01)]             # only 5 rings with a candidate
        p_emp, p_mod, limit = detection.null_pvalues(.02, null)
        self.assertEqual((p_emp, p_mod, limit), (1/101, 1/101, True))
        self.assertEqual(detection.null_pvalues(0., null), (1., 1., False))

    def test_settings_matching(self):
        settings = dict(method='rl', psf='none', fov_arcsec=3., pixel_size_arcsec=.02, iterations=200,
                        smooth_sigma_pix=.75, stack=True, min_ccds=5, tv_weight=.01, normalize=True)
        table = detection.null_table_from_maxima(np.zeros((1, len(detection.NULL_SEPARATIONS))), [17.], settings)
        self.assertIs(detection.matching_null_table(settings, tables=[table]), table)
        self.assertIsNone(detection.matching_null_table({**settings, 'iterations': 300}, tables=[table]))
        self.assertIsNone(detection.matching_null_table({**settings, 'psf': 'empirical'}, tables=[table]))
        self.assertIsNone(detection.matching_null_table(settings, diameter=.08, tables=[table]))

    def test_plot_marks_candidates(self):
        import matplotlib
        matplotlib.use('Agg')
        r = rec(star_field((.3, .2, 1e-2), noise=1e-4))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            found = r.find_candidates()
        ax = r.plot(candidates=found)
        self.assertGreaterEqual(len(ax.patches), 1)


if __name__ == '__main__':
    unittest.main()
