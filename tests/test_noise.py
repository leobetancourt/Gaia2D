import unittest

import numpy as np

from gaia2d.instrument.noise import (sample_ccd_flux, saved_noise_matches, NOISE_MODEL, NOISE_MODEL_VERSION,
                   DEFAULT_SOURCE_SHOT_GAIN, DEFAULT_CALIB_FLOOR)


class PhotonNoiseTests(unittest.TestCase):
    def test_exact_draw_uses_full_exposure_for_each_sample_and_ccd(self):
        flux = np.linspace(0, 100, 18)
        observed, metadata = sample_ccd_flux(flux, source_shot_gain=1., calib_floor=0., rng=np.random.default_rng(12))
        expected = np.random.default_rng(12).poisson(4.42*flux, size=(8, 18)) / 4.42
        np.testing.assert_array_equal(observed, expected)
        np.testing.assert_allclose(metadata['expected_electrons_per_sample'], 4.42*flux)
        self.assertEqual(metadata['noise_model'], NOISE_MODEL)
        self.assertEqual(metadata['ccd_exposure_time_s'], 4.42)

    def test_means_variances_and_independence(self):
        flux = np.array([2., 50., 200.])
        observed, metadata = sample_ccd_flux(flux, n_ccd=100000, source_shot_gain=1., calib_floor=0., rng=np.random.default_rng(4))
        np.testing.assert_allclose(observed.mean(axis=0), flux, rtol=.01)
        np.testing.assert_allclose(observed.var(axis=0), flux/4.42, rtol=.02)
        self.assertLess(abs(np.corrcoef(observed[:, 0], observed[:, 1])[0, 1]), .02)
        np.testing.assert_allclose(metadata['sample_noise_sigma_flux']**2, flux/4.42)
        longer, _ = sample_ccd_flux(flux, n_ccd=100000, exposure_time_s=8.84, source_shot_gain=1., calib_floor=0., rng=np.random.default_rng(5))
        np.testing.assert_allclose(longer.var(axis=0), flux/8.84, rtol=.02)

    def test_default_source_gain_and_correlated_floor_statistics(self):
        source = np.array([20000., 30000., 50000.])
        observed, meta = sample_ccd_flux(source, n_ccd=100000, background=120., read_noise=5.,
                                         rng=np.random.default_rng(2026))
        self.assertEqual(meta['source_shot_gain'], 2.)
        self.assertEqual(meta['calib_floor'], .0033)
        detector = (2.*source + 120.) / 4.42 + (5./4.42)**2
        common = .0033 * source
        covariance = np.diag(detector) + np.outer(common, common)
        np.testing.assert_allclose(observed.var(axis=0, ddof=1), np.diag(covariance), rtol=.025)
        np.testing.assert_allclose(np.cov(observed, rowvar=False)[0, 1], covariance[0, 1], rtol=.035)
        self.assertTrue(np.all(np.abs(observed.mean(axis=0)-source) < 6*np.sqrt(np.diag(covariance)/len(observed))))
        np.testing.assert_allclose(meta['sample_detector_sigma_flux']**2, detector)
        np.testing.assert_allclose(meta['sample_common_mode_sigma_flux'], common)
        np.testing.assert_allclose(meta['sample_noise_sigma_flux']**2, np.diag(covariance))
        self.assertAlmostEqual(meta['ccd_source_flux_gain'].std(), .0033, delta=.00004)

    def test_gain_changes_only_source_variance(self):
        flux = np.array([0., 100., 10000.])
        for gain in (1., 2., 4.):
            observed, _ = sample_ccd_flux(flux, n_ccd=100000, source_shot_gain=gain,
                                          calib_floor=0., background=120., read_noise=5.,
                                          rng=np.random.default_rng(91))
            expected = (gain*flux + 120.) / 4.42 + (5./4.42)**2
            np.testing.assert_allclose(observed.var(axis=0, ddof=1), expected, rtol=.025)
            self.assertLess(abs(np.corrcoef(observed[:, 1], observed[:, 2])[0, 1]), .02)

    def test_background_mean_removed_but_noise_remains_and_read_noise_is_electrons(self):
        observed, metadata = sample_ccd_flux([0.], n_ccd=100000, background=10., read_noise=4.,
                                             rng=np.random.default_rng(6))
        variance = 10./4.42 + (4./4.42)**2
        self.assertAlmostEqual(float(observed.mean()), 0., delta=.025)
        self.assertAlmostEqual(float(observed.var()), variance, delta=.06)
        self.assertAlmostEqual(float(metadata['sample_noise_sigma_flux'][0]**2), variance)
        self.assertTrue(np.any(observed < 0))

    def test_noiseless_and_negative_templates(self):
        rng = np.random.default_rng(7)
        state = rng.bit_generator.state
        observed, metadata = sample_ccd_flux([-2., 0., 10.], add_noise=False, rng=rng)
        np.testing.assert_array_equal(observed, np.tile([-2., 0., 10.], (8, 1)))
        self.assertEqual(rng.bit_generator.state, state)
        np.testing.assert_array_equal(metadata['sample_noise_sigma_flux'], 0.)
        noisy, metadata = sample_ccd_flux([-2., 0.], rng=rng)
        np.testing.assert_array_equal(noisy, 0.)
        self.assertEqual(metadata['n_negative_source_samples'], 1)

    def test_rowell_public_simulator_defaults_and_overrides(self):
        from gaia2d.instrument.psf import RowellLSF
        model = RowellLSF(fov=1)
        for overrides in ({}, dict(source_shot_gain=1., calib_floor=0.)):
            with self.subTest(overrides=overrides):
                observed, expected_profiles = model.simulate(
                    [0.], [0.], [10000.], [.1, .5], n_ccd=4,
                    rng=np.random.default_rng(52), **overrides)
                rng = np.random.default_rng(52)
                expected = np.stack([sample_ccd_flux(
                    profile, n_ccd=4, background=120., read_noise=5.,
                    rng=rng, **overrides)[0] for profile in expected_profiles])
                np.testing.assert_array_equal(observed, expected)

    def test_measured_profile_forwards_noise_overrides(self):
        from gaia2d.instrument.simulation import measured_al_profile
        _, source = measured_al_profile(15., psf_model="gaussian")
        for overrides in ({}, dict(source_shot_gain=1., calib_floor=0.)):
            _, observed = measured_al_profile(
                15., n_ccd=4, psf_model="gaussian", add_noise=True,
                rng=np.random.default_rng(19), **overrides)
            expected, _ = sample_ccd_flux(source, n_ccd=4, rng=np.random.default_rng(19), **overrides)
            np.testing.assert_array_equal(observed, expected)

    def test_invalid_settings_and_resume_compatibility(self):
        for kwargs in [dict(exposure_time_s=0), dict(exposure_time_s=np.nan), dict(background=-1),
                       dict(read_noise=-1), dict(n_ccd=0), dict(source_shot_gain=0),
                       dict(source_shot_gain=np.nan), dict(calib_floor=-1)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                sample_ccd_flux([1.], **kwargs)
        with self.assertRaises(ValueError):
            sample_ccd_flux([np.nan])
        self.assertFalse(saved_noise_matches(dict(noise_frac=.03), 4.42))
        saved = dict(noise_model=NOISE_MODEL, noise_model_version=NOISE_MODEL_VERSION,
                     ccd_exposure_time_s=4.42, background_rate_e_per_s=0., read_noise_e=0.,
                     source_shot_gain=DEFAULT_SOURCE_SHOT_GAIN, calib_floor=DEFAULT_CALIB_FLOOR)
        self.assertTrue(saved_noise_matches(saved, 4.42))
        self.assertFalse(saved_noise_matches(saved, 8.84))
        self.assertFalse(saved_noise_matches(saved, 4.42, read_noise=4.))
        self.assertFalse(saved_noise_matches(saved, 4.42, source_shot_gain=1.))
        self.assertFalse(saved_noise_matches(saved, 4.42, calib_floor=0.))
        self.assertFalse(saved_noise_matches({**saved, 'noise_model_version': 1}, 4.42))
        self.assertFalse(saved_noise_matches({k: v for k, v in saved.items() if k != 'source_shot_gain'}, 4.42))


if __name__ == '__main__':
    unittest.main()
