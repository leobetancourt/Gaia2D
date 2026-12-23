import unittest

import numpy as np
from astropy.table import Table
from astropy.wcs import WCS
from scipy.integrate import quad
from scipy.special import erf

from gaia2d.instrument.simulation import prepare_image_transit_scene, simulate_gaia_transit_from_prepared_scene, simulate_gaia_transit_with_image, simulate_gaia_transit_with_lsf
from gaia2d.instrument.psf import PSFConfig, GaiaLSFModel, AL_PIXEL_ARCSEC, AC_PIXEL_ARCSEC

_trapz = getattr(np, "trapezoid", None) or np.trapz


class PSFTests(unittest.TestCase):
    def test_density_fwhm_and_ac_projection_match_numerical_integral(self):
        for model in ("gaussian", "moffat"):
            psf = PSFConfig(model)
            self.assertAlmostEqual(psf.density(.05, 0, .1) / psf.density(0, 0, .1), .5)
            for eta in (0., .07, .2):
                for offset in (0., .08):
                    expected = quad(lambda y: psf.density(eta, y, .1), -.12-offset, .12-offset)[0]
                    actual = psf.lsf(eta, .1, .24, ac_center_arcsec=offset)
                    self.assertAlmostEqual(float(actual), expected, places=10)

    def test_bin_integrals_and_total_normalization(self):
        edges = np.linspace(-.531, .531, 19)
        gaussian = PSFConfig("gaussian")
        sigma = gaussian.scale(.1)
        expected = .5 * np.diff(erf(edges / (np.sqrt(2)*sigma)))
        np.testing.assert_allclose(gaussian.sampled_lsf(edges, .1), expected / sum(expected), atol=1e-14)
        for model in ("gaussian", "moffat"):
            psf = PSFConfig(model)
            bins = psf.sampled_lsf(edges, .1, .3, normalize=False)
            expected = [quad(lambda eta: psf.lsf(eta, .1, .3), low, high)[0]
                        for low, high in zip(edges[:-1], edges[1:])]
            np.testing.assert_allclose(bins, expected, rtol=1e-11, atol=1e-13)
            self.assertAlmostEqual(psf.sampled_lsf(edges, .1, .3).sum(), 1.)

    def test_moffat_projection_is_not_a_1d_moffat_slice(self):
        psf = PSFConfig("moffat", 3.5)
        alpha = psf.scale(.1)
        ratio = psf.lsf(alpha, .1) / psf.lsf(0., .1)
        self.assertAlmostEqual(float(ratio), 2**(.5-3.5))
        self.assertNotAlmostEqual(float(ratio), 2**(-3.5))

    def test_direct_and_prepared_paths_share_the_selected_psf(self):
        sources = Table(dict(source_id=[1], ra=[10.], dec=[20.], phot_g_mean_flux=[4000.]))
        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [41., 41.]
        wcs.wcs.crval = [10., 20.]
        wcs.wcs.cdelt = [-.025/3600, .025/3600]
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        y, x = np.mgrid[:81, :81]
        templates = {}
        for model in ("gaussian", "moffat"):
            psf = PSFConfig(model)
            image = 1000 * .025**2 * psf.density((x-40)*.025, (y-40)*.025, .1) + .001
            scene = prepare_image_transit_scene(sources, 1, image, wcs, psf_model=model,
                                                gaia_fwhm_arcsec=.1, moffat_beta=3.5)
            for angle in (0., .7):
                direct, metadata = simulate_gaia_transit_with_image(sources, 1, angle, image, wcs,
                    psf_model=model, gaia_fwhm_arcsec=.1, moffat_beta=3.5, add_noise=False, return_metadata=True)
                prepared, prepared_metadata = simulate_gaia_transit_from_prepared_scene(scene, angle,
                    add_noise=False, return_metadata=True)
                np.testing.assert_allclose(direct, prepared, rtol=1e-12)
                np.testing.assert_allclose(metadata["unit_lsf"], psf.sampled_lsf(metadata["eta_edges"], .1, 2.12))
                self.assertAlmostEqual(metadata["scaled_lsf_fit_amplitude"], 4000.)
                self.assertEqual(metadata["psf_model"], model)
                self.assertEqual(prepared_metadata["psf_model"], model)
                templates[model] = metadata["unit_lsf"]
            noisy_direct, noisy_metadata = simulate_gaia_transit_with_image(sources, 1, 0., image, wcs,
                psf_model=model, add_noise=True, rng=np.random.default_rng(42), return_metadata=True)
            noisy_prepared, _ = simulate_gaia_transit_from_prepared_scene(scene, 0.,
                add_noise=True, rng=np.random.default_rng(42), return_metadata=True)
            np.testing.assert_array_equal(noisy_direct, noisy_prepared)
            self.assertEqual(noisy_metadata['noise_model'], 'source_gain_poisson_ccd_fractional')
            self.assertEqual(noisy_metadata['ccd_exposure_time_s'], 4.42)
            self.assertNotIn('gaussian_noise_sigma', noisy_metadata)
        self.assertFalse(np.allclose(templates["gaussian"], templates["moffat"]))

    def test_invalid_configuration_fails(self):
        for model, beta in [("other", 3.5), ("moffat", 1.), ("moffat", np.nan)]:
            with self.assertRaises(ValueError):
                PSFConfig(model, beta)


class GaiaPSFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = [GaiaLSFModel(), GaiaLSFModel(halo_frac=0.), GaiaLSFModel(nu_eff=1.3, wfe_rms_nm=40.)]

    def test_lsfs_and_psf_integrate_to_one(self):
        for m in self.models:
            for pixel_integrated in (False, True):
                for lsf in (m.al_lsf, m.ac_lsf):
                    u = np.arange(-1024, 1024, 1/16)
                    self.assertAlmostEqual(lsf(u, pixel_integrated).sum() / 16, 1., places=12)
            # 2D: separable grid sum over a wide region, pixel-integrated PSF sampled at pixel centres
            u = np.arange(-1000, 1001.)
            self.assertAlmostEqual(m.psf(u, u).sum(), 1., places=3)
            # PSFConfig.lsf (per arcsec) integrates to 1 without a window
            eta = np.arange(-1024, 1024, 1/16) * AL_PIXEL_ARCSEC
            psf = PSFConfig("gaia", gaia=m)
            self.assertAlmostEqual(psf.lsf(eta, .1).sum() * AL_PIXEL_ARCSEC / 16, 1., places=12)

    def test_window_lsf_matches_2d_integral(self):
        m = self.models[0]
        v = np.linspace(-6, 6, 4801)
        for offset in (0., .9):
            for u in (0., 1.3, 5.):
                in_win = m._mix(lambda c: m._eval("al", c, u, False)
                                * _trapz(m._eval("ac", c, v + offset / AC_PIXEL_ARCSEC, False), v))
                self.assertAlmostEqual(float(m.al_lsf_in_window(u, offset, 12 * AC_PIXEL_ARCSEC)),
                                       float(in_win), places=5)

    def test_sampled_lsf_is_not_renormalized_for_gaia(self):
        edges = np.linspace(-.531, .531, 19)
        m = self.models[0]
        psf = PSFConfig("gaia", gaia=m)
        bins = psf.sampled_lsf(edges, .1, 2.12)
        expected = [quad(lambda eta: psf.lsf(eta, .1, 2.12), lo, hi)[0] for lo, hi in zip(edges[:-1], edges[1:])]
        np.testing.assert_allclose(bins, expected, rtol=2e-4)  # linear-interp grid vs adaptive quad
        self.assertLess(bins.sum(), m.ac_window_fraction(0., 2.12))
        self.assertGreater(bins.sum(), .7)
        self.assertAlmostEqual(psf.sampled_lsf(edges, .1, 2.12, normalize=True).sum(), 1.)
        self.assertAlmostEqual(PSFConfig("moffat").sampled_lsf(edges, .1, 2.12).sum(), 1.)

    def test_transit_flux_is_phot_g_mean_flux_times_window_fraction(self):
        sources = Table(dict(source_id=[1], ra=[10.], dec=[20.], phot_g_mean_flux=[4000.]))
        m = self.models[0]
        flux = simulate_gaia_transit_with_lsf(sources, 1, .3, add_noise=False, psf_model="gaia", gaia_model=m)
        frac = PSFConfig("gaia", gaia=m).sampled_lsf(np.linspace(-.531, .531, 19), .1, 2.12).sum()
        np.testing.assert_allclose(flux.sum(axis=1), 4000. * frac)

    def test_halo_and_colour_behaviour(self):
        base, no_halo, red = self.models
        self.assertEqual(no_halo.scattered_frac, 0.)
        self.assertAlmostEqual(base.scattered_frac, base.halo_frac)
        self.assertGreater(GaiaLSFModel(wfe_rms_nm=40., nu_eff=1.7).scattered_frac, red.scattered_frac)
        self.assertGreater(GaiaLSFModel(nu_eff=1.3).fwhm_pix(), GaiaLSFModel(nu_eff=1.7).fwhm_pix())
        self.assertLess(base.ac_window_fraction(0.), no_halo.ac_window_fraction(0.))

    def test_image_kernels_are_not_defined_for_gaia(self):
        psf = PSFConfig("gaia")
        for call in (lambda: psf.kernel(.1, .025), lambda: psf.density(0., 0., .1), lambda: psf.scale(.1)):
            with self.assertRaises(NotImplementedError):
                call()
        with self.assertRaises(ValueError):
            PSFConfig("moffat", gaia=GaiaLSFModel())
        with self.assertRaises(ValueError):
            GaiaLSFModel(halo_frac=1.)


if __name__ == "__main__":
    unittest.main()
