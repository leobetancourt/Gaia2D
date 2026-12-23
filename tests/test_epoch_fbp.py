"""Native FBP geometry and explicit Gaia-background subtraction invariants."""
import unittest
import numpy as np
from astropy.table import Table
from gaia2d.recon.fbp import reconstruct_epoch as reconstruct_fbp
from gaia2d.recon.rl import reconstruct_epoch as reconstruct
from gaia2d.instrument.epoch_images import collect_windows, prepare_profiles
from gaia2d.recon.fbp import filtered_back_projection
from tests.test_epoch_images import epoch_fixture

class EpochFBPTests(unittest.TestCase):
    def test_native_fbp_matches_standard_ramp_and_hann(self):
        angles = np.array([0., 17., 80., 80., 170., 197.])
        scans = np.random.default_rng(91).normal(size=(len(angles), 1, 18))
        profiles = [dict(angle=a, scale=.059, centre=8.5, observed=s[0]+3.,
                         background=np.full(18, 3.)) for a, s in zip(angles, scans)]
        for filter_name in ('ramp', 'hann'):
            result = reconstruct_fbp(profiles, fov=1.2, pixel_size=.02, filter_name=filter_name)
            standard = filtered_back_projection(scans, np.deg2rad(angles), fov=1.2,
                pixel_size=.02, n_al=18, delta_eta=.059, filter_name=filter_name)
            np.testing.assert_allclose(result['image'], standard, atol=1e-14)
            self.assertTrue(np.any(result['image'] < 0))
            self.assertAlmostEqual(result['angular_weights'].sum(), np.pi)

    def test_registered_native_profile_and_ac_support(self):
        p = dict(angle=0., scale=.059, centre=7.8, observed=np.arange(18.)+20,
                 background=np.full(18,20.), ac_scale=.18, ac_centre=0., n_ac=1)
        result = reconstruct_fbp([p], fov=1.2, pixel_size=.02)
        p2 = dict(p, observed=p['observed']+37, background=p['background']+37)
        np.testing.assert_allclose(result['image'], reconstruct_fbp([p2],fov=1.2,pixel_size=.02)['image'])
        east,north = np.meshgrid(result['coords'],result['coords'])
        outside = ((-east < -.09) | (-east >= .09)
                   | (north < -7.8*.059) | (north > (17-7.8)*.059))
        self.assertTrue(np.all(result['coverage'][outside]==0))
        self.assertTrue(np.all(result['image'][outside]==0))

    def test_rl_subtracts_once_and_saves_signed_samples(self):
        p = dict(angle=0., scale=.059, centre=8.5, observed=np.arange(18.)/100,
                 background=np.full(18,.05))
        result = reconstruct([p],fov=.8,pixel_size=.02,n_iter=3)
        np.testing.assert_allclose(result['observed'], result['raw_observed']-result['subtracted_background'])
        self.assertTrue(np.any(result['observed']<0))
        self.assertTrue(np.all(result['background']==0))
        self.assertEqual(result['background_policy'],'subtract')
        net = dict(p, observed=p['observed']-p['background'], background=np.zeros(18))
        expected = reconstruct([net],fov=.8,pixel_size=.02,n_iter=3)
        np.testing.assert_allclose(result['image'],expected['image'])

    def test_empty_shape_votable_and_gaia_default(self):
        t=epoch_fixture()
        t['shape_af'][0]=''
        windows=collect_windows(t)
        samples,audit=prepare_profiles(windows, registration="peak", normalize=True)
        self.assertEqual(len(samples),0)
        self.assertTrue(np.all(audit['background_mode']=='gaia'))
        self.assertIn('missing/negative Gaia IPD background',audit['reason'])

if __name__=='__main__': unittest.main()
