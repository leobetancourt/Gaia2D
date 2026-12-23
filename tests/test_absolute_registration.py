"""Absolute (Gaia sample_pos) registration, source motion, electrons, and AC offsets in the operators."""

import unittest
import numpy as np

from gaia2d.instrument.epoch_images import (REFERENCE_YEAR, fit_source_motion, gate_exposure_seconds, prepare_profiles,
                          source_motion_offsets)
from gaia2d.recon import rl

SCALE = .0589


def moving_star_windows(pmra=12., pmdec=-7., parallax=2., n=300, seed=0, flux=5000., gate=0, dra=0., ddec=0.):
    """1D windows of a point source offset by (dra, ddec) [mas] from ra0/dec0 at the reference epoch
    and moving with (pmra, pmdec, parallax) [mas/yr, mas].
    Each window starts at a random al_origin; the profile is a Gaussian (sigma 0.07", about
    Gaia's width) at the source's true AL position, in electrons, plus a flat background of 50 e-."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        psi = rng.uniform(0, 360)
        year = rng.uniform(2014.6, 2020.0)
        f_al, f_ac = rng.uniform(-1, 1, 2)
        w = dict(angle=psi, year=year, parallax_factor_al=f_al, parallax_factor_ac=f_ac)
        al, ac = source_motion_offsets(w, dict(pmra=pmra, pmdec=pmdec, parallax=parallax, dra=dra, ddec=ddec))
        al_origin = -6*SCALE+rng.uniform(-.1, .1)
        x = al_origin+np.arange(12)*SCALE
        y = flux*np.exp(-.5*((x-al)/.07)**2)+50.
        w.update(row=k, transit_id=1000+k, af=2+k % 8, kind='1D', values=y, profile=y, scale=SCALE,
                 ac_scale=0., acq=0, proc=0, gate=gate, aocs=0, truncated=False,
                 ipd_background_rate=np.nan, ipd_background_error=np.nan,
                 al_origin=al_origin, ac_origin=rng.uniform(-.2, .2), true_al=al, true_ac=ac)
        out.append(w)
    return out


class AbsoluteRegistrationTests(unittest.TestCase):
    def test_motion_fit_recovers_proper_motion_and_parallax(self):
        windows = moving_star_windows(dra=40., ddec=-25.)   # e.g. primary of an unresolved pair
        selected, audit = prepare_profiles(windows, background_mode='edge')
        m = audit.meta['motion']
        self.assertEqual(audit.meta['registration'], 'absolute')
        self.assertAlmostEqual(m['dra'], 40., delta=1.)
        self.assertAlmostEqual(m['ddec'], -25., delta=1.)
        self.assertAlmostEqual(m['pmra'], 12., delta=.5)
        self.assertAlmostEqual(m['pmdec'], -7., delta=.5)
        self.assertAlmostEqual(m['parallax'], 2., delta=.5)
        # every window's centre puts the source at its true AL position (to a few mas)
        err = [(p['al_origin']+p['centre']*p['scale'])-p['true_al'] for p in selected]
        self.assertLess(np.max(np.abs(err)), .003)
        # AC window centre relative to the source
        for p in selected:
            self.assertAlmostEqual(p['ac_offset'], p['ac_origin']-p['true_ac'], delta=.003)

    def test_fit_ignores_peaks_that_jump_to_a_companion(self):
        windows = moving_star_windows(seed=1)
        for w in windows[::7]:   # a brighter blob 0.3" away in every 7th window
            x = w['al_origin']+np.arange(12)*SCALE
            w['profile'] = w['values'] = w['values']+8000.*np.exp(-.5*((x-w['true_al']-.3)/.07)**2)
        m = fit_source_motion([dict(w, peak_centre=float(np.argmax(w['profile'])))
                               for w in windows])
        self.assertAlmostEqual(m['pmra'], 12., delta=2.)
        self.assertAlmostEqual(m['parallax'], 2., delta=2.)

    def test_given_and_no_motion(self):
        windows = moving_star_windows(seed=2)
        sel, audit = prepare_profiles(windows, background_mode='edge',
                                      motion=dict(pmra=12., pmdec=-7., parallax=2.))
        self.assertEqual(audit.meta['motion']['source'], 'given')
        err = [(p['al_origin']+p['centre']*p['scale'])-p['true_al'] for p in sel]
        self.assertLess(np.max(np.abs(err)), 1e-9)
        sel, audit = prepare_profiles(windows, background_mode='edge', motion=None)
        for p in sel:
            self.assertAlmostEqual(p['centre'], -p['al_origin']/p['scale'])
            self.assertAlmostEqual(p['ac_offset'], p['ac_origin'])

    def test_electrons_by_default_and_legacy_normalization(self):
        windows = moving_star_windows(seed=3, n=20)
        sel, _ = prepare_profiles(windows, background_mode='edge', motion=None)
        for p, w in zip(sel, windows):
            np.testing.assert_allclose(p['observed'], w['profile'])
            self.assertEqual(p['exposure_ratio'], 1.)
        sel, _ = prepare_profiles(windows, background_mode='edge', registration='peak', normalize=True)
        for p in sel:
            self.assertAlmostEqual((p['observed']-p['background']).sum(), 1.)
            self.assertNotIn('ac_offset', p)

    def test_gated_window_exposure_ratio(self):
        sel, _ = prepare_profiles(moving_star_windows(seed=4, n=20, gate=5), background_mode='edge', motion=None)
        self.assertAlmostEqual(sel[0]['exposure_ratio'], gate_exposure_seconds(5)/gate_exposure_seconds(0))

    def test_missing_sample_pos_is_rejected_not_guessed(self):
        windows = moving_star_windows(seed=5, n=20)
        windows[0]['al_origin'] = np.nan
        sel, audit = prepare_profiles(windows, background_mode='edge', motion=None)
        self.assertEqual(len(sel), 19)
        self.assertIn('missing absolute AL position (sample_pos_al)', audit['reason'])

    def test_reference_year(self):
        self.assertEqual(REFERENCE_YEAR, 2017.5)   # gaia_source ref_epoch


class OperatorACOffsetTests(unittest.TestCase):
    def profile(self, **extra):
        p = dict(observed=np.ones(12), background=np.zeros(12), angle=0., scale=SCALE, centre=5.5,
                 transit_id=1, af=2)
        p.update(extra)
        return p

    def test_ac_window_follows_ac_offset(self):
        # angle 0: AL = north, AC = -east; the AC window is 2.12" wide (half 1.06").
        fov, pix = 3.0, .1
        coords = (np.arange(30)+.5)*pix-fov/2
        j = np.argmin(abs(coords))*30+np.argmin(abs(coords+1.15))         # north ~ 0, east = -1.15" -> AC = +1.15"
        for offset, inside in [(0., False), (.3, True), (-.3, False)]:
            A = rl.build_epoch_A([self.profile(ac_offset=offset)], fov, pix)[0]
            self.assertEqual(bool(A[:, [j]].sum() > 0), inside, offset)

    def test_exposure_ratio_scales_the_model(self):
        lsf = lambda p, offs: np.exp(-.5*(offs/60.)**2)
        full = rl.build_psf_A_stacked([self.profile()], 1.0, .05, response_fn=lsf)[0]
        gated = rl.build_psf_A_stacked([self.profile(exposure_ratio=.25)], 1.0, .05, response_fn=lsf)[0]
        x = np.random.default_rng(0).uniform(size=full.shape[1])
        np.testing.assert_allclose(gated@x, .25*(full@x))

    def test_stacked_ac_cover_is_fraction_of_ccd_windows(self):
        lsf = lambda p, offs: np.exp(-.5*(offs/60.)**2)
        ps = [self.profile(af=2, ac_offset=0.), self.profile(af=3, ac_offset=.5)]
        op = rl.build_psf_A_stacked(ps, 3.0, .1, response_fn=lsf)[0]
        coords = (np.arange(30)+.5)*.1-1.5
        col = lambda east: np.argmin(abs(coords))*30+np.argmin(abs(coords-east))
        weight = lambda east: op.projection[:, [col(east)]].sum()
        self.assertAlmostEqual(weight(0.), 1.)            # inside both windows
        self.assertAlmostEqual(weight(-1.35), .5)         # AC = 1.35": only the window at +0.5"
        self.assertAlmostEqual(weight(1.25), 0.)          # AC = -1.25": in neither


if __name__ == '__main__':
    unittest.main()
