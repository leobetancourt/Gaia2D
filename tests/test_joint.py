"""Joint reconstruction with the empirical LSF: geometry, repeated samples and recovery of a known field."""
import unittest
from unittest.mock import patch

import numpy as np
from astropy.table import Table

from gaia2d.instrument.empirical_lsf import EmpiricalLSF
from gaia2d.instrument.epoch_images import transit_year
from gaia2d.recon import main, rl

SCALE, N_AL = .0589, 12
RA, DEC = 150., -40.
BACKGROUND = 12*4494*.0009828       # electrons per sample for 1 e-/pixel/s
STARS = {11: (0., 0., 20000.), 12: (.9, .5, 10000.)}    # east, north [arcsec], electrons per CCD


def field_tables(scans=48, seed=3):
    """Noiseless WC2 epoch tables, one per star of STARS.

    Every window holds the light of every star inside its AC range, through the same
    per-window empirical LSF that the reconstruction uses.
    """
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 360, scans, endpoint=False)+rng.uniform(-2, 2, scans)
    tables = {}
    for sid, (e0, n0, _) in STARS.items():
        rows = []
        for t, angle in enumerate(angles):
            ticks = int((1717.6256+4*365.25*(.1+5*t/scans))*21600/(4096*50e-9))
            rows.append(dict(source_id=sid, transit_id=(ticks << 17) | ((t % 2) << 15) | (500+100*(sid % 7)),
                res_ref_time=0, ccd_row=1+t % 3, ra0=RA+e0/3600/np.cos(np.deg2rad(DEC)), dec0=DEC+n0/3600,
                angle=angle, ac_win_coord=np.zeros(10, int), al_win_coord=np.zeros(10, int),
                al_origin=-(N_AL-1)/2*SCALE+rng.uniform(-.02, .02, 10), ac_origin=rng.uniform(-.2, .2, 10)))
        table = Table(rows=rows)
        samples = np.full((scans, 10, N_AL), BACKGROUND)
        for t, row in enumerate(rows):
            psi = np.deg2rad(row['angle'])
            for af in range(2, 10):
                p = dict(row=t, transit_id=row['transit_id'], af=af, observed=np.zeros(N_AL))
                lsf = EmpiricalLSF(table, 1.5, 17.).prepare([p])
                x = row['al_origin'][af]+np.arange(N_AL)*SCALE
                for e, n, flux in STARS.values():
                    al = (e-e0)*np.sin(psi)+(n-n0)*np.cos(psi)
                    ac = -(e-e0)*np.cos(psi)+(n-n0)*np.sin(psi)
                    if abs(ac-row['ac_origin'][af]) <= 1.06:
                        samples[t, af] += flux*lsf(p, (x-al)[None]*1000)[0]
        table['samples'] = samples
        tables[sid] = table
    return tables


def windows(table):
    """Stand-in for collect_windows, which needs the archive's packed format."""
    return [dict(row=t, transit_id=int(row['transit_id']), af=af, values=np.array(row['samples'][af]),
                 profile=np.array(row['samples'][af]), kind='1D', angle=float(row['angle']), scale=SCALE,
                 ac_scale=2.1216, acq=0, proc=0, gate=0, aocs=0, truncated=False, ipd_background_rate=1.,
                 ipd_background_error=0., al_origin=row['al_origin'][af], ac_origin=row['ac_origin'][af],
                 parallax_factor_al=0., parallax_factor_ac=0., year=transit_year(row['transit_id'], 0))
            for t, row in enumerate(table) for af in range(2, 10)]


class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = field_tables()
        with patch.object(main.epoch_images, 'collect_windows', windows):
            cls.profiles, cls.audit, cls.summary = main.prepare_profiles(cls.tables, 11)

    def solve(self, profiles=None, tables=None, **options):
        profiles, tables = profiles or self.profiles, tables or self.tables
        response = main.empirical_response(profiles, tables, dict.fromkeys(tables, 1.5), dict.fromkeys(tables, 17.))
        return main.solve(profiles, response_fn=response, **{**dict(fov=3., pixel_size=.03), **options})

    def check_field(self, result, position, flux_tolerance):
        e, n = np.meshgrid(result['coords'], result['coords'])
        for east, north, flux in STARS.values():
            near = result['image']*(np.hypot(e-east, n-north) < .12)
            self.assertLess(np.hypot((near*e).sum()/near.sum()-east, (near*n).sum()/near.sum()-north), position)
            self.assertAlmostEqual(near.sum()/flux, 1., delta=flux_tolerance)

    def test_registration_places_the_neighbour(self):
        row = self.summary[self.summary['source_id'] == 12][0]
        self.assertAlmostEqual(row['east_arcsec'], .9, delta=.005)
        self.assertAlmostEqual(row['north_arcsec'], .5, delta=.005)

    def test_implausible_fit_falls_back_to_the_catalogue(self):
        bad = dict(dra=2e5, ddec=0., pmra=4e5, pmdec=0., parallax=3e4, source='fit')
        gaia = dict(pmra=1., pmdec=2., parallax=.5)
        with patch.object(main.epoch_images, 'collect_windows', windows), \
                patch.object(main.epoch_images, 'fit_source_motion', return_value=bad):
            _, _, summary = main.prepare_profiles(self.tables, 11, astrometry={11: gaia, 12: gaia})
        self.assertEqual([summary[k][0] for k in ('dra', 'pmra', 'pmdec', 'parallax')], [0., 1., 2., .5])

    def test_joint_rl_recovers_positions_and_fluxes(self):
        for stack in (True, False):
            with self.subTest(stack=stack):
                self.check_field(self.solve(iterations=150, stack=stack), .01, .06)

    def test_admm_with_lsf_matches_the_explicit_matrix(self):
        profiles = [p for p in self.profiles if p['source_id'] == 11]
        tables = {11: self.tables[11]}
        grid = dict(fov=1.5, pixel_size=.05)
        result = self.solve(profiles, tables, method='admm_tv', iterations=30, tv_weight=1e-3, **grid)

        charge = np.median([(p['observed']-p['background']).sum() for p in profiles])
        response = main.empirical_response(profiles, tables, {11: 1.5}, {11: 17.})
        operator, raw, background, coords, _ = rl.build_psf_A_stacked(profiles, 1.5, .05, response_fn=response)
        matrix = operator @ np.eye(len(coords)**2)
        matrix[:, ~main.footprint(profiles, 1.5, .05, 5)] = 0.
        expected = rl.ADMM_TV((raw-background)/charge, matrix, len(coords), n_iter=30, tv_weight=1e-3)*charge
        np.testing.assert_allclose(result['image'].ravel(), expected, atol=1e-4*expected.max())

    def test_repeated_samples_count_once(self):
        first = [p for p in self.profiles if p['source_id'] == 11]
        tables = {1: self.tables[11], 2: self.tables[11]}
        profiles = [dict(p, source_id=s) for s in (1, 2) for p in first]
        n = len(first)
        self.assertEqual(main.mark_repeated_samples(profiles, tables), n*N_AL)
        self.assertTrue(all(p['keep'].all() for p in profiles[:n]))
        self.assertFalse(any(p['keep'].any() for p in profiles[n:]))
        options = dict(tables=tables, fov=1.5, pixel_size=.05, iterations=20, min_ccds=1, stack=False)
        once = self.solve(profiles[:n], **options)['image']
        np.testing.assert_allclose(self.solve(profiles, **options)['image'], once, atol=1e-9*once.max())


if __name__ == '__main__':
    unittest.main()
