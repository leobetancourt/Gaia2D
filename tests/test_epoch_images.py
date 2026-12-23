"""Real-window layout and inverse-problem checks; no archive/network access."""

import unittest
import numpy as np
from astropy.table import Table

from gaia2d.instrument.epoch_images import collect_windows, prepare_profiles, validate_target, prepare_native_samples, collapse_native_samples, gate_exposure_seconds
from gaia2d.recon.rl import build_epoch_A as projection_matrix, reconstruct_epoch as reconstruct
from gaia2d.recon.faststack import stack_native_images


def epoch_fixture(resolved_ac=False):
    rows = []
    for index in range(3):
        bright = index < 2
        nal = np.array([40]+[18]*9 if bright else [20, 6]+[12]*8)
        nac = np.array([6, 6]+[12]*8 if bright else [3]+[1]*9)
        if not bright:
            nal[-1] = nac[-1] = 0
        pieces = []
        for a, c in zip(nal[1:], nac[1:]):
            al = (np.arange(a)-(a-1)/2)
            signal = 1000.*(index+1)*np.exp(-.5*(al/1.2)**2)
            weights = np.ones(c)
            if resolved_ac and c > 1:
                weights = np.exp(-.5*((np.arange(c)-(c-1)/2)/1.1)**2)
            weights = weights/max(weights.sum(), 1.e-30)
            pieces.append((signal[:, None]*weights[None, :]+4./max(c, 1)).ravel())
        rows.append(dict(
            source_id=2202703050388170880, transit_id=100+index,
            ra0=327.9089702385441, dec0=59.294446619837984,
            ccd_row=2 if bright else 4, g_class=0 if bright else 3,
            af19_centring=np.array([7 if bright else 3]),
            shape_af=np.array([], dtype=int) if bright else np.full(12, 11),
            n_samp_al=nal, n_samp_ac=nac, sm_samples=np.ones(nal[0]*nac[0]),
            af19_samples=np.concatenate(pieces), scan_pos_angle=np.full(10, index*45.),
            sample_size_al=np.full(10, 58.9), sample_size_ac=np.full(10, 176.8),
            ccd_acq_flags=np.zeros(10, dtype=int), ccd_proc_flags=np.zeros(20, dtype=int),
            gates=np.full(10, index), aocs_update=np.zeros(10, dtype=int)))
    table = Table()
    for key in rows[0]:
        if isinstance(rows[0][key], np.ndarray):
            column = np.empty(len(rows), dtype=object)
            for i, row in enumerate(rows): column[i] = row[key]
            table[key] = column
        else:
            table[key] = [row[key] for row in rows]
    return table


class EpochImageTests(unittest.TestCase):
    def test_source_position_and_integer_identity(self):
        table = epoch_fixture()
        self.assertLess(validate_target(table, 2202703050388170880,
                                       327.9089702385441, 59.294446619837984), 1.e-6)
        with self.assertRaises(ValueError):
            validate_target(table, 2202703050388170881, 327.9089702385441, 59.294446619837984)
        with self.assertRaises(ValueError):
            validate_target(table, 2202703050388170880, 48., 5.)

    def test_native_axes_missing_window_and_centroid(self):
        windows = collect_windows(epoch_fixture())
        self.assertEqual(len(windows), 27)
        self.assertEqual(windows[1]['values'].shape, (12, 18))
        expected = 1000.*np.exp(-.5*((np.arange(18)-8.5)/1.2)**2)+4.
        np.testing.assert_allclose(windows[1]['profile'], expected)
        self.assertEqual(windows[-1]['kind'], 'missing')
        selected, audit = prepare_profiles(windows, background_mode="edge", registration="peak", normalize=True)
        self.assertEqual(len(selected), 23)  # 8+8+7 AF2-9 windows.
        self.assertEqual(len(audit), 27)
        self.assertAlmostEqual(selected[0]['centre'], 8.5)
        self.assertAlmostEqual(np.sum(selected[0]['observed']-selected[0]['background']), 1.)
        np.testing.assert_allclose(selected[0]['observed']-selected[0]['background'],
                                   selected[8]['observed']-selected[8]['background'], atol=1.e-10)

    def test_quality_rejections_are_audited(self):
        windows = collect_windows(epoch_fixture())
        windows[1]['gate'] = 32
        windows[2]['proc'] = 256  # Saturation.
        windows[3]['acq'] = 16
        windows[4]['profile'][2] = np.nan
        selected, audit = prepare_profiles(windows, background_mode="edge", registration="peak", normalize=True)
        self.assertEqual(len(selected), 19)
        self.assertIn('multiple gates or gate release', audit['reason'])
        self.assertIn('cosmic/saturation/discarded samples/no window', audit['reason'])
        self.assertIn('short or nonfinite profile', audit['reason'])

    def test_degree_angles_and_variable_window_sizes(self):
        profiles = [dict(angle=0., scale=.1, centre=1.5, observed=np.zeros(4), background=np.zeros(4)),
                    dict(angle=90., scale=.1, centre=2.5, observed=np.zeros(6), background=np.zeros(6))]
        matrix, _, _, coords, covered = projection_matrix(profiles, fov=.4, pixel_size=.1)
        scene = np.zeros((4, 4)); scene[1, 2] = 1.
        projected = matrix@scene.ravel()
        # At 0 degrees AL follows north, at 90 degrees it follows east.
        np.testing.assert_array_equal(projected, np.r_[0., 1., 0., 0., 0., 0., 1., 0.])
        self.assertEqual(covered.sum(), 8)  # Six-sample window loses two uncovered edge rows.

    def test_rl_recovers_two_sources_with_known_background(self):
        profiles = [dict(angle=angle, scale=.059, centre=8.5,
                         observed=np.zeros(18), background=np.full(18, .002))
                    for angle in np.arange(0., 180., 15.)]
        matrix, _, _, coords, covered = projection_matrix(profiles, fov=1.2, pixel_size=.03)
        self.assertTrue(covered.all())
        truth = np.zeros((40, 40)); truth[22, 15] = .8; truth[13, 26] = .2
        model = matrix@truth.ravel()+.002
        for index, p in enumerate(profiles): p['observed'] = model[index*18:(index+1)*18]
        result = reconstruct(profiles, fov=1.2, pixel_size=.03, n_iter=180, smooth_sigma_pix=0.)
        image = result['image']
        self.assertTrue(np.all(np.isfinite(image)) and np.all(image >= 0))
        self.assertLess(result['rms'][-1], .1*result['rms'][0])
        self.assertGreater(image[21:24, 14:17].sum(), .65)
        self.assertGreater(image[12:15, 25:28].sum(), .12)

    def test_empty_selection_is_an_explicit_error(self):
        with self.assertRaisesRegex(ValueError, 'No usable profiles'):
            projection_matrix([])


class StackTests(unittest.TestCase):
    @staticmethod
    def stamp(gate=8, angle=0., brightness=1000., background_rate=30.):
        time_s = gate_exposure_seconds(gate)
        area = .1*.2
        signal = np.full((2, 4), brightness*area*time_s)
        background = np.full((2, 4), background_rate*area*time_s)
        charge = signal.sum()
        return dict(values=signal+background, observed=(signal+background)/charge,
                    background=background/charge, net_electrons=charge,
                    angle=angle, scale=.1, centre=1.5, ac_scale=.2,
                    ac_centre=.5, n_ac=2, gate=gate, af=2, transit_id=gate)

    def test_nominal_exposure_active_tdi_lines_and_invalid_gates(self):
        self.assertAlmostEqual(gate_exposure_seconds(8), .2515968)
        self.assertAlmostEqual(gate_exposure_seconds(9), .5031936)
        self.assertAlmostEqual(gate_exposure_seconds(4), .0157248)
        self.assertAlmostEqual(gate_exposure_seconds(0), 4494*.0009828)
        for bad in [15, 8|32, 8|16, 4.0]:
            with self.assertRaises(ValueError): gate_exposure_seconds(bad)

    def test_rotated_flat_field_and_flux_conservation_with_different_exposures(self):
        samples = [self.stamp(gate=8), self.stamp(gate=9, angle=37.)]
        result, audit = stack_native_images(samples, fov=1.2, pixel_size=.05)
        valid = result['effective_exposure_s'] > 0
        np.testing.assert_allclose(result['rate'][valid], 1000.*.05**2, rtol=1.e-12)
        expected_e = sum((p['values']-p['background']*p['net_electrons']).sum() for p in samples)
        self.assertAlmostEqual(result['accumulated_electrons'].sum(), expected_e, places=10)
        self.assertAlmostEqual(audit['projected_net_electrons'].sum(), expected_e, places=10)
        expected_area_time = sum(gate_exposure_seconds(p['gate'])*8*.1*.2 for p in samples)
        self.assertAlmostEqual(result['effective_exposure_s'].sum()*.05**2, expected_area_time, places=12)

    def test_exposure_weighted_mean_not_sum_of_rates(self):
        a, b = self.stamp(gate=8, brightness=100.), self.stamp(gate=9, brightness=400.)
        result, _ = stack_native_images([a, b], fov=1.2, pixel_size=.05)
        expected = (100.+2*400.)/3*.05**2
        valid = result['effective_exposure_s'] > 0
        np.testing.assert_allclose(result['rate'][valid], expected, rtol=1.e-12)

    def test_gaia_ac_direction_registration_and_signed_pixel_flux(self):
        p = self.stamp(background_rate=0.)
        p['values'] = np.zeros((2, 4)); p['values'][0, 1] = 100.; p['values'][1, 3] = -2.
        result, _ = stack_native_images([p], fov=1.2, pixel_size=.025)
        image = result['accumulated_electrons']
        self.assertAlmostEqual(image.sum(), 98., places=10)
        self.assertLess(image.min(), 0.)
        positive = np.maximum(image, 0.)
        east, north = np.meshgrid(result['coords'], result['coords'])
        # At theta=0, a native sample at AC=-0.1 is EAST=+0.1.
        self.assertAlmostEqual((positive*east).sum()/positive.sum(), .1, places=10)
        self.assertAlmostEqual((positive*north).sum()/positive.sum(), -.05, places=10)


class NativeSampleTests(unittest.TestCase):
    @staticmethod
    def sample(n_ac=2):
        return dict(angle=0., scale=.1, centre=1.5, ac_scale=.2,
                    ac_centre=(n_ac-1)/2, n_ac=n_ac,
                    observed=np.arange(n_ac*4, dtype=float).reshape(n_ac, 4),
                    background=np.zeros((n_ac, 4)))

    def test_2d_flattening_and_flux_counts_not_averages(self):
        p = self.sample()
        matrix, observed, _, _, mask = projection_matrix([p], fov=.4, pixel_size=.1)
        np.testing.assert_array_equal(observed, np.arange(8))
        self.assertTrue(mask.all())
        # Each native rectangle contains two sky pixels; a uniform unit-flux
        # image therefore predicts TWO electrons per measurement, not one.
        np.testing.assert_array_equal(matrix@np.ones(16), np.full(8, 2.))
        scene = np.zeros((4, 4)); scene[1, 0] = 1.; scene[3, 3] = 2.
        # At theta=0, +AL is north and +AC is WEST (Gaia LPC convention).
        expected = np.zeros(8); expected[5] = 1.; expected[3] = 2.
        np.testing.assert_array_equal(matrix@scene.ravel(), expected)

    def test_sum_over_ac_recovers_collapsed_operator_and_coverage(self):
        p = self.sample()
        native, _, _, _, _ = projection_matrix([p], fov=.4, pixel_size=.1)
        control, _, _, _, _ = projection_matrix(collapse_native_samples([p]), fov=.4, pixel_size=.1)
        np.testing.assert_array_equal(native.toarray().reshape(2, 4, 16).sum(axis=0), control.toarray())
        np.testing.assert_array_equal(native.T@np.ones(8), control.T@np.ones(4))
        np.testing.assert_array_equal(control@np.ones(16), np.full(4, 4.))

    def test_partial_footprints_have_distinct_row_counts_but_unit_coverage(self):
        p = self.sample(n_ac=3)
        matrix, _, _, _, _ = projection_matrix([p], fov=.4, pixel_size=.1)
        np.testing.assert_array_equal(matrix@np.ones(16), np.repeat([1., 2., 1.], 4))
        np.testing.assert_array_equal(matrix.T@np.ones(12), np.ones(16))

    def test_mixed_native_1d_and_2d_measurements(self):
        two_d = self.sample()
        one_d = dict(angle=90., scale=.1, centre=1.5,
                     observed=np.arange(4, dtype=float), background=np.zeros(4))
        matrix, observed, _, _, _ = projection_matrix([two_d, one_d], fov=.4, pixel_size=.1)
        self.assertEqual(matrix.shape, (12, 16))
        np.testing.assert_array_equal(observed, np.r_[np.arange(8), np.arange(4)])
        np.testing.assert_array_equal(matrix.T@np.ones(12), np.full(16, 2.))

    def test_opposite_directed_angle_reverses_both_native_indices(self):
        p = self.sample()
        a, _, _, _, _ = projection_matrix([p], fov=.4, pixel_size=.1)
        b, _, _, _, _ = projection_matrix([dict(p, angle=180.)], fov=.4, pixel_size=.1)
        scene = np.zeros((4, 4)); scene[1, 0] = 1.; scene[3, 3] = 2.
        np.testing.assert_array_equal((b@scene.ravel()).reshape(2, 4),
                                      (a@scene.ravel()).reshape(2, 4)[::-1, ::-1])

    def test_empty_native_rows_keep_original_measurement_indices(self):
        p = self.sample(n_ac=4)
        matrix, observed, _, _, supported = projection_matrix([p], fov=.4, pixel_size=.1)
        np.testing.assert_array_equal(observed, p['observed'].ravel()[supported])
        self.assertEqual(supported.sum(), 8)
        np.testing.assert_array_equal(np.flatnonzero(supported), np.arange(4, 12))
        np.testing.assert_array_equal(matrix.T@np.ones(8), np.ones(16))

    def test_native_preparation_preserves_ccd_charge_and_matched_collapse(self):
        table = epoch_fixture(resolved_ac=True)
        table['af19_samples'][0][108] = -.5
        selected, audit = prepare_native_samples(collect_windows(table), background_mode="edge", registration="peak", normalize=True)
        self.assertEqual(len(selected), 23)
        self.assertEqual(selected[0]['observed'].shape, (12, 18))
        self.assertAlmostEqual(selected[0]['ac_centre'], 5.5, places=5)
        self.assertTrue(any(p['observed'].ndim == 1 for p in selected))
        control = collapse_native_samples(selected)
        for p, q in zip(selected, control):
            self.assertAlmostEqual((p['observed']-p['background']).sum(), 1.)
            if p['observed'].ndim == 2:
                np.testing.assert_allclose(q['observed'], p['observed'].sum(axis=0))
                np.testing.assert_allclose(q['background'], p['background'].sum(axis=0))
        self.assertEqual(audit['negative_pixels_clipped'].sum(), 1)

    def test_native_rl_recovers_two_sources_with_known_background(self):
        profiles = [dict(angle=angle, scale=.059, centre=8.5, ac_scale=.2,
                         ac_centre=3.5, n_ac=8, observed=np.zeros((8, 18)),
                         background=np.full((8, 18), .001))
                    for angle in np.arange(0., 180., 30.)]
        matrix, _, background, coords, covered = projection_matrix(profiles, fov=1.2, pixel_size=.03)
        truth = np.zeros((40, 40)); truth[22, 15] = .8; truth[13, 26] = .2
        model = np.full(covered.size, .001)
        model[covered] = matrix@truth.ravel()+background
        for i, p in enumerate(profiles): p['observed'] = model[i*144:(i+1)*144].reshape(8, 18)
        result = reconstruct(profiles, fov=1.2, pixel_size=.03, n_iter=180, smooth_sigma_pix=0.)
        image = result['image']
        self.assertTrue(np.all(np.isfinite(image)) and np.all(image >= 0))
        self.assertLess(result['rms'][-1], .1*result['rms'][0])
        self.assertGreater(image[21:24, 14:17].sum(), .65)
        self.assertGreater(image[12:15, 25:28].sum(), .12)
        self.assertEqual(result['sample_offsets'][-1], 6*144)
        np.testing.assert_array_equal(result['sample_shapes'], np.tile([8, 18], (6, 1)))


if __name__ == '__main__':
    unittest.main()
