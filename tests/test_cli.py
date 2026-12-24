"""Offline CLI tests with a fake archive and the real native solver."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from astropy.io import fits
from astropy.table import Table

from click.testing import CliRunner

from gaia2d.cli import cli
from gaia2d.run import _settings
from gaia2d.tools.archive import Archive
from gaia2d.tools.output import primary_peak
from tests.test_epoch_images import epoch_fixture


SID = 2202703050388170880


def main(argv):
    return CliRunner().invoke(cli, argv).exit_code


def native_table(sid, offset=0, resolved=False):
    table = epoch_fixture()[:1] if resolved else epoch_fixture()[2:]
    table['source_id'] = np.array([sid], dtype=np.int64)
    table['transit_id'] = [102+offset*(1 << 17)]
    table['ra0'] = np.asarray(table['ra0'])+offset*.00003
    for name, value in dict(sample_pos_al=-300., sample_pos_ac=0., shear_term_al=0.,
                            shear_term_ac=0., background=.1, al_win_coord=0,
                            ac_win_coord=0).items():
        table[name] = np.full((1, 10), value)
    if resolved:
        table['sample_pos_ac'] = np.full((1, 10), -5.5*176.8)
    table['res_ref_time'] = [0]
    return table


def catalogue(*rows):
    """gaia_source rows (source_id, ra, dec) with the columns the archive query returns."""
    ids, ra, dec = zip(*rows)
    n = len(rows)
    return Table(dict(source_id=np.array(ids, dtype=np.int64), ra=ra, dec=dec, pmra=[0.]*n, pmdec=[0.]*n,
        parallax=[0.]*n, phot_g_mean_mag=[16.]*n,
        bp_rp=[1.]*n, nu_eff_used_in_astrometry=np.ma.masked_array([1.5]*n, mask=[False]*n),
        pseudocolour=np.ma.masked_array([0.]*n, mask=[True]*n), ipd_frac_multi_peak=[0]*n))


class CLITests(unittest.TestCase):
    def test_reject_invalid_arguments_without_archive(self):
        for tail in (['123.0'], ['0'], [str(SID), '--iterations', '0'],
                     [str(SID), '--method', 'bogus'],
                     [str(SID), '--fov', '1', '--pixel-size', '.3'], [str(SID), '--smooth-sigma', '-1'],
                     [str(SID), '--method', 'fbp', '--psf', 'empirical'], [str(SID), '--radius', '1'],
                     [str(SID), '--method', 'admm_tv', '--psf', 'mean2d']):
            with self.subTest(tail=tail), patch('astroquery.gaia.GaiaClass', side_effect=AssertionError):
                self.assertEqual(main(['reconstruct', *tail]), 2)
        for tail in ([], ['nan'], ['0'], ['2', '--fov', '2'], ['1', '--method', 'fbp']):
            with self.subTest(joint=tail), patch('astroquery.gaia.GaiaClass', side_effect=AssertionError):
                self.assertEqual(main(['joint-reconstruct', str(SID), *tail]), 2)

    def test_defaults_depend_on_the_psf(self):
        defaults = dict(psf='none', radius=None, fov=None, pixel_size=.02, iterations=200, smooth_sigma=None,
                        tv_weight=.01, stack=True, min_ccds=5, nu_eff=None, motion='fit', normalize=True)
        def settings(method='rl', **changes):
            s = _settings(SID, method=method, **{**defaults, **changes})
            return s['psf'], s['smooth_sigma_pix'], round(s['fov_arcsec'], 6)
        self.assertEqual(settings(), ('none', .75, 3.))
        self.assertEqual(settings(psf='empirical'), ('empirical', 0., 3.))
        self.assertEqual(settings('os_em', psf='empirical'), ('empirical', 0., 3.))
        counts = [_settings(SID, method=m, **{**defaults, 'iterations': None})['iterations'] for m in ('rl', 'os_em')]
        self.assertEqual(counts, [200, 20])
        self.assertEqual(settings('faststack', radius=2.), ('none', .75, 6.))
        self.assertEqual(settings(psf='mean2d', smooth_sigma=.5), ('mean2d', .5, 6.))

    def test_download_joint_reconstruct_and_rerun_completely_offline(self):
        primary, neighbour = native_table(SID, resolved=True), native_table(SID+1, 1)
        both = catalogue(*[(int(t['source_id'][0]), float(t['ra0'][0]), float(primary['dec0'][0]))
                           for t in (primary, neighbour)])
        archive = Mock()
        archive.launch_job_async.side_effect = [Mock(get_results=lambda: both[:1]), Mock(get_results=lambda: both)]
        archive.load_data.side_effect = [{'epoch': [primary]}, {'epoch': [neighbour]}]
        with tempfile.TemporaryDirectory() as directory:
            cache, output = Path(directory)/'cache', Path(directory)/'result'
            argv = ['joint-reconstruct', str(SID), '.2', '--psf', 'mean2d', '--fov', '.8',
                    '--pixel-size', '.04', '--iterations', '2', '--cache-dir', str(cache), '--output-dir', str(output)]
            with patch('astroquery.gaia.GaiaClass', return_value=archive):
                self.assertEqual(main(argv), 0)
            self.assertEqual(archive.load_data.call_count, 2)
            with np.load(output/'reconstruction.npz') as result:
                self.assertEqual(set(result['source_ids']), {SID, SID+1})
                self.assertEqual(result['image'].shape, (20, 20))
            with fits.open(output/'reconstruction.fits') as image:
                self.assertEqual(image[0].header['SRCID'], str(SID))
                self.assertEqual(image[0].header['RA_REF'], both['ra'][0])
            self.assertTrue((output/'reconstruction.png').is_file())
            with patch('astroquery.gaia.GaiaClass', side_effect=AssertionError('Unexpected network')):
                self.assertEqual(main(argv), 0)
                self.assertEqual(main([*argv, '--smooth-sigma', '1']), 1)      # different settings, same folder
            # A corrupt local download is replaced and validated before use.
            (cache/'epoch_images'/str(SID)/'epoch_images.xml').write_text('broken')
            archive.load_data.side_effect = [{'epoch': [primary]}]
            with patch('astroquery.gaia.GaiaClass', return_value=archive):
                self.assertEqual(main(argv), 0)
            self.assertEqual(main(['plot', str(output), '--stretch', 'log', '--extent', '.2']), 0)
            self.assertTrue((output/'plot.png').is_file())
            self.assertTrue((output/'plot.pdf').is_file())

    def test_primary_peak_ignores_brighter_edge(self):
        image = np.zeros((100, 100))        # 0.03 arcsec pixels
        image[50, 50], image[50, 95] = 4., 40.
        self.assertEqual(primary_peak(image, 3.), 4.)
        image[50, 50] = 0.
        with self.assertRaisesRegex(ValueError, 'no-normalize'):
            primary_peak(image, 3.)

    def test_single_source_and_empty_cone(self):
        target = catalogue((SID, 10., 20.))
        with tempfile.TemporaryDirectory() as directory:
            client = Mock()
            client.launch_job_async.return_value.get_results.return_value = target
            with patch('astroquery.gaia.GaiaClass', return_value=client):
                archive = Archive(directory)
                sources, _ = archive.select_sources(SID)
                self.assertEqual(list(sources['source_id']), [SID])
                client.launch_job_async.return_value.get_results.return_value = target[:0]
                sources, _ = archive.select_sources(SID, radius=2.)
            self.assertEqual(list(sources['source_id']), [SID])
            query = client.launch_job_async.call_args.args[0]
            for text in ('gaiadr4.gaia_source', 'nu_eff_used_in_astrometry', 'phot_g_mean_mag'):
                self.assertIn(text, query)
            self.assertNotIn('TOP', query)

    def test_missing_epoch_product_is_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Mock()
            archive.launch_job_async.return_value.get_results.return_value = catalogue((SID, 10., 20.))
            archive.load_data.return_value = {}
            with patch('astroquery.gaia.GaiaClass', return_value=archive):
                self.assertEqual(main(['reconstruct', str(SID), '--cache-dir', directory]), 1)
            self.assertFalse(list(Path(directory).rglob('epoch_images.xml')))
