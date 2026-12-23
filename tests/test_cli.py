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
from gaia2d.tools.archive import Archive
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


class CLITests(unittest.TestCase):
    def test_reject_invalid_arguments_without_archive(self):
        for tail in ([str(SID), '--radius', 'nan'], ['123.0'], ['-1'],
                     [str(SID), '--iterations', '0'], [str(SID), '--method', 'bogus'],
                     [str(SID), '--radius', '2', '--fov', '2'],
                     [str(SID), '--fov', '1', '--pixel-size', '.3']):
            with self.subTest(tail=tail), patch('astroquery.gaia.GaiaClass', side_effect=AssertionError):
                self.assertEqual(main(['reconstruct', *tail]), 2)

    def test_download_joint_reconstruct_and_rerun_completely_offline(self):
        primary, neighbour = native_table(SID, resolved=True), native_table(SID+1, 1)
        catalogue = Table(dict(source_id=np.array([SID, SID+1], dtype=np.int64),
            ra=[float(primary['ra0'][0]), float(neighbour['ra0'][0])],
            dec=[float(primary['dec0'][0])]*2))
        archive = Mock()
        archive.launch_job_async.side_effect = [Mock(get_results=lambda: catalogue[:1]),
                                                Mock(get_results=lambda: catalogue)]
        archive.load_data.side_effect = [{'epoch': [primary]}, {'epoch': [neighbour]}]
        with tempfile.TemporaryDirectory() as directory:
            cache, output = Path(directory)/'cache', Path(directory)/'result'
            argv = ['reconstruct', '--method', 'rl', str(SID), '--radius', '.2',
                    '--fov', '.8', '--pixel-size', '.04', '--iterations', '2',
                    '--cache-dir', str(cache), '--output-dir', str(output)]
            with patch('astroquery.gaia.GaiaClass', return_value=archive):
                self.assertEqual(main(argv), 0)
            self.assertEqual(archive.load_data.call_count, 2)
            with np.load(output/'reconstruction.npz') as result:
                self.assertEqual(set(result['source_ids']), {SID, SID+1})
                self.assertEqual(result['image'].shape, (20, 20))
                self.assertTrue(np.isfinite(result['image']).all())
            with fits.open(output/'reconstruction.fits') as image:
                self.assertEqual(image[0].header['SRCID'], str(SID))
                self.assertEqual(image[0].header['RA_REF'], catalogue['ra'][0])
            self.assertTrue((output/'reconstruction.png').is_file())
            self.assertTrue((output/'duplicates.ecsv').is_file())
            with patch('astroquery.gaia.GaiaClass', side_effect=AssertionError('Unexpected network')):
                self.assertEqual(main(argv), 0)
            # A corrupt local download is replaced and validated before use.
            (cache/'epoch_images'/str(SID)/'epoch_images.xml').write_text('broken')
            archive.load_data.side_effect = [{'epoch': [primary]}]
            with patch('astroquery.gaia.GaiaClass', return_value=archive):
                self.assertEqual(main(argv), 0)

    def test_single_source_and_empty_cone(self):
        target = Table(dict(source_id=np.array([SID], dtype=np.int64), ra=[10.], dec=[20.]))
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
            self.assertIn('gaiadr4.gaia_source', query)
            self.assertNotIn('TOP', query)

    def test_missing_epoch_product_is_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Table(dict(source_id=np.array([SID], dtype=np.int64), ra=[10.], dec=[20.]))
            archive = Mock()
            archive.launch_job_async.return_value.get_results.return_value = target
            archive.load_data.return_value = {}
            with patch('astroquery.gaia.GaiaClass', return_value=archive):
                self.assertEqual(main(['reconstruct', str(SID), '--cache-dir', directory]), 1)
            self.assertFalse(list(Path(directory).rglob('epoch_images.xml')))
