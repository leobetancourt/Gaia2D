"""Reconstruction objects: plotting in notebooks, loading saved results, old tuple unpacking."""
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import gaia2d
from gaia2d.reconstruction import Reconstruction
from gaia2d.tools.output import save


def fake(method='rl', psf='none', radius=None, side=50, fov=1.):
    east = (np.arange(side)+.5)*fov/side-fov/2
    x, y = np.meshgrid(east, east)
    image = np.exp(-(x**2+y**2)/(2*.03**2))+1e-2*np.exp(-((x-.3)**2+y**2)/(2*.03**2))
    settings = dict(source_id=123, method=method, psf=psf, radius_arcsec=radius, fov_arcsec=fov,
                    pixel_size_arcsec=fov/side)
    return Reconstruction(dict(image=image, primary_peak=2., coverage=np.ones_like(image)), settings)


class ReconstructionTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_plot_has_east_left_and_default_extent(self):
        rec = fake(radius=.1)
        ax = rec.plot()
        self.assertEqual(ax.get_xlim(), (.5, -.5))       # extent .8 is clipped to the half field .5
        self.assertEqual(ax.get_title(), '123')
        self.assertAlmostEqual(rec.plot_extent, .8)
        ax = rec.plot(extent=.3, stretch='asinh', colorbar=True)
        self.assertEqual(ax.get_xlim(), (.3, -.3))
        self.assertEqual(len(ax.figure.axes), 2)

    def test_several_share_axes_and_are_titled_by_method(self):
        axes = gaia2d.plot([fake(), fake('os_em', 'empirical')], extent=.4)
        self.assertEqual(len(axes), 2)
        self.assertEqual(axes[1].get_title(), fake('os_em', 'empirical').label)
        self.assertEqual(axes[1].get_ylabel(), '')
        self.assertEqual(axes[1].get_xlim(), (.4, -.4))
        with self.assertRaises(ValueError):
            gaia2d.plot([fake(), fake()], titles=['one'])

    def test_draws_into_given_axes_and_saves_png_and_pdf(self):
        fig, ax = plt.subplots()
        with tempfile.TemporaryDirectory() as folder:
            self.assertIs(gaia2d.plot(fake(), ax=ax, save=Path(folder)/'figure'), ax)
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ['figure.pdf', 'figure.png'])

    def test_style_does_not_leak_and_repr_png(self):
        before = plt.rcParams.copy()
        self.assertTrue(fake()._repr_png_().startswith(b'\x89PNG'))
        for key in ('text.usetex', 'axes.linewidth', 'font.family', 'mathtext.fontset'):
            self.assertEqual(plt.rcParams[key], before[key])

    def test_load_round_trip_and_tuple_unpacking(self):
        rec = fake()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            save(rec.result, folder, title='123', fov=rec.fov, pixel_size=rec.pixel_size, method='rl')
            (folder/'settings.json').write_text(json.dumps(rec.settings))
            loaded = gaia2d.load(folder)
            np.testing.assert_array_equal(loaded.image, rec.image)
            self.assertEqual((loaded.primary_peak, loaded.fov, loaded.output_dir), (2., 1., folder))
            self.assertIsInstance(gaia2d.plot(folder/'reconstruction.npz'), plt.Axes)
            result, output = loaded
            self.assertIs(result, loaded.result)
            self.assertEqual(output, folder)


if __name__ == '__main__':
    unittest.main()
