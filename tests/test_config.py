"""Config classes, config files and the options derived from them."""
from dataclasses import dataclass
from pathlib import Path
import tempfile
import unittest

from click.testing import CliRunner
import numpy as np

from gaia2d import Target, load_config, run_config
from gaia2d.cli import cli

CONFIGS = Path(__file__).resolve().parents[1]/'configs'


class ConfigTests(unittest.TestCase):
    def test_example_configs_load(self):
        for path in CONFIGS.glob('*.py'):
            with self.subTest(path=path.name):
                load_config(path)()

    def test_undecorated_config_is_rejected(self):
        class Forgotten(Target):
            source_id: int = 5
            radius: float = 2.
        with self.assertRaisesRegex(TypeError, 'dataclass'):
            Forgotten(source_id=5)

    def test_field_defaults_and_validation(self):
        @dataclass(frozen=True)
        class Mine(Target):
            source_id: int = 5
        self.assertAlmostEqual(Mine().fov, 6.)
        self.assertAlmostEqual(Mine(radius=2.).fov, 8.)
        for bad in (dict(method='fbp'), dict(iterations=0), dict(pixel_size=0.), dict(fov=1., pixel_size=.3),
                    dict(radius=2., fov=2.), dict(smooth_sigma=-1.), dict(source_id=-1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Mine(**bad)

    def test_simulated_binary_is_recovered_by_every_method(self):
        with tempfile.TemporaryDirectory() as directory:
            for method in ('rl', 'admm_tv', 'fbp', 'faststack'):
                with self.subTest(method=method):
                    result, output = run_config(CONFIGS/'Binary.py', Path(directory)/method,
                                                method=method, iterations=100)
                    image = result['image']
                    self.assertEqual(image.shape, (40, 40))
                    centres = (np.arange(40)+.5)*.025-.5
                    east, north = np.meshgrid(centres, centres)
                    def peak(e, n):
                        return image[np.hypot(east-e, north-n) < .06].max()
                    self.assertLess(np.hypot(*(centres[i] for i in np.unravel_index(image.argmax(), image.shape))), .04)
                    # Same distance from the primary, but no star there.
                    self.assertGreater(peak(.3, 0), 1.5*max(peak(-.3, 0), peak(0, .3), peak(0, -.3)))
                    self.assertTrue((output/'reconstruction.fits').is_file())

    def test_run_options_and_plot_command(self):
        runner = CliRunner()
        binary = str(CONFIGS/'Binary.py')
        self.assertIn('--delta-g', runner.invoke(cli, ['run', binary, '--help']).output)
        # Options of one config must not leak into the next.
        self.assertNotIn('--delta-g', runner.invoke(cli, ['run', str(CONFIGS/'Cone.py'), '--help']).output)
        with tempfile.TemporaryDirectory() as directory:
            args = ['run', binary, '--method', 'fbp', '--no-add-noise', '--output-dir', directory]
            self.assertEqual(runner.invoke(cli, args).exit_code, 0)
            self.assertEqual(runner.invoke(cli, ['plot', directory, '--stretch', 'log']).exit_code, 0)
            self.assertTrue((Path(directory)/'plot.png').is_file())
            changed = runner.invoke(cli, [*args, '--delta-g', '2'])
            self.assertEqual(changed.exit_code, 1)
            self.assertIn('settings changed', changed.output)
        self.assertEqual(runner.invoke(cli, ['run', binary, '--iterations', '0']).exit_code, 2)


if __name__ == '__main__':
    unittest.main()
