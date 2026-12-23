"""Shared style is explicit and reversible in notebook plotting contexts."""
import unittest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gaia2d.tools import plot


class PlotStyleTests(unittest.TestCase):
    def test_context_controls_axes_and_restores_defaults(self):
        before=plt.rcParams.copy()
        with plot.style(usetex=False,axis_linewidth=1.7,label_size=14,tick_size=9):
            fig,ax=plt.subplots()
            self.assertEqual(ax.spines['left'].get_linewidth(),1.7)
            self.assertEqual(ax.xaxis.label.get_size(),14)
            self.assertEqual(ax.get_xticklabels()[0].get_fontsize(),9)
            self.assertFalse(plt.rcParams['text.usetex'])
            plt.close(fig)
        for key in ['text.usetex','axes.linewidth','axes.labelsize','xtick.labelsize']:
            self.assertEqual(plt.rcParams[key],before[key])

    def test_tex_and_explicit_overrides(self):
        params=plot.style_parameters(**{'axes.linewidth':2.})
        self.assertTrue(params['text.usetex'])
        self.assertEqual(params['font.serif'],['Computer Modern Roman'])
        self.assertEqual(params['axes.linewidth'],2.)


if __name__=='__main__':unittest.main()
