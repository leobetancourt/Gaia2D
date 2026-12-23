"""PSF and LSF tables digitized from Rowell et al. (2021)."""

from pathlib import Path

import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz

# Digitized empirical effective AL line-spread functions.
def _reference_directory():
    return Path(__file__).resolve().parent / 'reference'


ROWELL_LSF_PATH = _reference_directory() / 'rowell2021_fig11_lsf.csv'


class RowellLSF:
    def __init__(self, path=ROWELL_LSF_PATH, fov=1):

        self.path = Path(path)
        self.fov = fov
        data = np.genfromtxt(self.path, delimiter=',', names=True)
        data = data[data['fov'] == fov]
        self.nu_grid = np.unique(data['nu_eff'])
        if self.nu_grid.size < 2:
            raise ValueError(f'No colour grid for FOV {fov}')
        self.curves = [np.sort(data[data['nu_eff'] == nu], order='al_pix') for nu in self.nu_grid]
        self.input_integrals = []
        for curve in self.curves:
            if not np.all(np.diff(curve['al_pix']) > 0) or not np.all(np.isfinite(curve['lsf'])):
                raise ValueError('LSF curves must have ordered positions and finite values')
            area = float(_trapz(curve['lsf'], curve['al_pix']))
            if not np.isfinite(area) or area <= 0:
                raise ValueError('LSF curves must have positive finite integrals')
            self.input_integrals.append(area)
            curve['lsf'] /= area

    def evaluate(self, al_pix, nu_eff=1.55):

        if not np.isfinite(nu_eff) or not self.nu_grid[0] <= nu_eff <= self.nu_grid[-1]:
            raise ValueError('nu_eff is outside the digitized range [1.24, 1.72]')
        upper = int(np.clip(np.searchsorted(self.nu_grid, nu_eff), 1, len(self.nu_grid)-1))
        lower = upper-1
        fraction = (nu_eff-self.nu_grid[lower])/(self.nu_grid[upper]-self.nu_grid[lower])
        lo, hi = self.curves[lower], self.curves[upper]
        return ((1-fraction)*np.interp(al_pix, lo['al_pix'], lo['lsf'], left=0., right=0.)
                + fraction*np.interp(al_pix, hi['al_pix'], hi['lsf'], left=0., right=0.))


# Figure 4 supplies illustrative mean G0 models, not calibrated colour families.
from scipy.interpolate import RegularGridInterpolator
PSF2D_DIRECTORY = _reference_directory() / "rowell2021_fig4"

class MeanPSF2D:
    def __init__(self,fov,directory=PSF2D_DIRECTORY):
        self.path=Path(directory)/f'fov{fov}_g0.npz'
        with np.load(self.path) as a:
            self.al=a['al_pix'].copy();self.ac=a['ac_pix'].copy();self.values=a['value'].copy()
            if int(a['component'])!=0:raise ValueError('Only mean G0 is a standalone PSF.')
        if (self.values.shape!=(len(self.ac),len(self.al)) or not np.isfinite(self.values).all()
                or np.any(self.values<0) or np.any(np.diff(self.al)<=0) or np.any(np.diff(self.ac)<=0)):
            raise ValueError('Invalid positive 2D mean PSF grid.')
        integral=float(_trapz(_trapz(self.values,self.al,axis=1),self.ac))
        if not np.isclose(integral,1.,rtol=1e-5):raise ValueError('Mean PSF must have unit saved-support integral.')
        self._pixel=RegularGridInterpolator((self.ac,self.al),self.values,bounds_error=False,fill_value=0.)
        self.offsets=np.arange(12)-5.5
        # The sum is bilinear between the union of shifted knots. Bracket
        # each finite-support edge within 1e-9 detector pixels, preserving its
        # jump to zero without spreading it across an ordinary interpolation cell.
        knots=(self.ac[:,None]-self.offsets[None,:]).ravel()
        edges=(self.ac[[0,-1],None]-self.offsets[None,:]).ravel()
        self.bin_ac=np.unique(np.r_[knots,edges-1.e-9,edges+1.e-9])
        aa,vv=np.meshgrid(self.al,self.bin_ac)
        binned=np.zeros_like(aa)
        for offset in self.offsets:
            binned+=self._pixel(np.column_stack(((vv+offset).ravel(),aa.ravel()))).reshape(aa.shape)
        self._binned=RegularGridInterpolator((self.bin_ac,self.al),binned,bounds_error=False,fill_value=0.)

    def pixel_response(self,u,v):
        u,v=np.broadcast_arrays(u,v)
        return self._pixel(np.column_stack((v.ravel(),u.ravel()))).reshape(u.shape)

    def binned_response(self,u,v):
        u,v=np.broadcast_arrays(u,v)
        return self._binned(np.column_stack((v.ravel(),u.ravel()))).reshape(u.shape)
