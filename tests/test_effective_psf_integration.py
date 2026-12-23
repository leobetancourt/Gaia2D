"""Independent analytic check of physical-pixel integration in the 2D PSF."""
import tempfile,unittest
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from gaia2d.instrument.psf import MeanPSF2D


class EffectivePSFIntegrationTests(unittest.TestCase):
    def test_twelve_effective_pixels_equal_one_by_twelve_rectangle_integral(self):
        sigma_al,sigma_ac=.9,1.3
        coords=np.linspace(-10,10,801)
        al,ac=np.meshgrid(coords,coords)
        values=(ndtr((al+.5)/sigma_al)-ndtr((al-.5)/sigma_al))*(ndtr((ac+.5)/sigma_ac)-ndtr((ac-.5)/sigma_ac))
        values/=np.trapz(np.trapz(values,coords,axis=1),coords)
        with tempfile.TemporaryDirectory() as directory:
            np.savez(Path(directory)/'fov1_g0.npz',al_pix=coords,ac_pix=coords,value=values,component=0,fov=1)
            model=MeanPSF2D(1,directory=directory)
            u=np.array([0.,.3,-1.2,2.5,0.]);v=np.array([0.,6.,-5.5,2.,7.])
            expected=(ndtr((u+.5)/sigma_al)-ndtr((u-.5)/sigma_al))*(ndtr((v+6)/sigma_ac)-ndtr((v-6)/sigma_ac))
            np.testing.assert_allclose(model.binned_response(u,v),expected,rtol=5.e-4,atol=1.e-6)

    def test_native_matrix_against_independent_astropy_wcs_and_raw_grid(self):
        from astropy.wcs import WCS
        from scipy.interpolate import RegularGridInterpolator
        from tests.test_epoch_native import record
        from gaia2d.recon.rl import build_native_psf2d_A
        p=record(37.,ra=216.0001,dec=23.00002);p['ac_width']=2.12
        a,_,_,coords,_=build_native_psf2d_A([p],216.,23.,fov=.8,pixel_size=.04)
        world=WCS(naxis=2);world.wcs.ctype=['RA---TAN','DEC--TAN'];world.wcs.crval=[216.,23.]
        world.wcs.cdelt=[.04/3600]*2;world.wcs.crpix=[(len(coords)+1)/2]*2
        yy,xx=np.indices((len(coords),len(coords)));sky=world.pixel_to_world(xx.ravel(),yy.ravel())
        local=WCS(naxis=2);local.wcs.ctype=['RA---TAN','DEC--TAN'];local.wcs.crval=[p['ra0'],p['dec0']]
        local.wcs.cdelt=[1/3600]*2;local.wcs.crpix=[1,1]
        east,north=local.world_to_pixel(sky);t=np.deg2rad(p['angle'])
        w=east*np.sin(t)+north*np.cos(t);z=-east*np.cos(t)+north*np.sin(t)
        from gaia2d.instrument.psf import PSF2D_DIRECTORY
        with np.load(PSF2D_DIRECTORY/'fov1_g0.npz') as saved:
            interp=RegularGridInterpolator((saved['ac_pix'],saved['al_pix']),saved['value'],bounds_error=False,fill_value=0.)
        j=np.arange(12)[:,None]
        u=(p['w0']+j*p['dw']-w)/p['dw']
        v=(p['z0']+j*p['vz']-z)/(p['ac_width']/12)
        expected=sum(interp(np.column_stack(((v+k-5.5).ravel(),u.ravel()))).reshape(u.shape) for k in range(12))*p['exposure']
        np.testing.assert_allclose(a.toarray(),expected,rtol=2.e-5,atol=2.e-7)
