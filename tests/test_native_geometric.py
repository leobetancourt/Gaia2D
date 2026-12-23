"""Independent sample-rectangle geometry and matched RL validation."""
import unittest
import numpy as np
from gaia2d.recon import rl
from gaia2d.common.helpers import sky_vectors,local_coordinates
from gaia2d.instrument.epoch_images import sample_centres
from tests.test_epoch_native import record


class NativeGeometricTests(unittest.TestCase):
    def test_direct_rectangles_with_shear_exposures_and_dedup(self):
        records=[record(37.),record(123.,ra=216.0001,exposure=4.)]
        records[0]['keep'][3]=False
        a,raw,bg,coords,sources=rl.build_native_geometric_A(records,216.,23.,fov=1.2,pixel_size=.04)
        vectors=sky_vectors(coords,216.,23.);blocks=[]
        for p in records:
            e,n=local_coordinates(vectors,p['ra0'],p['dec0']);t=np.deg2rad(p['angle'])
            w=e*np.sin(t)+n*np.cos(t);z=-e*np.cos(t)+n*np.sin(t)
            wc,zc=sample_centres(p)
            inside=(w[None,:]>=wc[:,None]-p['dw']/2)&(w[None,:]<wc[:,None]+p['dw']/2)
            inside&=np.abs(z[None,:]-zc[:,None])<=p['ac_width']/2
            blocks.append((inside*p['exposure'])[p['keep']])
        np.testing.assert_array_equal(a.toarray(),np.concatenate(blocks))
        self.assertEqual(len(raw),23)
        x=np.arange(a.shape[1])/a.shape[1];y=np.arange(a.shape[0])/a.shape[0]
        self.assertAlmostEqual(float((a@x)@y),float(x@(a.T@y)),places=12)

    def test_matched_rl_with_known_background(self):
        records=[record(angle,exposure=2.+i,vz=.001) for i,angle in enumerate(range(0,180,30))]
        a,*_=rl.build_native_geometric_A(records,216.,23.,fov=.8,pixel_size=.04)
        truth=np.zeros((20,20));truth[10,10]=100;truth[12,7]=30
        observed=a@truth.ravel()+3.
        for i,p in enumerate(records):p['observed']=observed[i*12:(i+1)*12]
        fit=rl.reconstruct_native_geometric(records,216.,23.,fov=.8,pixel_size=.04,n_iter=100,smooth_sigma_pix=0.)
        self.assertTrue(np.isfinite(fit['image']).all())
        self.assertTrue(np.all(fit['image']>=0))
        self.assertLess(fit['final_rms'],fit['rms'][0]*.01)
