"""Independent native-coordinate, shear, adjoint and joint-RL checks."""
import unittest
import numpy as np
from gaia2d.common.helpers import sky_vectors, local_coordinates
from gaia2d.instrument.epoch_images import sample_centres
from gaia2d.recon.rl import build_native_A as projection_operator, reconstruct_native as reconstruct
from gaia2d.instrument.psf import RowellLSF


def record(angle=0.,ra=216.,dec=23.,exposure=2.,vz=.008):
    return dict(source_id=1,transit_id=1,af=2,ra0=ra,dec0=dec,
        w0=-.30,z0=.03,dw=.059,dz=0.,cw=.003,vz=vz,angle=angle,
        observed=np.ones(12),background=np.ones(12)*3,keep=np.ones(12,bool),
        ac_width=.4,exposure=exposure,fov=1)


class NativeGeometryTests(unittest.TestCase):
    def test_native_equations_and_sky_projection(self):
        p=record();w,z=sample_centres(p)
        np.testing.assert_allclose(w,-.30+np.arange(12)*.059)
        np.testing.assert_allclose(z,.03+np.arange(12)*.008)
        c=(np.arange(20)+.5)*.04-.4
        a,d=local_coordinates(sky_vectors(c,216.,23.),216.,23.)
        e,n=np.meshgrid(c,c)
        np.testing.assert_allclose(a,e.ravel(),atol=1.e-9)
        np.testing.assert_allclose(d,n.ravel(),atol=1.e-9)

    def test_direct_native_response_and_adjoint_with_shear(self):
        records=[record(37.),record(123.,ra=216.0001,exposure=4.)]
        op,_,_,c,keep,_=projection_operator(records,216.,23.,fov=.8,pixel_size=.04)
        vectors=sky_vectors(c,216.,23.);model=RowellLSF(fov=1);blocks=[]
        for p in records:
            a,d=local_coordinates(vectors,p['ra0'],p['dec0']);t=np.deg2rad(p['angle'])
            w=a*np.sin(t)+d*np.cos(t);z=-a*np.cos(t)+d*np.sin(t)
            wc,zc=sample_centres(p)
            direct=model.evaluate((wc[:,None]-w[None,:])/.059,1.42)
            direct*=np.abs(z[None,:]-zc[:,None])<=p['ac_width']/2
            blocks.append(direct*p['exposure'])
        dense=np.concatenate(blocks)[keep]
        rng=np.random.default_rng(1422);x=rng.uniform(size=400);y=rng.normal(size=op.shape[0])
        self.assertLess(np.linalg.norm(op@x-dense@x)/np.linalg.norm(dense@x),.001)
        self.assertAlmostEqual(float(np.dot(op@x,y)),float(np.dot(x,op.T@y)),places=10)
        self.assertGreater(op.correction.nnz,0)
        self.assertTrue(np.all(op@x>=-1.e-12))

    def test_joint_rl_with_known_background_and_unequal_exposures(self):
        records=[record(a,ra=216.+i*.00001,exposure=1.+i*.4,vz=.001) for i,a in enumerate(range(0,180,30))]
        op,_,_,c,keep,_=projection_operator(records,216.,23.,fov=.8,pixel_size=.04)
        self.assertTrue(keep.all())
        truth=np.zeros((20,20));truth[10,10]=100;truth[12,7]=30
        observed=op@truth.ravel()+3.
        for i,p in enumerate(records):p['observed']=observed[i*12:(i+1)*12]
        fit=reconstruct(records,216.,23.,fov=.8,pixel_size=.04,n_iter=200,smooth_sigma_pix=0.)
        self.assertTrue(np.isfinite(fit['image']).all())
        self.assertTrue(np.all(fit['image']>=0))
        self.assertLess(fit['final_rms'],fit['rms'][0]*.03)


if __name__=='__main__':unittest.main()
