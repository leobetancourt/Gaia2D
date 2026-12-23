"""Independent response, adjoint and finite-window tests for PSF-aware RL."""
import unittest
import numpy as np
from gaia2d.instrument.psf import RowellLSF
from gaia2d.recon.rl import build_psf_A as projection_operator, reconstruct_psf as reconstruct


def profiles():
    return [dict(observed=np.ones(18),background=np.zeros(18),angle=angle,
                 scale=.059,centre=8.5) for angle in (0.,37.,90.,143.)]


class PSFProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lsf=RowellLSF(fov=1)

    def test_adjoint_and_direct_response(self):
        ps=profiles();a,_,_,coords,covered=projection_operator(ps,.8,.04,lsf=self.lsf)
        e,n=np.meshgrid(coords,coords);rng=np.random.default_rng(1422)
        x=rng.uniform(size=e.size);y=rng.normal(size=a.shape[0])
        self.assertAlmostEqual(float(np.dot(a@x,y)),float(np.dot(x,a.T@y)),places=10)
        direct=[]
        for p in ps:
            angle=np.deg2rad(p['angle']);al=e*np.sin(angle)+n*np.cos(angle)
            centres=(np.arange(18)-p['centre'])*p['scale']
            direct.extend(self.lsf.evaluate((centres[:,None]-al.ravel()[None,:])/.059,1.42)@x)
        direct=np.asarray(direct)[covered]
        self.assertLess(np.linalg.norm(a@x-direct)/np.linalg.norm(direct),.001)

    def test_edge_loss_is_not_renormalized_and_neighbors_receive_flux(self):
        p=dict(observed=np.ones(4),background=np.zeros(4),angle=0.,scale=.059,centre=1.5)
        a,_,_,coords,_=projection_operator([p],.8,.04,lsf=self.lsf)
        j=len(coords)//2
        centre=np.zeros((len(coords),len(coords)));centre[j,j]=1
        edge=np.zeros_like(centre);edge[-2,j]=1
        c=a@centre.ravel();d=a@edge.ravel()
        self.assertGreater(np.count_nonzero(c),1)
        self.assertGreater(d.sum(),0.)  # Outside the AL sample extent, but LSF wings contribute.
        self.assertLess(d.sum(),c.sum())  # Never normalize each sky pixel to the observed window.

    def test_refining_knots_improves_agreement(self):
        ps=profiles();coarse,_,_,coords,_=projection_operator(ps,.8,.04,lsf=self.lsf,al_knot_arcsec=.01)
        fine,_,_,_,_=projection_operator(ps,.8,.04,lsf=self.lsf,al_knot_arcsec=.0025)
        e,n=np.meshgrid(coords,coords);x=np.exp(-((e-.07)**2+(n+.05)**2)/.004).ravel()
        exact=[]
        for p in ps:
            angle=np.deg2rad(p['angle']);al=e*np.sin(angle)+n*np.cos(angle)
            centres=(np.arange(18)-p['centre'])*p['scale']
            exact.extend(self.lsf.evaluate((centres[:,None]-al.ravel()[None,:])/.059,1.42)@x)
        self.assertLess(np.linalg.norm(fine@x-exact),np.linalg.norm(coarse@x-exact))

    def test_rl_reduces_matched_sample_residual(self):
        ps=profiles();a,_,_,coords,_=projection_operator(ps,.8,.04,lsf=self.lsf)
        truth=np.zeros((20,20));truth[10,8]=1.;truth[12,13]=.4
        expected=a@truth.ravel()
        for i,p in enumerate(ps):p['observed']=expected[i*18:(i+1)*18]
        result=reconstruct(ps,.8,.04,n_iter=150,smooth_sigma_pix=0.,lsf=self.lsf)
        self.assertTrue(np.isfinite(result['image']).all())
        self.assertTrue(np.all(result['image']>=0))
        self.assertLess(result['final_rms'],result['rms'][0]*.05)


if __name__=='__main__':unittest.main()
