"""Independent 12-pixel response, native projection and 2D-RL checks."""
import tempfile
import unittest
import numpy as np
from gaia2d.instrument.psf import MeanPSF2D
from gaia2d.recon.rl import build_native_psf2d_A as projection_matrix, reconstruct_native_psf2d as reconstruct
from gaia2d.common.helpers import sky_vectors, local_coordinates
from gaia2d.instrument.epoch_images import sample_centres, prepare_native_windows
from tests.test_epoch_native import record


class MeanPSF2DTests(unittest.TestCase):
    def test_actual_asymmetric_al_samples_override_nominal_class(self):
        from tests.test_cli import native_table, SID
        table=native_table(SID)
        # Leave the nominal faint class unchanged but supply 15 actual AL
        # samples in AF2. Its first sample is offset, with unequal extents
        # about the epoch reference position. Do not infer 12 or recenter.
        nal=np.array(table['n_samp_al'][0],copy=True);nal[2]=15
        table['n_samp_al'][0]=nal
        nac=np.asarray(table['n_samp_ac'][0])
        table['af19_samples'][0]=100.+np.arange(int(np.sum(nal[1:]*nac[1:])))
        table['sample_pos_al'][0,2]=-120.
        records,_,_=prepare_native_windows({SID:table},include_2d=True)
        p=next(r for r in records if r['af']==2)
        self.assertEqual(len(p['observed']),15)
        centres,_=sample_centres(p)
        expected=-.120+np.arange(15)*float(table['sample_size_al'][0][2])/1000
        np.testing.assert_allclose(centres,expected)
        self.assertNotAlmostEqual(float(centres.mean()),0.)
        ra,dec=float(table['ra0'][0]),float(table['dec0'][0])
        a,*_=projection_matrix([p],ra,dec,fov=1.6,pixel_size=.08)
        self.assertEqual(a.shape[0],15)
        # Dropping actual samples removes only their likelihood rows. The
        # remaining samples retain their original coordinates and response.
        q=dict(p);q['keep']=p['keep'].copy();q['keep'][[0,1,14]]=False
        subset,*_=projection_matrix([q],ra,dec,fov=1.6,pixel_size=.08)
        self.assertEqual(subset.shape[0],12)
        np.testing.assert_allclose(subset.toarray(),a.toarray()[q['keep']])
        # A different class label cannot change sample geometry.
        table['g_class'][0]=2
        other,_,_=prepare_native_windows({SID:table},include_2d=True)
        r=next(r for r in other if r['af']==2)
        np.testing.assert_allclose(sample_centres(r)[0],expected)

    def test_resolved_native_samples_geometry_background_and_duplicates(self):
        from tests.test_cli import native_table, SID
        table=native_table(SID,resolved=True)
        table['shear_term_al']=np.full((1,10),2.)
        table['shear_term_ac']=np.full((1,10),1.)
        records,audit,duplicates=prepare_native_windows({SID:table,SID+1:table.copy()},include_2d=True)
        self.assertEqual(len(records),8)
        self.assertEqual(len(duplicates),8*12*18)
        self.assertEqual(sum(audit['selected']),8)
        p=records[0];w,z=sample_centres(p)
        i,l=np.meshgrid(np.arange(18),np.arange(12))
        np.testing.assert_allclose(w,-.3+i.ravel()*.0589+l.ravel()*.002)
        np.testing.assert_allclose(z,-5.5*.1768+i.ravel()*.001+l.ravel()*.1768)
        np.testing.assert_allclose(p['background'],.1*p['exposure'])
        self.assertEqual(p['ac_bin_pixels'],1)

    def test_mixed_resolved_and_binned_matrix_against_direct_response(self):
        p=record(37.);p.update(n_al=4,ac_bin_pixels=1,dz=.1768,ac_width=.1768,z0=-.1768)
        q=record(123.,ra=216.0001);q['ac_width']=2.12
        a,raw,bg,coords,sids=projection_matrix([p,q],216.,23.,fov=.8,pixel_size=.04)
        vectors=sky_vectors(coords,216.,23.);blocks=[]
        for r in (p,q):
            e,n=local_coordinates(vectors,r['ra0'],r['dec0']);t=np.deg2rad(r['angle'])
            w=e*np.sin(t)+n*np.cos(t);z=-e*np.cos(t)+n*np.sin(t)
            i=np.arange(12)%r.get('n_al',12);l=np.arange(12)//r.get('n_al',12)
            wc=r['w0']+i*r['dw']+l*r['cw'];zc=r['z0']+i*r['vz']+l*r['dz']
            model=MeanPSF2D(r['fov'])
            u=(wc[:,None]-w)/r['dw'];v=(zc[:,None]-z)/.1768 if r is p else (zc[:,None]-z)/(2.12/12)
            response=model.pixel_response(u,v) if r is p else sum(model.pixel_response(u,v+k-5.5) for k in range(12))
            blocks.append(response*r['exposure'])
        np.testing.assert_allclose(a.toarray(),np.concatenate(blocks),rtol=1e-8,atol=1e-11)

    def test_twelve_effective_pixels_and_finite_support(self):
        rng=np.random.default_rng(1422)
        u=rng.uniform(-9.5,9.5,5000);v=rng.uniform(-12,12,5000)
        for fov in (1,2):
            m=MeanPSF2D(fov)
            direct=sum(m.pixel_response(u,v+offset) for offset in np.arange(12)-5.5)
            np.testing.assert_allclose(m.binned_response(u,v),direct,rtol=1e-8,atol=1e-11)
            self.assertTrue(np.all(m.binned_response(u,v)>=0))
            self.assertEqual(float(m.binned_response(20.,0.)),0.)
            self.assertEqual(float(m.binned_response(0.,20.)),0.)
            # The PSF produces a nonzero response outside a hard AC window.
            self.assertGreater(float(m.binned_response(0.,6.5)),0.)

    def test_native_matrix_direct_sum_adjoint_and_disk_cache(self):
        records=[record(37.),record(123.,ra=216.0001,exposure=4.)]
        for i,p in enumerate(records):p['ac_width']=2.12;p['fov']=i+1
        records[0]['keep'][2]=False
        with tempfile.TemporaryDirectory() as cache:
            a,raw,bg,c,sids=projection_matrix(records,216.,23.,fov=.8,pixel_size=.04,cache_dir=cache)
            vectors=sky_vectors(c,216.,23.);blocks=[]
            for p in records:
                east,north=local_coordinates(vectors,p['ra0'],p['dec0']);t=np.deg2rad(p['angle'])
                w=east*np.sin(t)+north*np.cos(t);z=-east*np.cos(t)+north*np.sin(t)
                wc,zc=sample_centres(p);m=MeanPSF2D(p['fov'])
                u=(wc[:,None]-w[None,:])/p['dw'];v=(zc[:,None]-z[None,:])/(p['ac_width']/12)
                direct=sum(m.pixel_response(u,v+offset) for offset in np.arange(12)-5.5)
                blocks.append((direct*p['exposure'])[p['keep']])
            dense=np.concatenate(blocks)
            np.testing.assert_allclose(a.toarray(),dense,rtol=1e-8,atol=1e-11)
            rng=np.random.default_rng(7);x=rng.uniform(size=400);y=rng.normal(size=a.shape[0])
            self.assertAlmostEqual(float(np.dot(a@x,y)),float(np.dot(x,a.T@y)),places=10)
            cached,*_=projection_matrix(records,216.,23.,fov=.8,pixel_size=.04,cache_dir=cache)
            np.testing.assert_array_equal(cached.toarray(),a.toarray())
            self.assertEqual(raw.size,23)

    def test_matched_rl_known_background_and_unequal_exposure(self):
        records=[record(a,exposure=1.+i*.4,vz=.001) for i,a in enumerate(range(0,180,30))]
        for p in records:p['ac_width']=2.12
        a,*_=projection_matrix(records,216.,23.,fov=.8,pixel_size=.04)
        truth=np.zeros((20,20));truth[10,10]=100;truth[12,7]=30
        observed=a@truth.ravel()+3.
        for i,p in enumerate(records):p['observed']=observed[i*12:(i+1)*12]
        fit=reconstruct(records,216.,23.,fov=.8,pixel_size=.04,n_iter=200,smooth_sigma_pix=0.)
        self.assertTrue(np.isfinite(fit['image']).all())
        self.assertTrue(np.all(fit['image']>=0))
        self.assertLess(fit['final_rms'],fit['rms'][0]*.03)


if __name__=='__main__':unittest.main()
