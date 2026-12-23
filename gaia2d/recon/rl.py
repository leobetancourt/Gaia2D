
"""Richardson-Lucy reconstruction and geometric / AL-LSF forward operators."""

import numpy as np
from gaia2d.instrument.epoch_images import (
    sample_centres,
)
from gaia2d.common.helpers import (
    AC_WINDOW_ARCSEC,
    AL_SAMPLE_ARCSEC,
    N_AL,
    local_coordinates,
    sky_vectors,
)
from gaia2d.instrument.psf import (
    RowellLSF,
)
from scipy.sparse import (
    block_diag,
    csr_array,
)
from scipy.sparse.linalg import (
    LinearOperator,
    cg,
)


DEFAULT_RL_ITERATIONS = 50


def build_A(
    east_grid,
    north_grid,
    psi,
    delta_eta,
    n_epochs,
    n_CCD,
    n_AL,
    ac_window_arcsec=None,
    normalize_samples=False,
):
    """
    Build the geometric (no PSF) projection matrix.

    Use build_native_A for native Gaia windows with AL-LSF weighting,
    or build_psf_A for registered collapsed profiles with AL-LSF weighting.
        F is given. it is the flattened array of AL samples measured by each AL profile, for all epochs. (n_epochs, n_CCD, n_AL)
        A is constructed from the AL samples projected onto the image grid. (n_epochs*n_CCD*n_AL, n_img)
    """
    from scipy.sparse import csr_array

    n_scans = len(psi)
    n_img = east_grid.size

    eta_size = delta_eta * n_AL

    # define arrays for sparse matrix construction
    data = []
    rows = []
    cols = []
    for s in range(n_scans):
        eta_grid = east_grid * np.sin(psi[s]) + north_grid * np.cos(psi[s])
        if ac_window_arcsec is not None:
            ac_grid = east_grid * np.cos(psi[s]) - north_grid * np.sin(psi[s])
            in_ac_window = np.abs(ac_grid.ravel()) <= 0.5 * ac_window_arcsec
        else:
            in_ac_window = True
        eta_flat = eta_grid.ravel() # (n_img,)

        sample_index = np.floor((eta_flat + eta_size / 2) / delta_eta).astype(int)
        # define mask for pixels inside the AC window
        in_window = (sample_index >= 0) & (sample_index < n_AL) & in_ac_window
        if not np.any(in_window):
            continue

        sample_index = sample_index[in_window]
        pixel_index = np.flatnonzero(in_window)

        if normalize_samples:
            sample_counts = np.bincount(sample_index, minlength=n_AL)
            weights = 1 / sample_counts[sample_index]
        else:
            weights = np.ones_like(sample_index, dtype=float)

        for c in range(n_CCD):
            rows.extend(((s * n_CCD + c) * n_AL) + sample_index)
            cols.extend(pixel_index)
            data.extend(weights)

    data = np.array(data)
    rows = np.array(rows)
    cols = np.array(cols)

    A = csr_array((data, (rows, cols)), shape=(n_epochs * n_CCD * n_AL, n_img))
    return A


def Richardson_Lucy(F, A, n_side, n_iter=DEFAULT_RL_ITERATIONS, clip_correction=10, smooth_sigma_pix=0.75, eps=1e-12, verbose=True,
                    background=None, final_smooth_sigma_pix=None, tol=None, patience=10, return_info=False):
    """
    Reconstruct a 2D image from Gaia 1D scans using an iterative Richardson-Lucy deconvolution algorithm.
    F is the observed flux (n_epochs*n_CCD*n_AL,)
    A is the matrix that maps the image to the observed flux (n_epochs*n_CCD*n_AL, n_img)
    n_iter is the number of iterations (the maximum number if ``tol`` is set)
    smooth_sigma_pix: Gaussian smoothing [pix] applied after every iteration; None or 0
    turns it off.
    final_smooth_sigma_pix: Gaussian smoothing [pix] applied once to the final image
    (None or 0: none).
    tol: convergence threshold. If set, iterate until the RMS residual |A x + b - F|
    stops decreasing: stop when its mean relative decrease per iteration over the last
    ``patience`` iterations, (rms[k - patience] - rms[k]) / (patience rms[k]), drops
    below ``tol`` (or the RMS increases), or after ``n_iter`` iterations. None: always
    run ``n_iter`` iterations (previous behaviour).
    background: optional known additive background per sample (scalar or array like F),
    for data that still contain it; the forward model is then A x + background
    (standard RL with a known background), so x is the sky without the background.
    Returns the reconstructed image (n_img,), and with ``return_info`` also a dict
    with the number of iterations run, whether it converged, and the RMS history.
    """
    from scipy.ndimage import gaussian_filter

    b = 0. if background is None else np.broadcast_to(np.asarray(background, float), np.shape(F))
    # flat image guess (from the background-subtracted level)
    x = np.ones(A.shape[1]) * max(np.mean(F - b), eps) # (n_img,)

    # coverage normalization
    coverage = A.T @ np.ones_like(F)
    covered = coverage > 0
    x[~covered] = 0

    rms_history = []
    converged = False
    n_done = 0
    for it in range(n_iter):
        # equation (22) in guide
        F_model = A @ x + b
        rms_history.append(float(np.sqrt(np.mean((F_model - F) ** 2))))   # residual of the current x
        if tol is not None and len(rms_history) > patience:
            old, now = rms_history[-1 - patience], rms_history[-1]
            if (old - now) / (patience * max(now, eps)) < tol:
                converged = True
                break
        F_model = np.maximum(F_model, eps)

        ratio = F / F_model
        correction = np.ones_like(x)
        correction[covered] = (A.T @ ratio)[covered] / coverage[covered]

        # clip correction to avoid large updates
        correction = np.clip(correction, 1.0 / clip_correction, clip_correction)
        x *= correction

        # Gaussian smoothing (optional)
        x_img = x.reshape(n_side, n_side)
        if smooth_sigma_pix:
            x_img = gaussian_filter(x_img, sigma=smooth_sigma_pix)

        # ensure non-nonnegative
        x_img = np.clip(x_img, 0, None)

        x = x_img.ravel()
        x[~covered] = 0
        n_done = it + 1

        if it % 25 == 0 and verbose:
            print(f"iter {it:4d}  RMS = {rms_history[-1]:.6g}")

    if verbose and tol is not None:
        print(f"{'converged' if converged else 'stopped at n_iter'} after {n_done} iterations, "
              f"RMS = {rms_history[-1]:.6g}")

    if final_smooth_sigma_pix:
        x = np.clip(gaussian_filter(x.reshape(n_side, n_side), sigma=final_smooth_sigma_pix), 0, None).ravel()
        x[~covered] = 0

    if return_info:
        return x, dict(n_iter=n_done, converged=converged, rms=np.array(rms_history))
    return x


def reconstruct_from_scans(flux, scan_angles, *, fov=1.0, pixel_size=0.025, n_al=N_AL,
                           delta_eta=AL_SAMPLE_ARCSEC, ac_window_arcsec=AC_WINDOW_ARCSEC,
                           n_iter=DEFAULT_RL_ITERATIONS, clip_correction=100., smooth_sigma_pix=0.75,
                           background=None, final_smooth_sigma_pix=None, tol=None, patience=10,
                           return_info=False, method='rl', tv_weight=0.01, rho=1.,
                           weights=None, cg_tol=1e-6, cg_maxiter=200):
    """Richardson-Lucy image (n_side, n_side) in e-/s per pixel from scans of
    shape (n_scans, n_ccd, n_al); same settings as the reconstruction scripts.
    ``background`` (e-/s per sample): known background left in the scans, added to
    the forward model (A x + background) instead of being subtracted.
    ``smooth_sigma_pix`` (per iteration; None/0 = off), ``final_smooth_sigma_pix``
    (once at the end), ``tol``/``patience`` (stop when the residuals stop
    decreasing; ``n_iter`` is then the maximum) and ``return_info`` go to
    ``gaia2d.Richardson_Lucy``.

    method='admm_tv' selects nonnegative, TV-regularized least squares (see
    ADMM_TV). tv_weight, rho, weights and CG settings apply to that solver;
    tol=None uses its default relative tolerance of 1e-4. RL smoothing and
    patience settings apply only to method='rl'; TV uses no Gaussian smoothing.
    Background/weights may be scalars, flat samples, or scan-shaped arrays.
    """


    flux = np.asarray(flux, float)
    if method not in ('rl', 'admm_tv'):
        raise ValueError("method must be 'rl' or 'admm_tv'")
    if (flux.ndim != 3 or flux.shape[2] != n_al or not flux.size
            or np.asarray(scan_angles).shape != (flux.shape[0],)
            or not np.isfinite(scan_angles).all()):
        raise ValueError('flux must have shape (n_scans, n_ccd, n_al), with one angle per scan')
    if (not np.isfinite([fov, pixel_size, delta_eta]).all()
            or min(fov, pixel_size, delta_eta) <= 0
            or not np.isclose(fov/pixel_size, round(fov/pixel_size))):
        raise ValueError('Require positive sizes and an integer number of image pixels')
    def sample_vector(value):
        if value is None:
            return None
        value = np.asarray(value, float)
        return value.ravel() if value.shape == (flux.size,) else np.broadcast_to(value, flux.shape).ravel()
    background = sample_vector(background)
    n_scans, n_ccd, _ = flux.shape
    n_side = int(round(fov / pixel_size))
    centers = np.linspace(-fov / 2, fov / 2, n_side, endpoint=False) + pixel_size / 2
    east_grid, north_grid = np.meshgrid(centers, centers)
    A = build_A(east_grid, north_grid, np.asarray(scan_angles, float), delta_eta, n_scans,
                n_ccd, n_al, ac_window_arcsec=ac_window_arcsec, normalize_samples=False)
    if method == 'admm_tv':
        out = ADMM_TV(flux.ravel(), A, n_side, n_iter=n_iter, tv_weight=tv_weight,
                      rho=rho, weights=sample_vector(weights), background=background,
                      tol=1e-4 if tol is None else tol, cg_tol=cg_tol,
                      cg_maxiter=cg_maxiter, return_info=return_info)
    else:
        if weights is not None:
            raise ValueError('weights are supported only by method=admm_tv')
        out = Richardson_Lucy(flux.ravel(), A, n_side, n_iter=n_iter, clip_correction=clip_correction,
                          smooth_sigma_pix=smooth_sigma_pix, verbose=False, background=background,
                          final_smooth_sigma_pix=final_smooth_sigma_pix, tol=tol, patience=patience,
                          return_info=return_info)
    if return_info:
        x, info = out
        return x.reshape(n_side, n_side), info
    return out.reshape(n_side, n_side)


def build_epoch_A(profiles, fov=1.6, pixel_size=.02, ac_width=2.12):
    """Flux-summing geometric projection for mixed native 1D and 2D measurements.

    Each image-pixel centre contributes once per CCD to its containing sample.
    For 2D data, C-order flattening of (AC, AL) gives row = i_ac*n_al+i_al.
    Native AC dimensions/registration also define the footprint of a collapsed
    control. Legacy 1D data retain the centred ac_width acceptance.
    A entries are one, not 1/(number of image pixels in a measurement). Its row
    sum counts contributing image pixels; A.T@1 is RL's image-pixel coverage.
    This remains a rectangular, peak-registered approximation, without absolute
    sample_pos/shear astrometry or an explicit PSF/LSF convolution.
    """
    if not profiles:
        raise ValueError('No usable profiles. Inspect the selection audit before relaxing cuts.')
    n_side = int(round(fov/pixel_size))
    if n_side < 2 or not np.isclose(n_side*pixel_size, fov):
        raise ValueError('fov must be a positive integer multiple of pixel_size.')
    coords = (np.arange(n_side)+.5)*pixel_size-fov/2
    east, north = np.meshgrid(coords, coords)
    rows, columns, weights = [], [], []
    observed, background = [], []
    offset = 0
    for p in profiles:
        data = np.asarray(p['observed'], dtype=float)
        bg = np.asarray(p['background'], dtype=float)
        if data.ndim not in (1, 2) or bg.shape != data.shape:
            raise ValueError('observed/background must have identical 1D or (AC, AL) shapes.')
        n_al = data.shape[-1]
        angle = np.deg2rad(p['angle'])
        al = east*np.sin(angle)+north*np.cos(angle)
        # Gaia local-plane AC convention (Lindegren & Bastian, Eq. 6).
        # Its sign matters for native AC indices and asymmetric window bounds.
        ac = -east*np.cos(angle)+north*np.sin(angle)
        al_index = np.floor(al.ravel()/p['scale']+p['centre']+.5).astype(int)
        valid = (al_index >= 0) & (al_index < n_al)
        if data.ndim == 2 or 'ac_centre' in p:
            n_ac = data.shape[0] if data.ndim == 2 else p['n_ac']
            if (not np.isfinite(p.get('ac_scale', np.nan)) or p['ac_scale'] <= 0
                    or not np.isfinite(p.get('ac_centre', np.nan))):
                raise ValueError('Native AC footprints require positive ac_scale and finite ac_centre.')
            ac_index = np.floor(ac.ravel()/p['ac_scale']+p['ac_centre']+.5).astype(int)
            valid &= (ac_index >= 0) & (ac_index < n_ac)
        else:   # 1D: AC window centred at Gaia's ac_offset from the source (0 if not given)
            valid &= np.abs(ac.ravel()-p.get('ac_offset', 0.)) <= ac_width/2
        sample = ac_index*n_al+al_index if data.ndim == 2 else al_index
        columns.append(np.flatnonzero(valid))
        rows.append(sample[valid]+offset)
        weights.append(np.full(int(valid.sum()), float(p.get('exposure_ratio', 1.))))
        observed.append(data.ravel(order='C'))
        background.append(bg.ravel(order='C'))
        offset += data.size
    columns, rows = np.concatenate(columns), np.concatenate(rows)
    matrix = csr_array((np.concatenate(weights), (rows, columns)), shape=(offset, n_side**2))
    covered_rows = np.asarray(matrix.sum(axis=1)).ravel() > 0
    if not covered_rows.any():
        raise ValueError('No image pixels project into the selected samples.')
    return (matrix[covered_rows], np.concatenate(observed)[covered_rows],
            np.concatenate(background)[covered_rows], coords, covered_rows)


def reconstruct_epoch(profiles, fov=1.6, pixel_size=.02, n_iter=DEFAULT_RL_ITERATIONS, smooth_sigma_pix=.75,
                *, method='rl', tv_weight=.01, rho=1., tol=1e-4,
                cg_tol=1e-6, cg_maxiter=200):
    """RL or ADMM-TV of explicitly background-subtracted normalized samples.

    Gaia IPD background is supplied by prepare_native_samples by default.
    Signed net samples are retained, following the contrast workflow; the
    solver constrains the reconstructed image to be nonnegative. Do not add
    the background to the forward model again after subtraction.
    method='admm_tv' uses anisotropic TV and least squares, with no Gaussian
    smoothing. tv_weight uses these normalized data units; tune it separately
    from calibrated simulations. The same projector supports native 2D samples.
    """


    if method not in ('rl', 'admm_tv'):
        raise ValueError("method must be 'rl' or 'admm_tv'")

    matrix, raw_observed, subtracted_background, coords, covered_rows = build_epoch_A(profiles, fov, pixel_size)
    observed = raw_observed-subtracted_background
    background = np.zeros_like(observed)
    if method == 'admm_tv':
        image, info = ADMM_TV(observed, matrix, len(coords), n_iter=n_iter,
                              tv_weight=tv_weight, rho=rho, tol=tol,
                              cg_tol=cg_tol, cg_maxiter=cg_maxiter, return_info=True)
    else:
        image, info = Richardson_Lucy(
            observed, matrix, len(coords), n_iter=n_iter, clip_correction=100.,
            smooth_sigma_pix=smooth_sigma_pix, background=background, verbose=False, return_info=True)
    predicted = matrix@image+background
    row_pixel_counts = np.asarray(matrix.sum(axis=1)).ravel()
    full_row_pixel_counts = np.zeros(covered_rows.size, dtype=np.int64)
    full_row_pixel_counts[covered_rows] = row_pixel_counts.astype(np.int64)
    return dict(image=image.reshape(len(coords), len(coords)), coords=coords,
                method=method, **{f'solver_{key}': value for key, value in info.items()},
                observed=observed, predicted=predicted, background=background,
                raw_observed=raw_observed, subtracted_background=subtracted_background,
                background_policy='subtract',
                rms=info['rms'], iterations=info['n_iter'], covered_rows=covered_rows,
                matrix_shape=np.array(matrix.shape), matrix_nnz=matrix.nnz,
                row_pixel_counts=row_pixel_counts, full_row_pixel_counts=full_row_pixel_counts,
                sample_offsets=np.r_[0, np.cumsum([p['observed'].size for p in profiles])],
                sample_shapes=np.array([p['observed'].shape if p['observed'].ndim == 2
                                        else (1, p['observed'].size) for p in profiles]),
                coverage=np.asarray(matrix.T@np.ones(observed.size)).reshape(len(coords), len(coords)))


class NativeProjection(LinearOperator):
    def __init__(self,response,projection,correction):
        self.response=response;self.projection=projection;self.correction=correction
        super().__init__(dtype=np.dtype(float),shape=(response.shape[0],projection.shape[1]))
    def _matvec(self,x):return self.response@(self.projection@x)+self.correction@x
    def _rmatvec(self,y):return self.projection.T@(self.response.T@y)+self.correction.T@y


def build_native_A(records,ra_deg,dec_deg,*,fov=6.,pixel_size=.02,nu_eff=1.42,al_knot_arcsec=.005):
    """Build PSF-informed A from native positions/shear and a digitized AL LSF.

    AC gate per sample is centred at z0+i*vz. Sparse corrections to a midpoint
    gate make this sample-dependent shear exact at the sample centres. Within-
    sample 2D PSF/shear convolution is not supplied by the 1D effective LSF.
    """


    if not records or pixel_size<=0 or al_knot_arcsec<=0:raise ValueError('Invalid records/grid.')
    side=int(round(fov/pixel_size))
    if side<2 or not np.isclose(side*pixel_size,fov):raise ValueError('Invalid field/pixel size.')
    coords=(np.arange(side)+.5)*pixel_size-fov/2
    vectors=sky_vectors(coords,ra_deg,dec_deg)
    local={};models={k:RowellLSF(fov=k) for k in (1,2)}
    rows,cols,values,responses=[],[],[],[]
    drows,dcols,dvalues=[],[],[]
    raw,bg,keeps,source_ids=[],[],[],[]
    knot_offset=sample_offset=0
    for p in records:
        ref=(p['ra0'],p['dec0'])
        if ref not in local:local[ref]=local_coordinates(vectors,*ref)
        a,d=local[ref];theta=np.deg2rad(p['angle'])
        w=a*np.sin(theta)+d*np.cos(theta);z=-a*np.cos(theta)+d*np.sin(theta)
        wc,zc=sample_centres(p);half=p['ac_width']/2
        model=models[p['fov']]
        radius=max(abs(curve['al_pix']).max() for curve in model.curves)*.059
        al_valid=(w>=wc.min()-radius-al_knot_arcsec)&(w<=wc.max()+radius+al_knot_arcsec)
        union=al_valid&(z>=zc.min()-half)&(z<=zc.max()+half)
        if not union.any():raise ValueError('A native window has no sky-grid support.')
        indices=np.flatnonzero(union);wp=w[indices]
        start=np.floor(wp.min()/al_knot_arcsec)*al_knot_arcsec
        n_knots=int(np.ceil((wp.max()-start)/al_knot_arcsec))+2
        knots=start+np.arange(n_knots)*al_knot_arcsec
        u=(wp-start)/al_knot_arcsec;left=np.floor(u).astype(np.int32);frac=u-left
        response=model.evaluate((wc[:,None]-knots[None,:])/.059,nu_eff)*p['exposure']
        midpoint=.5*(zc[0]+zc[-1]);base=np.abs(z[indices]-midpoint)<=half
        for shift,weight in [(0,1-frac),(1,frac)]:
            rows.append(left[base]+shift+knot_offset);cols.append(indices[base].astype(np.int32));values.append(weight[base])
        # Match each native sample's own sheared AC centre, not the midpoint.
        for i in range(len(wc)):
            inside=np.abs(z[indices]-zc[i])<=half
            changed=np.flatnonzero(inside!=base)
            if changed.size:
                weights=response[i,left[changed]]*(1-frac[changed])+response[i,left[changed]+1]*frac[changed]
                weights*=np.where(inside[changed],1.,-1.)
                drows.append(np.full(changed.size,sample_offset+i,dtype=np.int32))
                dcols.append(indices[changed].astype(np.int32));dvalues.append(weights)
        responses.append(csr_array(response));raw.append(p['observed']);bg.append(p['background']);keeps.append(p['keep'])
        source_ids.extend([p['source_id']]*len(wc))
        knot_offset+=n_knots;sample_offset+=len(wc)
    projection=csr_array((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(knot_offset,side*side))
    projection.eliminate_zeros()
    response=csr_array(block_diag(responses,format='csr'));response.eliminate_zeros()
    correction=(csr_array((np.concatenate(dvalues),(np.concatenate(drows),np.concatenate(dcols))),shape=(sample_offset,side*side))
                if dvalues else csr_array((sample_offset,side*side)))
    full=NativeProjection(response,projection,correction)
    keep=np.concatenate(keeps)&(full@np.ones(side*side)>1e-10)
    operator=NativeProjection(response[keep],projection,correction[keep])
    return operator,np.concatenate(raw)[keep],np.concatenate(bg)[keep],coords,keep,np.asarray(source_ids,dtype=np.int64)[keep]


def reconstruct_native(records,ra_deg,dec_deg,*,fov=6.,pixel_size=.02,n_iter=DEFAULT_RL_ITERATIONS,smooth_sigma_pix=.75,nu_eff=1.42,al_knot_arcsec=.005):


    op,raw,bg,coords,keep,sources=build_native_A(records,ra_deg,dec_deg,fov=fov,pixel_size=pixel_size,nu_eff=nu_eff,al_knot_arcsec=al_knot_arcsec)
    image,info=Richardson_Lucy(raw,op,len(coords),n_iter=n_iter,smooth_sigma_pix=smooth_sigma_pix,
        clip_correction=100.,background=bg,verbose=False,return_info=True)
    prediction=op@image+bg
    coverage=np.maximum(op.T@np.ones(raw.size),0.).reshape(len(coords),len(coords))
    return dict(image=image.reshape(len(coords),len(coords)),coords=coords,coverage=coverage,
        observed=raw,predicted=prediction,background=bg,source_ids=sources,
        rms=info['rms'],iterations=info['n_iter'],final_rms=float(np.sqrt(np.mean((prediction-raw)**2))),
        covered_rows=keep,matrix_shape=np.array(op.shape),
        factor_nnz=np.array([op.response.nnz,op.projection.nnz,op.correction.nnz]),
        method='joint_native_rowell_rl',nu_eff=nu_eff,al_knot_arcsec=al_knot_arcsec,
        background_policy='known additive Gaia IPD background; no per-CCD flux normalization')


class FactoredALProjection(LinearOperator):
    def __init__(self, response, projection):
        self.response = response
        self.projection = projection
        super().__init__(dtype=np.dtype(float), shape=(response.shape[0], projection.shape[1]))

    def _matvec(self, x):
        return self.response @ (self.projection @ x)

    def _rmatvec(self, y):
        return self.projection.T @ (self.response.T @ y)


def build_psf_A(profiles, fov=1.6, pixel_size=.02, *, lsf=None,
                        nu_eff=1.42, al_knot_arcsec=.005, ac_width=2.12, response_fn=None):
    """Return A, raw counts, background, image coordinates and supported rows.

    Only collapsed 1D profiles are supported. LSF distances use the template's
    native 0.059 arcsec scale, while sample centres retain their measured scale.
    Two-knot linear interpolation approximates the continuous response; decrease
    al_knot_arcsec to verify convergence. Templates are zero outside saved support.
    """
    if not profiles or not np.isfinite(al_knot_arcsec) or al_knot_arcsec <= 0:
        raise ValueError('Provide profiles and a positive finite AL knot spacing.')
    n = int(round(fov/pixel_size))
    if n < 2 or not np.isclose(n*pixel_size, fov):
        raise ValueError('fov must be a positive integer multiple of pixel_size.')
    lsf = RowellLSF(fov=1) if lsf is None else lsf
    lsf.evaluate(np.array([0.]), nu_eff)  # Validate colour before constructing factors.
    coords = (np.arange(n)+.5)*pixel_size-fov/2
    east, north = np.meshgrid(coords, coords)
    east, north = east.ravel(), north.ravel()
    rows, cols, values, responses, observed, backgrounds = [], [], [], [], [], []
    knot_offset = 0
    for p in profiles:
        data, bg = np.asarray(p['observed'], float), np.asarray(p['background'], float)
        if data.ndim != 1 or data.shape != bg.shape or not data.size:
            raise ValueError('PSF projection requires collapsed 1D observed/background profiles.')
        if not np.isfinite(data).all() or not np.isfinite(bg).all():
            raise ValueError('Nonfinite measurements.')
        if not np.isfinite([p['angle'],p['scale'],p['centre']]).all() or p['scale'] <= 0:
            raise ValueError('Invalid AL geometry.')
        angle = np.deg2rad(p['angle'])
        al = east*np.sin(angle)+north*np.cos(angle)
        ac = -east*np.cos(angle)+north*np.sin(angle)
        if 'ac_centre' in p:
            if p['ac_scale'] <= 0 or p['n_ac'] < 1:
                raise ValueError('Invalid AC geometry.')
            lower = (-p['ac_centre']-.5)*p['ac_scale']
            upper = (p['n_ac']-p['ac_centre']-.5)*p['ac_scale']
            valid = (ac >= lower) & (ac < upper)
        else:   # AC window centred at Gaia's ac_offset from the source (0 if not given)
            valid = np.abs(ac-p.get('ac_offset', 0.)) <= ac_width/2
        pixel_indices = np.flatnonzero(valid)
        if not pixel_indices.size:
            raise ValueError('Profile AC footprint has no image-grid support.')
        start = np.floor(al[valid].min()/al_knot_arcsec)*al_knot_arcsec
        n_knots = int(np.ceil((al[valid].max()-start)/al_knot_arcsec))+2
        knots = start+np.arange(n_knots)*al_knot_arcsec
        index = (al[valid]-start)/al_knot_arcsec
        left = np.floor(index).astype(np.int32)
        fraction = index-left
        for shift, weight in [(0,1-fraction),(1,fraction)]:
            rows.append(left+shift+knot_offset)
            cols.append(pixel_indices.astype(np.int32))
            values.append(weight)
        centres = (np.arange(data.size)-p['centre'])*p['scale']
        if response_fn is None:
            response = lsf.evaluate((centres[:,None]-knots[None,:])/.059,nu_eff)
        else:  # per-window empirical LSF: sample-minus-source offset in mas
            response = response_fn(p, (centres[:,None]-knots[None,:])*1000.)
        response = response*float(p.get('exposure_ratio', 1.))   # gated windows: shorter exposure
        if not np.isfinite(response).all() or np.any(response < 0):
            raise ValueError('Effective LSF must have finite nonnegative responses.')
        responses.append(csr_array(response))
        observed.append(data);backgrounds.append(bg)
        knot_offset += n_knots
    projection = csr_array((np.concatenate(values), (np.concatenate(rows),np.concatenate(cols))),
                            shape=(knot_offset,n*n))
    projection.eliminate_zeros()
    response = csr_array(block_diag(responses,format='csr'))
    response.eliminate_zeros()
    full_operator = FactoredALProjection(response,projection)
    covered_rows = (full_operator @ np.ones(n*n)) > 0
    if not covered_rows.any():
        raise ValueError('No LSF-weighted sample support.')
    operator = FactoredALProjection(response[covered_rows],projection)
    return operator, np.concatenate(observed)[covered_rows], np.concatenate(backgrounds)[covered_rows], coords, covered_rows


def reconstruct_psf(profiles, fov=1.6, pixel_size=.02, n_iter=DEFAULT_RL_ITERATIONS, smooth_sigma_pix=.75,
                *, lsf=None, nu_eff=1.42, al_knot_arcsec=.005, support=None, response_fn=None):
    """Use the shared RL solver with the LSF-weighted forward/adjoint operators.

    Retains the existing signed background-subtracted, normalized CCD inputs and
    clipped-correction RL policy; this is not a calibrated Poisson likelihood.
    """


    operator, raw, subtracted, coords, covered_rows = build_psf_A(
        profiles,fov,pixel_size,lsf=lsf,nu_eff=nu_eff,al_knot_arcsec=al_knot_arcsec,response_fn=response_fn)
    if support is not None:
        # Image pixels outside the support are fixed to zero. With small windows, pixels
        # outside every window are seen only through the LSF wings; left free, RL piles
        # flux there (it barely changes the model), so restrict them explicitly.
        from scipy.sparse import diags
        support = np.asarray(support, bool).ravel()
        if support.size != operator.shape[1]:
            raise ValueError('support must have one entry per image pixel.')
        operator = FactoredALProjection(operator.response, csr_array(operator.projection @ diags(support.astype(float))))
    observed = raw-subtracted
    image, info = Richardson_Lucy(observed,operator,len(coords),n_iter=n_iter,
        smooth_sigma_pix=smooth_sigma_pix,clip_correction=100.,background=0.,verbose=False,return_info=True)
    predicted = operator @ image
    return dict(image=image.reshape(len(coords),len(coords)),coords=coords,
        method='rl_rowell_lsf',observed=observed,predicted=predicted,
        raw_observed=raw,subtracted_background=subtracted,background=np.zeros_like(observed),
        background_policy='subtract',rms=info['rms'],iterations=info['n_iter'],
        final_rms=float(np.sqrt(np.mean((predicted-observed)**2))),
        covered_rows=covered_rows,matrix_shape=np.array(operator.shape),
        factor_nnz=np.array([operator.response.nnz,operator.projection.nnz]),
        row_response_sums=operator@np.ones(image.size),
        coverage=(operator.T@np.ones(observed.size)).reshape(len(coords),len(coords)),
        sample_offsets=np.r_[0,np.cumsum([p['observed'].size for p in profiles])],
        nu_eff=nu_eff,al_knot_arcsec=al_knot_arcsec,
        support=None if support is None else support.reshape(len(coords),len(coords)))


def _gradient(x):
    """Forward pixel differences, with zero derivative on the outer edge."""
    g = np.zeros((2,) + x.shape)
    g[0, :-1, :] = np.diff(x, axis=0)
    g[1, :, :-1] = np.diff(x, axis=1)
    return g


def _gradient_adjoint(g):
    x = np.zeros(g.shape[1:])
    x[:-1, :] -= g[0, :-1, :]
    x[1:, :] += g[0, :-1, :]
    x[:, :-1] -= g[1, :, :-1]
    x[:, 1:] += g[1, :, :-1]
    return x


def ADMM_TV(F, A, n_side, n_iter=200, *, tv_weight=0.01, rho=1.,
            background=None, weights=None, tol=1e-4, atol=1e-6,
            cg_tol=1e-6, cg_maxiter=200, verbose=False, return_info=False,
            weighted_normal_diag=None):
    """Minimize .5*sum(w*(A@x+b-F)**2) + tv_weight*sum(abs(D@x)), x>=0.

    A is a finite dense/sparse matrix or real LinearOperator, F a flat sample vector; output is flat
    flux per image pixel, like Richardson_Lucy. Signed samples are allowed.
    LinearOperator inputs require weighted_normal_diag: the exact diagonal of
    A.T W A, used for preconditioning and identifying unobserved pixels.
    D contains unscaled forward differences in both image axes (anisotropic
    TV), with no wraparound or penalty outside the image. Unobserved pixels
    are fixed to zero. weights are optional nonnegative inverse variances.
    The data term is a SUM: repeated CCDs, flux units and pixel size affect
    the appropriate tv_weight. No smoothing or flux renormalization is used.

    Split variables u=D@x and z=x give two proximal updates: soft thresholding
    and nonnegative projection. The x update uses matrix-free preconditioned
    CG on A.T W A + rho*(D.T D + I); A.T W (F-b) is cached. rho controls
    convergence, not regularization strength. Stopping requires both ADMM
    primal and dual residuals to meet absolute/relative tolerances and the
    latest CG solve to succeed. n_iter is a hard cap, not a convergence claim.
    The returned image is z (feasible even at that cap); diagnostics describe
    this returned image. Set return_info for objectives, RMS, residuals,
    thresholds and CG status (positive means the inner iteration cap was hit).
    """
    if not isinstance(n_side, (int, np.integer)) or n_side < 1:
        raise ValueError('n_side must be a positive integer')
    for name, value in [('n_iter', n_iter), ('cg_maxiter', cg_maxiter)]:
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    for name, value, positive in [('tv_weight', tv_weight, False), ('rho', rho, True),
                                  ('tol', tol, False), ('atol', atol, False),
                                  ('cg_tol', cg_tol, True)]:
        if not np.isfinite(value) or (value <= 0 if positive else value < 0):
            raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')
    factored = isinstance(A, LinearOperator)
    if factored:
        if weighted_normal_diag is None:
            raise ValueError('LinearOperator requires weighted_normal_diag = diag(A.T W A)')
        if A.dtype is None or np.dtype(A.dtype).kind != 'f':
            raise ValueError('LinearOperator must have a real floating dtype')
    else:
        if weighted_normal_diag is not None:
            raise ValueError('weighted_normal_diag is only used with LinearOperator inputs')
        A = csr_array(A, dtype=float, copy=True)
        A.sum_duplicates()
        A.eliminate_zeros()
    F = np.asarray(F, dtype=float)
    if F.ndim != 1 or not F.size or A.shape != (F.size, n_side**2):
        raise ValueError('A must have shape (len(F), n_side**2), with nonempty flat F')
    if not np.isfinite(F).all() or (not factored and not np.isfinite(A.data).all()):
        raise ValueError('F and A must be finite')
    b = np.broadcast_to(np.asarray(0. if background is None else background, float), F.shape)
    w = np.broadcast_to(np.asarray(1. if weights is None else weights, float), F.shape)
    if not np.isfinite(b).all() or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError('background must be finite and weights finite and nonnegative')
    normal_diag = (np.asarray(weighted_normal_diag, dtype=float) if factored
                   else np.asarray(A.power(2).T @ w).ravel())
    if (normal_diag.shape != (n_side**2,) or not np.isfinite(normal_diag).all()
            or np.any(normal_diag < 0)):
        raise ValueError('weighted_normal_diag must be finite, nonnegative, and one value per pixel')
    covered = normal_diag > 0
    if not covered.any():
        raise ValueError('No pixels have positive weighted coverage')
    shape = (n_side, n_side)
    degree = np.zeros(shape)
    degree[:-1, :] += 1
    degree[1:, :] += 1
    degree[:, :-1] += 1
    degree[:, 1:] += 1
    diagonal = normal_diag + rho*(degree.ravel()+1)
    def grad(x):
        return _gradient(x.reshape(shape))
    def adj(g):
        return _gradient_adjoint(g).ravel()
    def normal(x):
        return A.T @ (w*(A @ x)) + rho*(adj(grad(x))+x)
    operator = LinearOperator((A.shape[1],)*2, matvec=normal, dtype=float)
    preconditioner = LinearOperator(operator.shape, matvec=lambda x: x/diagonal, dtype=float)
    rhs_data = A.T @ (w*(F-b))
    x = np.zeros(A.shape[1])
    z = x.copy()
    u = grad(x)
    d = np.zeros_like(u)
    e = np.zeros_like(x)
    history = {key: [] for key in ('rms', 'objective', 'primal_residual', 'dual_residual',
                                  'primal_threshold', 'dual_threshold', 'cg_status')}
    def record_image():
        residual = A @ z + b-F
        history['rms'].append(float(np.sqrt(np.mean(residual**2))))
        history['objective'].append(float(.5*np.dot(w, residual**2) + tv_weight*np.abs(grad(z)).sum()))
    record_image()
    converged = False
    for iteration in range(n_iter):
        rhs = rhs_data + rho*(adj(u-d)+z-e)
        x, status = cg(operator, rhs, x0=x, M=preconditioner,
                       rtol=cg_tol, atol=0., maxiter=cg_maxiter)
        if status < 0 or not np.isfinite(x).all():
            raise RuntimeError('ADMM conjugate-gradient solve failed')
        gx = grad(x)
        old_u, old_z = u, z
        v = gx+d
        u = np.sign(v)*np.maximum(np.abs(v)-tv_weight/rho, 0.)
        z = np.maximum(x+e, 0.)
        z[~covered] = 0.
        d += gx-u
        e += x-z
        primal = float(np.sqrt(np.sum((gx-u)**2)+np.sum((x-z)**2)))
        dual = float(rho*np.linalg.norm(adj(u-old_u)+z-old_z))
        primal_threshold = float(np.sqrt(u.size+z.size)*atol + tol*max(
            np.sqrt(np.sum(gx**2)+np.sum(x**2)), np.sqrt(np.sum(u**2)+np.sum(z**2))))
        dual_threshold = float(np.sqrt(x.size)*atol + tol*rho*np.linalg.norm(adj(d)+e))
        for key, value in [('primal_residual', primal), ('dual_residual', dual),
                           ('primal_threshold', primal_threshold), ('dual_threshold', dual_threshold),
                           ('cg_status', status)]:
            history[key].append(value)
        record_image()
        if verbose and iteration % 25 == 0:
            print(f'ADMM iter {iteration+1:4d}  objective={history["objective"][-1]:.6g} '
                  f'primal={primal:.3g} dual={dual:.3g}')
        if status == 0 and primal <= primal_threshold and dual <= dual_threshold:
            converged = True
            break
    info = {key: np.asarray(value) for key, value in history.items()}
    info.update(n_iter=iteration+1, converged=converged,
                method='admm_tv', tv_weight=tv_weight, rho=rho)
    return (z, info) if return_info else z


# Native 1D samples with a full 2D effective detector PSF.
from pathlib import Path
import hashlib
import json
from gaia2d.common import helpers as helpers_module
from gaia2d.instrument import epoch_images as epoch_images_module, psf as psf_module
from gaia2d.instrument.psf import MeanPSF2D

def _record_signature(records):
    digest=hashlib.sha256()
    keys=['source_id','transit_id','af','ra0','dec0','w0','z0','dw','dz','cw','vz','angle','exposure','fov','ac_width']
    for p in records:
        digest.update(json.dumps({k:p[k] for k in keys},sort_keys=True).encode())
        digest.update(json.dumps({k:p.get(k) for k in ('n_al','ac_bin_pixels')},sort_keys=True).encode())
        for k in ['observed','background','keep']:digest.update(np.asarray(p[k]).tobytes())
    return digest.hexdigest()

def build_native_psf2d_A(records,ra_deg,dec_deg,*,fov=6.,pixel_size=.02,cache_dir=None):
    """Build A using both AL and AC offsets for each image pixel/sample pair.

    A[(e,c,j), i] = exposure * sum_k P_FoV(u_j_i, v_j_i + k - 5.5),
    k=0..11, where u/v are sample-minus-source detector-pixel offsets.
    Resolved 2D windows use a single physical-pixel response at each native
    AL/AC sample centre (ac_bin_pixels=1), preserving both shear terms.
    P is already an effective physical-pixel response; do not convolve it with
    another pixel aperture. Native per-sample positions include AC shear.
    No hard AC cutoff or per-window flux normalization is used.
    """
    if not records or pixel_size<=0:raise ValueError('Invalid records/grid.')
    n=int(round(fov/pixel_size))
    if n<2 or not np.isclose(n*pixel_size,fov):raise ValueError('Invalid field/pixel size.')
    coords=(np.arange(n)+.5)*pixel_size-fov/2
    models={k:MeanPSF2D(k) for k in (1,2)}
    raw=np.concatenate([p['observed'][p['keep']] for p in records])
    bg=np.concatenate([p['background'][p['keep']] for p in records])
    source_ids=np.concatenate([np.full(p['keep'].sum(),p['source_id'],dtype=np.int64) for p in records])
    config=dict(records_sha256=_record_signature(records),ra_deg=ra_deg,dec_deg=dec_deg,
        fov=fov,pixel_size=pixel_size,model='Rowell Fig4 G0, 12 AC-pixel ePSF sum',
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        psf_implementation_sha256=hashlib.sha256(Path(psf_module.__file__).read_bytes()).hexdigest(),
        geometry_sha256=hashlib.sha256(Path(helpers_module.__file__).read_bytes()).hexdigest(),
        samples_sha256=hashlib.sha256(Path(epoch_images_module.__file__).read_bytes()).hexdigest(),
        psf_sha256={str(k):hashlib.sha256(v.path.read_bytes()).hexdigest() for k,v in models.items()})
    folder=Path(cache_dir) if cache_dir else None
    if folder:
        folder.mkdir(parents=True,exist_ok=True);meta_path=folder/'operator.json'
        if meta_path.exists():
            saved=json.loads(meta_path.read_text())
            if saved.get('config')==config:
                data=np.load(folder/'data.npy',mmap_mode='r')
                indices=np.load(folder/'indices.npy',mmap_mode='r')
                indptr=np.load(folder/'indptr.npy',mmap_mode='r')
                matrix=csr_array((data,indices,indptr),shape=(raw.size,n*n),copy=False)
                return matrix,raw,bg,coords,source_ids
    vectors=sky_vectors(coords,ra_deg,dec_deg);local={}
    for p in records:
        ref=(p['ra0'],p['dec0'])
        if ref not in local:local[ref]=local_coordinates(vectors,*ref)
    def window(p):
        a,d=local[(p['ra0'],p['dec0'])];theta=np.deg2rad(p['angle'])
        return a*np.sin(theta)+d*np.cos(theta),-a*np.cos(theta)+d*np.sin(theta)
    def row_columns(p,w,z,wc,zc,i):
        model=models[p['fov']];bins=p.get('ac_bin_pixels',12);ac_scale=p['ac_width']/bins
        ac_support=model.ac if bins==1 else model.bin_ac
        return np.flatnonzero((w>=wc[i]-model.al[-1]*p['dw'])&(w<=wc[i]-model.al[0]*p['dw'])
            &(z>=zc[i]-ac_support[-1]*ac_scale)&(z<=zc[i]-ac_support[0]*ac_scale))
    counts=[]
    for p in records:
        w,z=window(p);wc,zc=sample_centres(p)
        for i in np.flatnonzero(p['keep']):counts.append(row_columns(p,w,z,wc,zc,i).size)
    counts=np.asarray(counts,dtype=np.int64)
    if np.any(counts==0):raise ValueError('A native sample has no 2D-PSF sky support.')
    total=int(counts.sum())
    if total>=np.iinfo(np.int32).max:raise ValueError('Matrix exceeds this trial\'s int32 index limit.')
    pointers=np.r_[0,np.cumsum(counts)].astype(np.int32)
    if folder:
        data=np.lib.format.open_memmap(folder/'data.npy',mode='w+',dtype=np.float64,shape=(total,))
        indices=np.lib.format.open_memmap(folder/'indices.npy',mode='w+',dtype=np.int32,shape=(total,))
        indptr=np.lib.format.open_memmap(folder/'indptr.npy',mode='w+',dtype=np.int32,shape=pointers.shape)
        indptr[:]=pointers
    else:
        data=np.empty(total,float);indices=np.empty(total,np.int32);indptr=pointers
    print(f'Building positive 2D-ePSF matrix: {raw.size:,} x {n*n:,}, {total:,} stored entries '
          f'({total*12/1024**3:.2f} GiB, disk-backed when cache_dir is set).',flush=True)
    row=0
    for j,p in enumerate(records):
        w,z=window(p);wc,zc=sample_centres(p);model=models[p['fov']]
        bins=p.get('ac_bin_pixels',12);ac_scale=p['ac_width']/bins
        for i in np.flatnonzero(p['keep']):
            cols=row_columns(p,w,z,wc,zc,i)
            delta_al_pix=(wc[i]-w[cols])/p['dw']
            delta_ac_pix=(zc[i]-z[cols])/ac_scale
            # Binned 1D rows sum 12 physical-pixel responses; resolved 2D
            # rows use the response of a single physical pixel.
            response=p['exposure']*(model.pixel_response(delta_al_pix,delta_ac_pix) if bins==1
                                   else model.binned_response(delta_al_pix,delta_ac_pix))
            start,stop=pointers[row:row+2];indices[start:stop]=cols;data[start:stop]=response;row+=1
        if (j+1)%200==0:print(f'2D-ePSF windows built: {j+1}/{len(records)}',flush=True)
    if not np.isfinite(data).all() or np.any(data<0):raise ValueError('Invalid 2D response weights.')
    if folder:
        data.flush();indices.flush();indptr.flush()
        meta_path.write_text(json.dumps(dict(config=config,shape=[int(raw.size),n*n],nnz=total),indent=2)+'\n')
    matrix=csr_array((data,indices,indptr),shape=(raw.size,n*n),copy=False)
    return matrix,raw,bg,coords,source_ids

def reconstruct_native_psf2d(records,ra_deg,dec_deg,*,fov=6.,pixel_size=.02,n_iter=DEFAULT_RL_ITERATIONS,smooth_sigma_pix=.75,cache_dir=None):
    a,raw,bg,coords,sources=build_native_psf2d_A(records,ra_deg,dec_deg,fov=fov,pixel_size=pixel_size,cache_dir=cache_dir)
    image,info=Richardson_Lucy(raw,a,len(coords),n_iter=n_iter,smooth_sigma_pix=smooth_sigma_pix,
        clip_correction=100.,background=bg,verbose=True,return_info=True)
    prediction=a@image+bg
    return dict(image=image.reshape(len(coords),len(coords)),coords=coords,
        coverage=np.asarray(a.T@np.ones(raw.size)).reshape(len(coords),len(coords)),
        observed=raw,predicted=prediction,background=bg,source_ids=sources,
        rms=info['rms'],iterations=info['n_iter'],final_rms=float(np.sqrt(np.mean((prediction-raw)**2))),
        matrix_shape=np.array(a.shape),matrix_nnz=a.nnz,method='joint_native_rowell_fig4_2d_mean_rl',
        psf_components='G0 mean only, per FoV; no observation-specific bases or colour weights',
        ac_binning='1D: sum 12 physical-pixel ePSF evaluations; 2D: single physical pixel; no extra convolution',
        background_policy='known additive Gaia IPD background; no per-CCD flux normalization')


def build_native_geometric_A(records, ra_deg, dec_deg, *, fov=6., pixel_size=.02):
    """Native sample rectangles without a PSF, using the same raw data as 2D RL.

    A[(e,c,j),i] is the exposure if the sky-pixel centre lies inside sample j,
    otherwise zero. Native reference positions, scan angles, spacing and AC
    shear are retained. Already deduplicated keep masks preserve sample order.
    """
    if not records or min(fov,pixel_size)<=0:raise ValueError('Invalid records/grid.')
    side=int(round(fov/pixel_size))
    if side<2 or not np.isclose(side*pixel_size,fov):raise ValueError('Invalid field/pixel size.')
    coords=(np.arange(side)+.5)*pixel_size-fov/2
    vectors=sky_vectors(coords,ra_deg,dec_deg);local={}
    rows,cols,data=[],[],[];raw=[];bg=[];source_ids=[];offset=0
    for p in records:
        ref=(p['ra0'],p['dec0'])
        if ref not in local:local[ref]=local_coordinates(vectors,*ref)
        east,north=local[ref];theta=np.deg2rad(p['angle'])
        w=east*np.sin(theta)+north*np.cos(theta)
        z=-east*np.cos(theta)+north*np.sin(theta)
        wc,zc=sample_centres(p)
        if p['dw']<=0 or p['exposure']<=0 or p['ac_width']<=0:raise ValueError('Invalid sample geometry/exposure.')
        sample=np.floor((w-wc[0])/p['dw']+.5).astype(np.int64)
        supported=np.flatnonzero((sample>=0)&(sample<len(wc)))
        j=sample[supported]
        supported=supported[p['keep'][j]&(np.abs(z[supported]-zc[j])<=p['ac_width']/2)]
        rowmap=np.cumsum(p['keep'])-1
        rows.append(offset+rowmap[sample[supported]])
        cols.append(supported)
        data.append(np.full(len(supported),p['exposure']))
        raw.append(p['observed'][p['keep']]);bg.append(p['background'][p['keep']])
        source_ids.append(np.full(p['keep'].sum(),p['source_id'],dtype=np.int64))
        offset+=int(p['keep'].sum())
    matrix=csr_array((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(offset,side*side))
    if np.any(np.diff(matrix.indptr)==0):
        raise ValueError('A retained geometric sample has no sky pixels; enlarge/refine the common grid.')
    return matrix,np.concatenate(raw),np.concatenate(bg),coords,np.concatenate(source_ids)


def reconstruct_native_geometric(records, ra_deg, dec_deg, *, fov=6., pixel_size=.02,
                                 n_iter=DEFAULT_RL_ITERATIONS, smooth_sigma_pix=.75):
    """Joint native-position RL without PSF weighting or peak registration."""
    a,raw,bg,coords,sources=build_native_geometric_A(records,ra_deg,dec_deg,fov=fov,pixel_size=pixel_size)
    image,info=Richardson_Lucy(raw,a,len(coords),n_iter=n_iter,smooth_sigma_pix=smooth_sigma_pix,
        clip_correction=100.,background=bg,verbose=False,return_info=True)
    prediction=a@image+bg
    return dict(image=image.reshape(len(coords),len(coords)),coords=coords,
        coverage=np.asarray(a.T@np.ones(raw.size)).reshape(len(coords),len(coords)),
        observed=raw,predicted=prediction,background=bg,source_ids=sources,
        rms=info['rms'],iterations=info['n_iter'],final_rms=float(np.sqrt(np.mean((prediction-raw)**2))),
        matrix_shape=np.array(a.shape),matrix_nnz=a.nnz,method='joint_native_geometric_rl',
        background_policy='known additive Gaia IPD background; no per-CCD flux normalization')


# ---------------------------------------------------------------------------
# Transit stacking: one measurement vector per transit instead of per CCD.
# Within a transit the AF2-AF9 CCDs share the scan angle (spread ~0.001 deg) and
# AL pixel scale, but each window sits at its own sub-sample phase. Summing
# sample i over the CCDs of a transit, and summing the matching rows of the
# forward model, is an exact linear combination of the original measurements:
# it keeps every CCD's own registration in the model but discards the
# CCD-to-CCD differences (dithering) as separate constraints. Rows drop by the
# number of CCDs per transit (~8).
# ---------------------------------------------------------------------------

def _transit_groups(profiles):
    """Group profile indices by (transit_id, number of samples), in first-seen order."""
    groups = {}
    for k, p in enumerate(profiles):
        # Collapsed native-2D windows carry their own asymmetric AC bounds, so they
        # are not merged with other CCDs (they stay as single-CCD groups).
        key = (('native', k) if 'ac_centre' in p
               else (int(p['transit_id']), int(np.asarray(p['observed']).size)))
        groups.setdefault(key, []).append(k)
    return list(groups.values())


def _stacking_matrix(profiles, covered_rows):
    """Sparse S with S @ (per-CCD covered samples) = per-transit summed samples."""
    sizes = [np.asarray(p['observed']).size for p in profiles]
    starts = np.r_[0, np.cumsum(sizes)]
    target = np.empty(starts[-1], dtype=np.int64)
    n_out = 0
    for group in _transit_groups(profiles):
        size = sizes[group[0]]
        for k in group:
            target[starts[k]:starts[k+1]] = n_out+np.arange(size)
        n_out += size
    target = target[covered_rows]
    used, target = np.unique(target, return_inverse=True)
    return csr_array((np.ones(target.size), (target, np.arange(target.size))), shape=(used.size, target.size))


def reconstruct_epoch_stacked(profiles, fov=1.6, pixel_size=.02, n_iter=DEFAULT_RL_ITERATIONS,
                              smooth_sigma_pix=.75):
    """Geometric RL (as reconstruct_epoch, method='rl') on transit-summed measurements."""
    matrix, raw, background, coords, covered_rows = build_epoch_A(profiles, fov, pixel_size)
    S = _stacking_matrix(profiles, covered_rows)
    A = csr_array(S @ matrix)
    observed = S @ (raw-background)
    image, info = Richardson_Lucy(observed, A, len(coords), n_iter=n_iter, clip_correction=100.,
                                  smooth_sigma_pix=smooth_sigma_pix, background=np.zeros_like(observed),
                                  verbose=False, return_info=True)
    side = len(coords)
    return dict(image=image.reshape(side, side), coords=coords, method='rl_stacked',
                rms=info['rms'], iterations=info['n_iter'], observed=observed, predicted=A@image,
                matrix_shape=np.array(A.shape), matrix_nnz=A.nnz, n_ccd_rows=int(matrix.shape[0]),
                coverage=np.asarray(A.T@np.ones(A.shape[0])).reshape(side, side))


def build_psf_A_stacked(profiles, fov=1.6, pixel_size=.02, *, lsf=None, nu_eff=1.42,
                        al_knot_arcsec=.005, ac_width=2.12, response_fn=None):
    """PSF-aware (Rowell AL LSF) operator with one shared AL knot grid per transit.

    The image-to-knot projection is built once per transit (using the transit's
    mean scan angle) instead of once per CCD, so its size, which sets the RL cost,
    drops by the number of CCDs per transit. The LSF response of the summed
    measurement is the sum of the CCDs' responses, each at its own sample centres.
    Collapsed native-2D windows (with 'ac_centre') keep their own AC bounds and
    are not merged with other CCDs.
    """
    if not profiles or not np.isfinite(al_knot_arcsec) or al_knot_arcsec <= 0:
        raise ValueError('Provide profiles and a positive finite AL knot spacing.')
    n = int(round(fov/pixel_size))
    if n < 2 or not np.isclose(n*pixel_size, fov):
        raise ValueError('fov must be a positive integer multiple of pixel_size.')
    lsf = RowellLSF(fov=1) if lsf is None else lsf
    lsf.evaluate(np.array([0.]), nu_eff)
    coords = (np.arange(n)+.5)*pixel_size-fov/2
    east, north = np.meshgrid(coords, coords)
    east, north = east.ravel(), north.ravel()
    rows, cols, values, responses, observed, backgrounds = [], [], [], [], [], []
    knot_offset = 0
    for group in _transit_groups(profiles):
        ps = [profiles[k] for k in group]
        for p in ps:
            if np.asarray(p['observed']).ndim != 1:
                raise ValueError('Stacked PSF projection requires collapsed 1D profiles.')
        angles = np.array([p['angle'] for p in ps], float)
        if np.ptp(angles) > .05:
            raise ValueError('CCDs of one transit disagree in scan angle by more than 0.05 deg.')
        angle = np.deg2rad(np.mean(angles))
        al = east*np.sin(angle)+north*np.cos(angle)
        ac = -east*np.cos(angle)+north*np.sin(angle)
        if 'ac_centre' in ps[0]:  # single collapsed native-2D window: its own AC bounds
            q = ps[0]
            if q['ac_scale'] <= 0 or q['n_ac'] < 1:
                raise ValueError('Invalid AC geometry.')
            lower = (-q['ac_centre']-.5)*q['ac_scale']
            upper = (q['n_ac']-q['ac_centre']-.5)*q['ac_scale']
            cover = ((ac >= lower) & (ac < upper)).astype(float)
        else:
            # The CCDs of one transit sit at different AC positions (Gaia's ac_offset; median
            # spread ~0.2"), so a pixel is weighted by the fraction of the transit's CCD windows
            # that cover it in AC. Exact when all windows coincide (e.g. no ac_offset given).
            cover = np.mean([np.abs(ac-p.get('ac_offset', 0.)) <= ac_width/2 for p in ps], axis=0)
        valid = cover > 0
        pixel_indices = np.flatnonzero(valid)
        if not pixel_indices.size:
            continue
        start = np.floor(al[valid].min()/al_knot_arcsec)*al_knot_arcsec
        n_knots = int(np.ceil((al[valid].max()-start)/al_knot_arcsec))+2
        knots = start+np.arange(n_knots)*al_knot_arcsec
        index = (al[valid]-start)/al_knot_arcsec
        left = np.floor(index).astype(np.int32)
        fraction = index-left
        for shift, weight in [(0, 1-fraction), (1, fraction)]:
            rows.append(left+shift+knot_offset); cols.append(pixel_indices.astype(np.int32))
            values.append(weight*cover[pixel_indices])
        size = np.asarray(ps[0]['observed']).size
        response = np.zeros((size, n_knots))
        data = np.zeros(size); bg = np.zeros(size)
        for p in ps:
            centres = (np.arange(size)-p['centre'])*p['scale']
            gain = float(p.get('exposure_ratio', 1.))   # gated windows: shorter exposure
            if response_fn is None:
                response += gain*lsf.evaluate((centres[:, None]-knots[None, :])/.059, nu_eff)
            else:
                response += gain*response_fn(p, (centres[:, None]-knots[None, :])*1000.)
            data += np.asarray(p['observed'], float); bg += np.asarray(p['background'], float)
        responses.append(csr_array(response)); observed.append(data); backgrounds.append(bg)
        knot_offset += n_knots
    projection = csr_array((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(knot_offset, n*n))
    projection.eliminate_zeros()
    response = csr_array(block_diag(responses, format='csr')); response.eliminate_zeros()
    full = FactoredALProjection(response, projection)
    covered_rows = (full @ np.ones(n*n)) > 0
    operator = FactoredALProjection(response[covered_rows], projection)
    return operator, np.concatenate(observed)[covered_rows], np.concatenate(backgrounds)[covered_rows], coords, covered_rows


def reconstruct_psf_stacked(profiles, fov=1.6, pixel_size=.02, n_iter=DEFAULT_RL_ITERATIONS, smooth_sigma_pix=.75,
                            *, lsf=None, nu_eff=1.42, al_knot_arcsec=.005, support=None, response_fn=None):
    """PSF-aware RL (as reconstruct_psf) on transit-summed measurements."""
    from scipy.sparse import diags
    operator, raw, subtracted, coords, covered_rows = build_psf_A_stacked(
        profiles, fov, pixel_size, lsf=lsf, nu_eff=nu_eff, al_knot_arcsec=al_knot_arcsec, response_fn=response_fn)
    if support is not None:
        support = np.asarray(support, bool).ravel()
        operator = FactoredALProjection(operator.response, csr_array(operator.projection @ diags(support.astype(float))))
    observed = raw-subtracted
    image, info = Richardson_Lucy(observed, operator, len(coords), n_iter=n_iter, smooth_sigma_pix=smooth_sigma_pix,
                                  clip_correction=100., background=0., verbose=False, return_info=True)
    side = len(coords)
    predicted = operator @ image
    return dict(image=image.reshape(side, side), coords=coords, method='rl_rowell_lsf_stacked',
                observed=observed, predicted=predicted, rms=info['rms'], iterations=info['n_iter'],
                final_rms=float(np.sqrt(np.mean((predicted-observed)**2))),
                matrix_shape=np.array(operator.shape),
                factor_nnz=np.array([operator.response.nnz, operator.projection.nnz]),
                coverage=(operator.T@np.ones(observed.size)).reshape(side, side), nu_eff=nu_eff,
                support=None if support is None else support.reshape(side, side))
