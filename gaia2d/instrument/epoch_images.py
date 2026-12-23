"""Archive epoch-image validation, unpacking, selection and native geometry."""

from pathlib import Path
import numpy as np
from astropy import (
    units as u,
)
from astropy.coordinates import (
    SkyCoord,
)
from astropy.table import (
    Table,
)


def _number(value, default=np.nan):
    return default if np.ma.is_masked(value) else float(value)


# Epoch of the window reference position (ra0, dec0): the gaia_source reference epoch. sample_pos_al/ac
# are measured from this fixed point, not from the source's position at the transit, so the source's
# proper motion and parallax must be added (prepare_profiles does). Checked on 290 stars with catalogue
# proper motions: peak-minus-Gaia AL scatter falls from 13.4 to 5.5 mas, best reference epoch ~2017.6.
REFERENCE_YEAR = 2017.5


def transit_year(transit_id, res_ref_time):
    """Approximate Julian year of a transit (same conversion as empirical_lsf.obmt_year).

    transit_id bits 17-58 count OBMT in 204.8 us ticks (2^12 x 50 ns; GAIA-C3-TN-UB-JP-011) and
    res_ref_time is in 50 ns; one revolution is 6 h and OBMT revolution 1717.6256 is ~2015.0.
    DR4 transits then span 2014.57-2020.05, as the DR4 data do.
    """
    ns = 50*(4096*((int(transit_id) >> 17) & 0x3ffffffffff)+int(res_ref_time))
    return 2015.0+(ns*1e-9/21600.0-1717.6256)/4.0/365.25


def _row_number(row, name, colnames, index=None):
    """A (possibly per-CCD) table value as float; NaN when the column is absent or masked."""
    if name not in colnames:
        return np.nan
    value = row[name] if index is None else row[name][index]
    return _number(np.ravel(value)[0] if np.ndim(value) else value)


def validate_target(transits, source_id, ra_deg, dec_deg, radius_arcsec=2.):
    """Check ID and reference position before treating a download as the target."""
    ids = np.ma.asarray(transits['source_id'])
    if (not len(transits) or ids.dtype.kind not in 'iu'
            or np.ma.getmaskarray(ids).any() or not np.all(ids == source_id)):
        raise ValueError('Empty epoch table or unexpected source_id.')
    ra = np.ma.asarray(transits['ra0'], dtype=float).filled(np.nan)
    dec = np.ma.asarray(transits['dec0'], dtype=float).filled(np.nan)
    if not np.all(np.isfinite(ra) & np.isfinite(dec)):
        raise ValueError('Missing reference positions: cannot verify the target.')
    distance = SkyCoord(ra*u.deg, dec*u.deg).separation(
        SkyCoord(ra_deg*u.deg, dec_deg*u.deg)).arcsec
    if np.max(distance) > radius_arcsec:
        raise ValueError('Epoch-image reference point is not near the requested target. '
                         'Resolve the DR3-to-DR4 match before proceeding.')
    return float(np.max(distance))


def collect_windows(transits):
    """Unpack every AF window with the upstream helper, including missing windows."""
    import epoch_image_visualiser as eiv
    windows = []
    for i, row in enumerate(transits):
        for af, values in enumerate(eiv.get_af19_samples(row), start=1):
            values = np.ma.asarray(values, dtype=float).filled(np.nan)
            profile = values if values.ndim == 1 else values.sum(axis=0)
            # Empty variable-length arrays can round-trip through VOTable as ''.
            raw_shape = row['shape_af']
            shape = (np.array([], dtype=int) if isinstance(raw_shape, str) and raw_shape.strip() in ('','[]')
                     else np.ma.asarray(raw_shape, dtype=int).filled(-1))
            truncated = (af >= 2 and values.ndim == 1
                         and (not shape.size or np.any(shape != 11)))
            windows.append(dict(
                row=i, transit_id=int(row['transit_id']), af=af, values=values,
                profile=profile, kind='missing' if not values.size else f'{values.ndim}D',
                angle=_number(row['scan_pos_angle'][af]),
                scale=_number(row['sample_size_al'][af])/1000.,
                ac_scale=_number(row['sample_size_ac'][af])/1000.,
                acq=int(_number(row['ccd_acq_flags'][af], 128)),
                proc=int(_number(row['ccd_proc_flags'][af], 1024)),
                gate=int(_number(row['gates'][af], 48)),
                aocs=int(_number(row['aocs_update'][af], -1)),
                ipd_background_rate=_number(row['background'][af]) if 'background' in transits.colnames else np.nan,
                ipd_background_error=_number(row['background_err'][af]) if 'background_err' in transits.colnames else np.nan,
                # absolute geometry: first sample's AL/AC position relative to ra0/dec0 [arcsec]
                al_origin=_row_number(row, 'sample_pos_al', transits.colnames, af)/1000.,
                ac_origin=_row_number(row, 'sample_pos_ac', transits.colnames, af)/1000.,
                parallax_factor_al=_row_number(row, 'parallax_factor_al', transits.colnames),
                parallax_factor_ac=_row_number(row, 'parallax_factor_ac', transits.colnames),
                year=_transit_year_or_nan(row, transits.colnames),
                truncated=bool(truncated)))
    return windows


def _transit_year_or_nan(row, colnames):
    try:
        return transit_year(row['transit_id'], row['res_ref_time']) if 'res_ref_time' in colnames else np.nan
    except (TypeError, ValueError, np.ma.MaskError):
        return np.nan


def fit_source_motion(records, clip_arcsec=.06, n_iter=10):
    """Position offset, proper motion and parallax of the source from its windows' AL peaks.

    Each selected window's parabolic AL peak, relative to ra0/dec0 (al_origin + peak*scale),
    is modelled as dra sin psi + ddec cos psi + (pmra sin psi + pmdec cos psi)(t - REFERENCE_YEAR)
    + parallax f_AL. (dra, ddec) is the brightest component's offset from ra0/dec0 at
    REFERENCE_YEAR: ~0 for single stars, the photocentre-to-primary offset for an unresolved
    pair, so the image origin lands on the primary. Robust: windows further than
    max(clip_arcsec, 4 MAD) from the model (peaks that jumped to a companion) are dropped and
    the fit is repeated. Five parameters from hundreds of CCDs, so the per-window peak noise
    and jumps that peak registration suffers from do not reach the image; each window's
    alignment still comes from Gaia's geometry.
    Returns dict(dra, ddec [mas], pmra, pmdec [mas/yr], parallax [mas], n_used, rms_mas, source='fit').
    """
    d = np.array([r['al_origin']+r['peak_centre']*r['scale'] for r in records], float)
    psi = np.deg2rad([r['angle'] for r in records])
    t = np.array([r['year'] for r in records], float)-REFERENCE_YEAR
    f = np.array([r['parallax_factor_al'] for r in records], float)
    X = np.c_[np.sin(psi), np.cos(psi), t*np.sin(psi), t*np.cos(psi), f]
    ok = np.isfinite(X).all(axis=1) & np.isfinite(d)
    zero = dict(dra=0., ddec=0., pmra=0., pmdec=0., parallax=0., n_used=int(ok.sum()), rms_mas=np.nan, source='fit')
    if ok.sum() < 10:
        return zero
    use = ok & (np.abs(d-np.median(d[ok])) <= clip_arcsec)
    if use.sum() < 10:
        return zero
    for _ in range(n_iter):
        coef = np.linalg.lstsq(X[use], d[use], rcond=None)[0]
        resid = d-X@coef
        mad = 1.4826*np.median(np.abs(resid[use]))
        new = ok & (np.abs(resid) <= max(clip_arcsec, 4*mad))
        if (new == use).all():
            break
        use = new
    return dict(dra=1000*coef[0], ddec=1000*coef[1], pmra=1000*coef[2], pmdec=1000*coef[3], parallax=1000*coef[4],
                n_used=int(use.sum()), rms_mas=1000*1.4826*float(np.median(np.abs(resid[use]))), source='fit')


def source_motion_offsets(record, motion):
    """(AL, AC) displacement [arcsec] of the source from ra0/dec0 at this window's transit.

    motion: pmra, pmdec [mas/yr], parallax [mas] and optional dra, ddec [mas] (offset at REFERENCE_YEAR)."""
    pme, pmn, plx = (motion[k]/1000. for k in ('pmra', 'pmdec', 'parallax'))
    de, dn = motion.get('dra', 0.)/1000., motion.get('ddec', 0.)/1000.
    if pme == pmn == plx == de == dn == 0:
        return 0., 0.
    psi = np.deg2rad(record['angle'])
    t = np.nan_to_num(record.get('year', np.nan)-REFERENCE_YEAR)
    e, n = de+pme*t, dn+pmn*t
    al = e*np.sin(psi)+n*np.cos(psi)+plx*np.nan_to_num(record.get('parallax_factor_al', 0.))
    ac = -e*np.cos(psi)+n*np.sin(psi)+plx*np.nan_to_num(record.get('parallax_factor_ac', 0.))
    return al, ac


def window_summary(windows):
    return Table(rows=[(w['transit_id'], w['af'], w['kind'], w['angle'],
                       w['profile'].size, w['gate'] & 15, w['acq'], w['proc'])
                      for w in windows],
                 names=['transit_id', 'af', 'kind', 'scan_angle_deg', 'n_al',
                        'gate', 'acquisition_flags', 'processing_flags'])


def prepare_profiles(windows, background_mode='gaia', *, registration='absolute', motion='fit', normalize=False):
    """Conservative CCD selection, background, registration and (optional) normalization.

    Returns the selected profile records and an audit table covering ALL windows.
    Background: Gaia IPD e-/physical-pixel/s times nominal gate exposure and the AF2-9
    physical AC pixel count (default), or the window edges ('edge'). Missing/unsupported
    values are rejected, with no edge-estimate fallback. SM/AF1 remain excluded.

    registration='absolute' (default): sample positions come from Gaia's window geometry,
    sample i at al_origin + i*scale from ra0/dec0, plus the source's own motion since
    REFERENCE_YEAR (proper motion and parallax), so the image origin is the source's
    catalogue position. The AC window centre (ac_offset, relative to the source) comes from
    ac_origin the same way. motion: 'fit' (fit_source_motion on these windows' peaks: offset of
    the brightest component, proper motion, parallax), a dict(pmra, pmdec, parallax[, dra, ddec])
    in mas/yr and mas (e.g. from gaia_source), or None for no motion and the origin at ra0/dec0
    (galaxies, quasars). registration='peak': each window is centred on its own
    parabolic AL peak (the earlier behaviour; ignores motion and ac_origin).
    The parabolic peak is always measured: it drives the quality cut and the motion fit.

    normalize=False (default): observed and background stay in electrons, so the forward
    model sees the true flux in every window (needed for extended sources, harmless for
    stars); exposure_ratio = gate exposure / full exposure lets the operators scale the
    model of gated windows. normalize=True divides each window by its own net charge
    (the earlier equal-CCD shape normalization; exposure_ratio is then 1).
    """
    if background_mode not in ('edge', 'gaia'):
        raise ValueError("background_mode must be 'edge' or 'gaia'.")
    if registration not in ('absolute', 'peak'):
        raise ValueError("registration must be 'absolute' or 'peak'.")
    selected, audit, background_audit = [], [], []
    for w in windows:
        y = w['profile']
        reason = ''
        if w['kind'] == 'missing': reason = 'missing'
        elif w['af'] == 1: reason = 'AF1 excluded (short/differently binned window)'
        elif w['acq'] & 0xBF: reason = 'acquisition flags'
        elif w['proc'] & 0x0780: reason = 'cosmic/saturation/discarded samples/no window'
        elif w['gate'] & 0x30: reason = 'multiple gates or gate release'
        elif w['aocs'] != 0: reason = 'AOCS update'
        elif w['truncated']: reason = 'truncated/trimmed 1D window'
        elif y.size < 12 or not np.all(np.isfinite(y)): reason = 'short or nonfinite profile'
        elif not np.isfinite(w['angle']) or not .058 < w['scale'] < .060:
            reason = 'missing/abnormal geometry'
        elif registration == 'absolute' and not np.isfinite(w.get('al_origin', np.nan)):
            reason = 'missing absolute AL position (sample_pos_al)'
        background, charge, centre = np.nan, np.nan, np.nan
        exposure, physical_pixels = np.nan, np.nan
        if not reason:
            if background_mode == 'edge':
                background = max(float(np.median(np.r_[y[:2], y[-2:]])), 0.)
            else:
                rate = w.get('ipd_background_rate', np.nan)
                if not np.isfinite(rate) or rate < 0:
                    reason = 'missing/negative Gaia IPD background'
                else:
                    try:
                        exposure = gate_exposure_seconds(w['gate'])
                    except ValueError:
                        reason = 'invalid gate for Gaia background conversion'
                    # AF2-9: one physical AL pixel per sample. Untruncated 1D
                    # windows bin 12 AC pixels; supported 2D windows are 12x1.
                    values = np.asarray(w['values'])
                    if values.ndim == 1:
                        physical_pixels = 12.
                    elif (values.ndim == 2 and values.shape[0] == 12
                          and np.isfinite(w['ac_scale']) and .175 < w['ac_scale'] < .178):
                        physical_pixels = float(values.shape[0])
                    else:
                        reason = 'unsupported AC binning for Gaia background conversion'
                    background = rate*exposure*physical_pixels
        if not reason:
            signal = y-background
            charge = float(signal.sum())
            peak = int(np.argmax(signal))
            if charge <= 0: reason = 'nonpositive net charge'
            elif peak < 2 or peak >= len(y)-2: reason = 'peak near AL window edge'
            else:
                a, b, c = signal[peak-1:peak+2]
                curvature = a-2*b+c
                shift = .5*(a-c)/curvature if curvature < 0 else 0.
                centre = peak+np.clip(shift, -.5, .5)
        audit.append((w['transit_id'], w['af'], not bool(reason), reason,
                      w['angle'], w['gate'] & 15, background, charge, centre))
        background_audit.append((background_mode, w.get('ipd_background_rate', np.nan),
                                 w.get('ipd_background_error', np.nan), exposure, physical_pixels))
        if not reason:
            # Native AL spacing and varying window length are retained.
            try:
                ratio = gate_exposure_seconds(w['gate'])/gate_exposure_seconds(0)
            except ValueError:
                ratio = 1.
            scale = charge if normalize else 1.
            selected.append(dict(w, centre=centre, peak_centre=centre,
                                 observed=np.maximum(y, 0.)/scale,
                                 background=np.full(y.size, background/scale),
                                 exposure_ratio=1. if normalize else ratio))
    applied = None
    if registration == 'absolute' and selected:
        if isinstance(motion, str):
            if motion != 'fit':
                raise ValueError("motion must be 'fit', a dict(pmra, pmdec, parallax) or None.")
            applied = fit_source_motion(selected)
        elif motion is None:
            applied = dict(dra=0., ddec=0., pmra=0., pmdec=0., parallax=0., source='none')
        else:
            applied = dict(dra=float(motion.get('dra', 0.)), ddec=float(motion.get('ddec', 0.)),
                           pmra=float(motion['pmra']), pmdec=float(motion['pmdec']),
                           parallax=float(motion['parallax']), source='given')
        for p in selected:
            al, ac = source_motion_offsets(p, applied)
            p['centre'] = (al-p['al_origin'])/p['scale']
            p['motion_ac'] = ac
            p['ac_offset'] = p['ac_origin']-ac if np.isfinite(p.get('ac_origin', np.nan)) else 0.
    centres = {(p['transit_id'], p['af']): p['centre'] for p in selected}
    audit = Table(rows=audit, names=['transit_id', 'af', 'selected', 'reason',
                  'scan_angle_deg', 'gate', 'background_electrons_per_al',
                  'net_electrons', 'peak_al_index'])
    audit['al_index_used'] = [centres.get((t, a), np.nan) for t, a in zip(audit['transit_id'], audit['af'])]
    audit.meta['registration'] = registration
    audit.meta['motion'] = applied
    audit.meta['normalize'] = normalize
    for j, name in enumerate(['background_mode', 'ipd_background_e_per_pixel_s',
                             'ipd_background_error_e_per_pixel_s', 'nominal_exposure_s',
                             'physical_pixels_per_al_sample']):
        audit[name] = [record[j] for record in background_audit]
    audit['background_electrons_per_al'].unit = u.electron
    audit['ipd_background_e_per_pixel_s'].unit = u.electron/u.pixel/u.s
    audit['ipd_background_error_e_per_pixel_s'].unit = u.electron/u.pixel/u.s
    audit['nominal_exposure_s'].unit = u.s
    return selected, audit


def prepare_native_samples(windows, background_mode='gaia', *, registration='absolute', motion='fit',
                           normalize=False):
    """Retain native (AC, AL) samples after the existing conservative CCD cuts.

    AL registration, motion and normalization as prepare_profiles. For a 2D window the AC
    origin is Gaia's (ac_origin plus the source's AC motion) with registration='absolute',
    or the parabolic peak of the AC marginal with 'peak'; the AC peak still drives the
    edge cut. The AL background is distributed uniformly over AC pixels. With
    normalize=True the entire CCD is divided once by its net charge (never each row);
    by default everything stays in electrons. Negative measurements are clipped first.
    """
    profiles, audit = prepare_profiles(windows, background_mode=background_mode, registration=registration,
                                       motion=motion, normalize=normalize)
    audit['ac_peak_index'] = np.full(len(audit), np.nan)
    audit['n_native_samples'] = np.zeros(len(audit), dtype=int)
    audit['negative_pixels_clipped'] = np.zeros(len(audit), dtype=int)
    audit_index = {(int(row['transit_id']), int(row['af'])): i for i, row in enumerate(audit)}
    selected = []
    for p in profiles:
        i = audit_index[p['transit_id'], p['af']]
        values = np.asarray(p['values'], dtype=float)
        n_ac = values.shape[0] if values.ndim == 2 else 1
        background_al = float(audit['background_electrons_per_al'][i])
        background = np.full(values.shape, background_al/n_ac)
        clipped = np.maximum(values, 0.)
        charge = float((clipped-background).sum())
        scale = charge if normalize else 1.
        record = dict(p, observed=clipped/scale, background=background/scale,
                      net_electrons=charge)
        reason = ''
        if values.ndim == 2:
            if not np.isfinite(p['ac_scale']) or p['ac_scale'] <= 0:
                reason = 'missing/nonpositive native AC scale'
            else:
                marginal = (clipped-background).sum(axis=1)
                peak = int(np.argmax(marginal))
                if peak == 0 or peak == n_ac-1:
                    reason = 'peak near AC window edge'
                else:
                    a, b, c = marginal[peak-1:peak+2]
                    curvature = a-2*b+c
                    shift = .5*(a-c)/curvature if curvature < 0 else 0.
                    centre = float(peak+np.clip(shift, -.5, .5))
                    if registration == 'absolute':
                        if np.isfinite(p.get('ac_origin', np.nan)):
                            centre = (p.get('motion_ac', 0.)-p['ac_origin'])/p['ac_scale']
                        else:
                            reason = 'missing absolute AC position (sample_pos_ac)'
                    record.update(ac_centre=centre, n_ac=n_ac)
                    audit['ac_peak_index'][i] = centre
        audit['n_native_samples'][i] = values.size
        audit['negative_pixels_clipped'][i] = int((values < 0).sum())
        audit['net_electrons'][i] = charge
        if reason:
            audit['selected'][i] = False
            audit['reason'][i] = reason
        else:
            selected.append(record)
    return selected, audit


def collapse_native_samples(samples):
    """Matched 1D control: sum the same native data/background and retain AC bounds."""
    return [dict(p,
                 n_ac=p['observed'].shape[0] if p['observed'].ndim == 2 else p.get('n_ac', 1),
                 observed=p['observed'].sum(axis=0) if p['observed'].ndim == 2 else p['observed'].copy(),
                 background=p['background'].sum(axis=0) if p['background'].ndim == 2 else p['background'].copy())
            for p in samples]


def gate_exposure_seconds(gate_flags):
    """Nominal active TDI integration: ESA spacecraft Table 1.3, 0.9828 ms/line.

    Gate 0 has 4494 light-sensitive lines (six are shielded), not 4500.
    Multiple-gate/release observations cannot use a single nominal exposure.
    """
    if not isinstance(gate_flags, (int, np.integer)) or gate_flags & 0x30:
        raise ValueError('A single valid gate without multiple-gate/release flags is required.')
    active_lines = [4494, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 2900]
    gate = int(gate_flags) & 15
    if gate >= len(active_lines):
        raise ValueError(f'Unknown gate number: {gate}')
    return active_lines[gate]*.0009828


def sample_centres(record):
    i=np.arange(len(record['observed']))
    n_al=record.get('n_al',len(i))
    l=i//n_al;i=i%n_al
    return (record['w0']+i*record['dw']+l*record['cw'],
            record['z0']+i*record['vz']+l*record['dz'])


def prepare_native_windows(tables, *, ac_width=2.12, include_2d=False):
    """Apply CCD/geometry cuts without peak registration or CCD normalization.

    Drop exact repeated readout keys only if their calibrated sample values also
    agree. The key combines absolute TDI time, FoV/row/AF/gate and AC acquisition
    coordinate/width. Partial AC overlaps remain correlated and are not merged.
    All choices and duplicate samples are audited. With include_2d=True,
    resolved AC pixels are flattened in AC-major/AL-minor order; use the
    native 2D-PSF operator, which handles their single-physical-pixel response.
    """
    records,audit,duplicates=[],[],[]
    seen={}
    for source_id,table in tables.items():
        for w in collect_windows(table):
            row=table[w['row']];af=w['af'];reason=''
            data=np.asarray(w['values'],float)
            if w['kind']=='missing':reason='missing'
            elif af==1:reason='AF1 excluded'
            elif data.ndim not in ((1,2) if include_2d else (1,)):reason='this joint operator supports native 1D AF windows only'
            elif w['acq']&0xBF:reason='acquisition flags'
            elif w['proc']&0x0780:reason='cosmic/saturation/discarded samples/no window'
            elif w['gate']&0x30:reason='multiple gates or gate release'
            elif w['aocs']!=0:reason='AOCS update'
            elif w['truncated']:reason='truncated/trimmed 1D window'
            elif data.size<12 or not np.isfinite(data).all():reason='short or nonfinite window'
            info={}
            if not reason:
                try:
                    def val(key):
                        value=row[key][af]
                        return np.nan if np.ma.is_masked(value) else float(value)
                    w0,z0,dw,dz,cw,vz=[val(k)/1000 for k in (
                        'sample_pos_al','sample_pos_ac','sample_size_al','sample_size_ac','shear_term_al','shear_term_ac')]
                    if not np.isfinite([w0,z0,dw,dz,cw,vz,w['angle']]).all():reason='nonfinite native geometry'
                    elif abs(dw*1000-58.9)>.1:reason='AL scale outside nominal 58.9 +/- 0.1 mas'
                    elif max(abs(w0),abs(z0))>10:reason='gross native position outlier (>10 arcsec)'
                    elif abs(vz)>.01 or abs(cw)>.01:reason='gross shear outlier (>10 mas/sample)'
                    elif (int(row['n_samp_ac'][af])!=(data.shape[0] if data.ndim==2 else 1)
                          or int(row['n_samp_al'][af])!=data.shape[-1]):reason='sample dimensions disagree'
                    elif data.ndim==2 and abs(dz*1000-176.8)>.1:reason='resolved AC scale outside nominal 176.8 +/- 0.1 mas'
                    exposure=gate_exposure_seconds(w['gate'])
                    rate=w['ipd_background_rate']
                    if not np.isfinite(rate) or rate<0:reason='missing/negative Gaia IPD background'
                    tid=int(row['transit_id']);fov=1+((tid>>15)&3)
                    if fov not in (1,2):reason='virtual-object FoV'
                    info=dict(w0=w0,z0=z0,dw=dw,dz=dz,cw=cw,vz=vz,exposure=exposure,
                              fov=fov,ra0=float(row['ra0']),dec0=float(row['dec0']))
                    if data.ndim==2:
                        info.update(n_al=data.shape[-1],ac_bin_pixels=1)
                except (ValueError,TypeError,IndexError):reason='invalid native geometry/background/exposure'
            keep=np.ones(data.size,dtype=bool) if data.ndim in (1,2) else np.zeros(0,dtype=bool)
            clipped=int(np.count_nonzero(data<0)) if not reason else 0
            if not reason:
                reference_time=4096*((tid>>17)&0x000003ffffffffff)+int(row['res_ref_time'])
                t0=reference_time+19656*(int(row['al_win_coord'][af])+16384)
                ac_coord=(tid&0xfff)+int(row['ac_win_coord'][af])
                for i,value in enumerate(data.ravel()):
                    al=i%data.shape[-1];ac=i//data.shape[-1]
                    key=(t0+19656*al,fov,int(row['ccd_row']),af,int(w['gate'])&15,
                         ac_coord+ac,1 if data.ndim==2 else 12)
                    if key in seen and np.isclose(value,seen[key][0],rtol=1e-6,atol=1e-3):
                        keep[i]=False
                        duplicates.append(dict(source_id=int(source_id),transit_id=tid,af=af,sample=i,
                                               retained_source_id=seen[key][1],retained_transit_id=seen[key][2],
                                               retained_sample=seen[key][3]))
                    else:seen[key]=(float(value),int(source_id),tid,i)
                if not keep.any():reason='all samples repeated in another downloaded window'
            audit.append(dict(source_id=int(source_id),transit_id=int(w['transit_id']),af=af,
                selected=not bool(reason),reason=reason,n_samples=int(data.size),
                n_kept=int(keep.sum()) if not reason else 0,
                n_duplicates=int((~keep).sum()) if keep.size else 0,
                negative_samples_clipped=clipped,
                w0_arcsec=info.get('w0',np.nan),z0_arcsec=info.get('z0',np.nan),
                dw_arcsec=info.get('dw',np.nan),cw_arcsec=info.get('cw',np.nan),vz_arcsec=info.get('vz',np.nan)))
            if not reason:
                records.append(dict(info,source_id=int(source_id),transit_id=tid,af=af,
                    angle=w['angle'],observed=np.maximum(data.ravel(),0.),
                    background=np.full(data.size,rate*(1 if data.ndim==2 else 12)*exposure),
                    keep=keep,ac_width=dz if data.ndim==2 else ac_width))
    duplicate_table=Table(rows=duplicates) if duplicates else Table(
        names=['source_id','transit_id','af','sample','retained_source_id','retained_transit_id','retained_sample'],
        dtype=['i8','i8','i8','i8','i8','i8','i8'])
    return records,Table(rows=audit),duplicate_table



def load_epoch_table(gaia, source_id, ra, dec, cache, refresh=False, radius_arcsec=.5):
    """Use dr4_query's exact Datalink recipe; validate fresh AND cached tables.

    The same-number DR3 ID is only a candidate DR4 ID. Callers may override it.
    Position agreement is a sanity check, not a formal release crossmatch.
    """
    cache = Path(cache)
    if cache.exists() and not refresh:
        table = Table.read(cache, format='votable')
    else:
        products = gaia.load_data(
            ids=int(source_id), data_release='Gaia DR4',
            retrieval_type='EPOCH_IMAGE', data_structure='DATAMODEL_GAIA')
        tables = [item.to_table() if hasattr(item, 'to_table') else item
                  for group in products.values() for item in group]
        tables = [t for t in tables if isinstance(t, Table) and len(t)
                  and 'source_id' in t.colnames
                  and np.all(np.ma.asarray(t['source_id']).filled(-1) == source_id)]
        if len(tables) != 1:
            raise ValueError(f'Expected one epoch table for {source_id}; got {len(tables)}.')
        table = tables[0]
        validate_target(table, source_id, ra, dec, radius_arcsec=radius_arcsec)
        cache.parent.mkdir(parents=True, exist_ok=True)
        partial = cache.with_suffix('.part')
        table.write(partial, format='votable', overwrite=True)
        partial.replace(cache)
    offset = validate_target(table, source_id, ra, dec, radius_arcsec=radius_arcsec)
    return table, offset
