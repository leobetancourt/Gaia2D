"""Find point-source candidates in a reconstruction and give each a significance.

Two independent measures for every candidate (a local maximum of the image):

1. Student-t aperture test, as in high-contrast imaging (Mawet et al. 2014, ApJ 792, 97).
   Non-overlapping apertures of the same diameter fill the ring at the candidate's separation
   from the primary. With n reference apertures of mean m and standard deviation s,
   t = (f - m) / (s sqrt(1 + 1/n)) follows Student's t with n - 1 degrees of freedom for pure
   noise. sigma_t is the Gaussian significance with the same one-sided false-alarm probability.
   Caveat: reconstruction noise is correlated and not Gaussian, and RL images are compact, so the
   rings often have almost no scatter. sigma_t is therefore NOT a calibrated false-alarm rate.
   Measured on 240 Euclid-confirmed single stars (gaia2d 0.5.0, search 0.1-0.7 arcsec), the
   fraction with any candidate above sigma_t = 5 was 35% with the default settings and 95% with
   psf='empirical'. Use it to rank candidates, and the null threshold below to decide.

2. Threshold from null single stars. The score is the flux ratio: aperture flux at the candidate
   over aperture flux at the primary. For each G bin and separation, the package ships the largest
   score found in the annulus [r/1.25, 1.25 r] of each null star: Euclid-confirmed single stars,
   reconstructed by this package with the same settings. A candidate passes if its score exceeds
   the (1 - far) quantile of those null maxima, so a fraction ``far`` of single stars would show a
   false candidate at that separation. The p-value is given empirically, and from a model fitted
   to the null maxima that extrapolates past the brightest null (see null_pvalues).
   Checks on the shipped tables (about 450 nulls per 1-mag bin, G 16-21): a 1% threshold set from
   half of the nulls gives 1.1-1.25% false alarms on the other half. Over the whole 0.1-0.7 arcsec
   search, 1.3% (psf='none') and 3.7% (psf='empirical') of single stars had any detection. The
   model p-value is calibrated to about p = 0.01, but beyond about 3 sigma it is about 3x too small.
   Where fewer than 1% of nulls have any local maximum in the annulus (top-hat images inside about
   0.3 arcsec), the threshold is 0 and every local maximum there counts as detected.
"""
from functools import lru_cache
from pathlib import Path
import warnings

import numpy as np

APERTURE_DIAMETER = .1      # [arcsec]
PRIMARY_RADIUS = .2         # the primary is the brightest pixel this close to the centre [arcsec]
ANNULUS = 1.25              # null maxima are taken in [r/ANNULUS, ANNULUS r]
MIN_REFERENCE = 3           # fewest reference apertures for the Student-t test
MIN_K = 10                  # fewest null rings with a candidate to fit the extrapolation model
NULL_TABLE = Path(__file__).parent/'null_maxima.npz'
NULL_SEPARATIONS = np.round(np.arange(.1, 1.2001, .025), 4)   # [arcsec]
NULL_G_EDGES = np.arange(16., 22.)

# settings a null table must share with the reconstruction it is used for
MATCHED_SETTINGS = ('method', 'psf', 'fov_arcsec', 'pixel_size_arcsec', 'iterations', 'smooth_sigma_pix',
                    'stack', 'min_ccds', 'tv_weight', 'subsets', 'normalize')


def _grid(image, pixel_size):
    side = len(image)
    centres = (np.arange(side)+.5)*pixel_size-side*pixel_size/2
    return np.meshgrid(centres, centres)       # east increases with column, north with row


def aperture_sums(image, pixel_size, east, north, diameter=APERTURE_DIAMETER, subsample=8):
    """Flux inside circles at (east, north) [arcsec]; pixels are split ``subsample``² times at the edge.

    NaN for an aperture that is not entirely inside the image.
    """
    image = np.asarray(image, float)
    side = len(image)
    east, north = np.atleast_1d(np.asarray(east, float)), np.atleast_1d(np.asarray(north, float))
    radius = diameter/2/pixel_size                              # [pixels]
    # positions in pixel coordinates, pixel i spanning [i, i+1)
    x, y = east/pixel_size+side/2, north/pixel_size+side/2
    offsets = (np.arange(subsample)+.5)/subsample
    sums = np.full(len(x), np.nan)
    for i, (cx, cy) in enumerate(zip(x, y)):
        if cx-radius < 0 or cy-radius < 0 or cx+radius > side or cy+radius > side:
            continue
        cols = np.arange(int(np.floor(cx-radius)), int(np.ceil(cx+radius)))
        rows = np.arange(int(np.floor(cy-radius)), int(np.ceil(cy+radius)))
        sx = (cols[:, None]+offsets[None, :]).ravel()
        sy = (rows[:, None]+offsets[None, :]).ravel()
        inside = (sx[None, :]-cx)**2+(sy[:, None]-cy)**2 <= radius**2
        weight = inside.reshape(len(rows), subsample, len(cols), subsample).mean(axis=(1, 3))
        sums[i] = np.sum(weight*image[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1])
    return sums


def primary_position(image, pixel_size):
    """(east, north) of the primary: the brightest pixel within 0.2 arcsec of the centre, refined by
    the flux-weighted centroid of its 3x3 neighbourhood."""
    east, north = _grid(image, pixel_size)
    near = np.hypot(east, north) <= max(PRIMARY_RADIUS, pixel_size)
    row, col = np.unravel_index(np.argmax(np.where(near, image, -np.inf)), image.shape)
    rows, cols = slice(max(row-1, 0), row+2), slice(max(col-1, 0), col+2)
    weight = np.clip(image[rows, cols], 0, None)
    if weight.sum() <= 0:
        return float(east[row, col]), float(north[row, col])
    return (float(np.sum(weight*east[rows, cols])/weight.sum()),
            float(np.sum(weight*north[rows, cols])/weight.sum()))


def local_maxima(image):
    """Pixels strictly above zero and at least as bright as their 8 neighbours (edges excluded)."""
    from scipy.ndimage import maximum_filter
    peaks = (image == maximum_filter(image, size=3, mode='nearest')) & (image > 0)
    peaks[[0, -1], :] = peaks[:, [0, -1]] = False
    return peaks


def student_t(image, pixel_size, east, north, centre, diameter=APERTURE_DIAMETER):
    """Student-t aperture test of one position; returns (n_reference, t, sigma)."""
    from scipy.stats import norm, t as student
    de, dn = east-centre[0], north-centre[1]
    rho = float(np.hypot(de, dn))
    if rho < diameter/2:
        return 0, np.nan, np.nan
    n_total = int(np.floor(np.pi/np.arcsin(min(1., diameter/2/rho))+1e-9))
    phi = np.arctan2(de, dn)+2*np.pi*np.arange(n_total)/n_total
    fluxes = aperture_sums(image, pixel_size, centre[0]+rho*np.sin(phi), centre[1]+rho*np.cos(phi), diameter)
    test, reference = fluxes[0], fluxes[1:][np.isfinite(fluxes[1:])]
    n = len(reference)
    if n < MIN_REFERENCE or not np.isfinite(test):
        return n, np.nan, np.nan
    scatter = np.std(reference, ddof=1)
    if not scatter > 0:
        return n, np.nan, np.nan
    statistic = (test-reference.mean())/(scatter*np.sqrt(1+1/n))
    return n, float(statistic), float(norm.isf(student.sf(statistic, df=n-1)))


def ring_maxima(image, pixel_size, separations, diameter=APERTURE_DIAMETER):
    """Largest flux-ratio score among the local maxima in each annulus [r/1.25, 1.25 r]; 0 if none.

    This is what the null table stores for each null star.
    """
    east, north, score = _scores(image, pixel_size, diameter)[:3]
    rho = np.hypot(east, north)
    out = np.zeros(len(separations))
    for i, r in enumerate(separations):
        inside = (rho >= r/ANNULUS) & (rho <= r*ANNULUS) & np.isfinite(score)
        if inside.any():
            out[i] = max(score[inside].max(), 0.)
    return out


def _scores(image, pixel_size, diameter):
    """Local maxima (east, north relative to the primary), their flux-ratio scores, and the primary."""
    image = np.asarray(image, float)
    centre = primary_position(image, pixel_size)
    primary = aperture_sums(image, pixel_size, *centre, diameter)[0]
    if not primary > 0:
        raise ValueError('No positive flux at the primary.')
    east, north = _grid(image, pixel_size)
    peaks = local_maxima(image)
    e, n = east[peaks]-centre[0], north[peaks]-centre[1]
    keep = np.hypot(e, n) > diameter/2
    e, n = e[keep], n[keep]
    score = aperture_sums(image, pixel_size, e+centre[0], n+centre[1], diameter)/primary
    return e, n, score, centre, primary, np.argwhere(peaks)[keep]


# ---------- null table ----------

def build_null_table(images, g_mags, settings, *, pixel_size, separations=NULL_SEPARATIONS,
                     g_edges=NULL_G_EDGES, diameter=APERTURE_DIAMETER, source_ids=None, notes=''):
    """Null ring maxima for a set of single-star reconstructions, in the format find_candidates reads.

    images     2D arrays of null single stars, all made with the same ``settings``
    g_mags     their Gaia G magnitudes
    """
    maxima = [ring_maxima(img, pixel_size, separations, diameter) for img in images]
    return null_table_from_maxima(maxima, g_mags, settings, separations=separations, g_edges=g_edges,
                                  diameter=diameter, source_ids=source_ids, notes=notes)


def null_table_from_maxima(maxima, g_mags, settings, *, separations=NULL_SEPARATIONS, g_edges=NULL_G_EDGES,
                           diameter=APERTURE_DIAMETER, source_ids=None, notes=''):
    """As build_null_table, from ring_maxima already computed for each null."""
    g_mags, g_edges = np.asarray(g_mags, float), np.asarray(g_edges, float)
    maxima = np.asarray(maxima, np.float32)
    keep = (g_mags >= g_edges[0]) & (g_mags < g_edges[-1])
    return dict(maxima=maxima[keep], g=g_mags[keep], separations=np.asarray(separations, float),
                g_edges=g_edges, diameter=diameter, settings={k: settings.get(k) for k in MATCHED_SETTINGS},
                source_ids=None if source_ids is None else np.asarray(source_ids)[keep], notes=notes)


def save_null_tables(tables, path=NULL_TABLE):
    """Write several null tables (one per settings) to one .npz."""
    import json
    arrays = {}
    for i, t in enumerate(tables):
        for key in ('maxima', 'g', 'separations', 'g_edges'):
            arrays[f'{i}_{key}'] = t[key]
        if t.get('source_ids') is not None:
            arrays[f'{i}_source_ids'] = np.asarray(t['source_ids'], np.int64)
        arrays[f'{i}_meta'] = np.array(json.dumps(dict(settings=t['settings'], diameter=t['diameter'],
                                                       notes=t.get('notes', ''))))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, n=len(tables), **arrays)


@lru_cache(maxsize=4)
def load_null_tables(path=NULL_TABLE):
    import json
    path = Path(path)
    if not path.exists():
        return ()
    tables = []
    with np.load(path) as f:
        for i in range(int(f['n'])):
            meta = json.loads(str(f[f'{i}_meta']))
            tables.append(dict(maxima=f[f'{i}_maxima'], g=f[f'{i}_g'], separations=f[f'{i}_separations'],
                               g_edges=f[f'{i}_g_edges'], **meta))
    return tuple(tables)


def _same(a, b):
    if a is None or b is None:
        return a is b
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and np.isclose(float(a), float(b))
    return a == b


def matching_null_table(settings, diameter=APERTURE_DIAMETER, tables=None):
    """The shipped null table made with these reconstruction settings, or None."""
    for table in (load_null_tables() if tables is None else tables):
        stored = table['settings']
        if np.isclose(table['diameter'], diameter) and all(
                _same(settings.get(k), stored.get(k)) for k in MATCHED_SETTINGS):
            return table
    return None


def null_pvalues(score, null, min_k=MIN_K):
    """False-alarm probability of ``score`` against null ring maxima ``null`` (0 = no candidate there).

    Empirical: (number of nulls >= score + 1) / (N + 1). It can't go below 1/(N + 1).
    Model ("hurdle"): p = (k/N) * P(score | the ring has a candidate), with k of N null rings holding
    a candidate and the second factor a normal in log10(score) fitted to those k. It extrapolates past
    the brightest null. Needs k >= min_k; otherwise the model value is the empirical one and
    ``is_limit`` is True when no null reached the score (the true p is lower).
    Returns (p_empirical, p_model, is_limit).
    """
    from scipy.stats import norm
    null = np.asarray(null, float)
    n = len(null)
    if not score > 0:
        return 1., 1., False
    p_emp = (np.sum(null >= score)+1)/(n+1)
    positive = np.log10(null[null > 0])
    if len(positive) < min_k or positive.std(ddof=1) <= 0:
        return p_emp, p_emp, bool(np.sum(null >= score) == 0)
    p_mod = len(positive)/n*norm.sf((np.log10(score)-positive.mean())/positive.std(ddof=1))
    return float(p_emp), float(p_mod), False


# ---------- public ----------

def find_candidates(reconstruction, *, far=.01, aperture_diameter=APERTURE_DIAMETER, search=None,
                    g_mag=None, image=None, pixel_size=None, null_table=None):
    """Find candidate point sources in a reconstruction and give each a significance.

    reconstruction     a Reconstruction (or a saved output folder); or None with image= and pixel_size=
    far                false-alarm rate for the null-star threshold: the fraction of single stars of
                       the same G that show a false candidate at least this bright at that separation
    aperture_diameter  [arcsec], for both the Student-t rings and the flux-ratio score
    search             (min, max) separation from the primary [arcsec]; default (0.1, plot extent:
                       0.7 for a single source), which stops short of the bright coverage-edge artefacts
    g_mag              host G magnitude, to choose the null bin; default from the catalogue row
    null_table         a table from build_null_table, instead of the shipped ones

    Returns an astropy Table, brightest score first, one row per local maximum in the search annulus:

    east, north           offset from the primary [arcsec], east positive
    separation, pa        [arcsec], [deg, east of north]
    flux_ratio            aperture flux over the primary's; delta_g = -2.5 log10(flux_ratio)
    n_reference, t, sigma_t
                          Student-t aperture test (method 1); NaN where the ring has fewer than 3
                          full apertures
    threshold             flux ratio exceeded by a fraction ``far`` of null single stars in this annulus
    delta_g_limit         -2.5 log10(threshold)
    detected              flux_ratio > threshold
    p_null, sigma_null    empirical false-alarm probability against the nulls, and its Gaussian sigma
    p_null_model, sigma_null_model, sigma_null_is_limit
                          the extrapolating model (see null_pvalues); is_limit marks a lower limit
    The null columns are NaN when no null table matches the reconstruction settings.
    """
    from astropy.table import Table
    from scipy.stats import norm

    from ..reconstruction import Reconstruction, load

    if reconstruction is not None and not isinstance(reconstruction, Reconstruction):
        reconstruction = load(reconstruction)
    if reconstruction is not None:
        image = reconstruction.image if image is None else image
        pixel_size = reconstruction.pixel_size
        settings = reconstruction.settings
        g_mag = reconstruction.g_mag if g_mag is None else g_mag
        extent = reconstruction.plot_extent
    elif image is None or pixel_size is None:
        raise ValueError('Give a Reconstruction, or image= and pixel_size=.')
    else:
        settings, extent = {}, .7
    image = np.asarray(image, float)
    if not 0 < far < 1:
        raise ValueError('far must be between 0 and 1.')
    lo, hi = (aperture_diameter, extent) if search is None else search

    e, n, score, centre, _, pixels = _scores(image, pixel_size, aperture_diameter)
    rho = np.hypot(e, n)
    keep = (rho >= lo) & (rho <= hi) & np.isfinite(score)
    e, n, score, rho = e[keep], n[keep], score[keep], rho[keep]

    columns = dict(east=e, north=n, separation=rho, pa=np.degrees(np.arctan2(e, n)) % 360, flux_ratio=score,
                   delta_g=np.where(score > 0, -2.5*np.log10(np.clip(score, 1e-300, None)), np.inf))
    tests = [student_t(image, pixel_size, a+centre[0], b+centre[1], centre, aperture_diameter) for a, b in zip(e, n)]
    columns['n_reference'] = np.array([x[0] for x in tests], int)
    columns['t'] = np.array([x[1] for x in tests], float)
    columns['sigma_t'] = np.array([x[2] for x in tests], float)

    table = null_table if null_table is not None else matching_null_table(settings, aperture_diameter)
    nan = np.full(len(e), np.nan)
    null_cols = dict(threshold=nan.copy(), p_null=nan.copy(), p_null_model=nan.copy(),
                     sigma_null_is_limit=np.zeros(len(e), bool))
    meta = dict(far=far, aperture_diameter=aperture_diameter, search=(lo, hi), primary_east=centre[0],
                primary_north=centre[1], g_mag=g_mag, null_table=None)
    if table is None:
        warnings.warn('No null table matches these reconstruction settings, so the null-star threshold '
                      'columns are NaN. Shipped tables: default settings with psf="none" or "empirical".',
                      stacklevel=2)
    elif g_mag is None or not np.isfinite(g_mag):
        warnings.warn('Unknown host G magnitude: pass g_mag= for the null-star threshold.', stacklevel=2)
        table = None
    if table is not None:
        edges = table['g_edges']
        b = int(np.clip(np.searchsorted(edges, g_mag, side='right')-1, 0, len(edges)-2))
        if not edges[0] <= g_mag < edges[-1]:
            warnings.warn(f'G = {g_mag:.2f} is outside the null table ({edges[0]:g}-{edges[-1]:g}); '
                          f'using the {edges[b]:g}-{edges[b+1]:g} bin.', stacklevel=2)
        in_bin = (table['g'] >= edges[b]) & (table['g'] < edges[b+1])
        if not in_bin.any():
            warnings.warn(f'The null table has no stars with G {edges[b]:g}-{edges[b+1]:g}.', stacklevel=2)
            table = None
    if table is not None:
        seps = table['separations']
        for i, r in enumerate(rho):
            j = int(np.argmin(np.abs(seps-r)))
            if abs(seps[j]-r) > np.diff(seps).max():
                continue                        # outside the calibrated separations
            null = table['maxima'][in_bin, j].astype(float)
            null_cols['threshold'][i] = np.quantile(null, 1-far, method='higher')
            p_emp, p_mod, limit = null_pvalues(score[i], null)
            null_cols['p_null'][i], null_cols['p_null_model'][i] = p_emp, p_mod
            null_cols['sigma_null_is_limit'][i] = limit
        meta.update(null_table=dict(g_bin=(float(edges[b]), float(edges[b+1])), n_null=int(in_bin.sum()),
                                    notes=table.get('notes', '')))
    threshold = null_cols['threshold']
    with np.errstate(divide='ignore', invalid='ignore'):
        columns.update(threshold=threshold, delta_g_limit=-2.5*np.log10(threshold),
                       detected=np.isfinite(threshold) & (score > threshold),
                       p_null=null_cols['p_null'], sigma_null=norm.isf(null_cols['p_null']),
                       p_null_model=null_cols['p_null_model'], sigma_null_model=norm.isf(null_cols['p_null_model']),
                       sigma_null_is_limit=null_cols['sigma_null_is_limit'])
    result = Table(columns, meta=meta)
    for name in ('east', 'north', 'separation'):
        result[name].unit = 'arcsec'
    result['pa'].unit = 'deg'
    for name in result.colnames:
        if result[name].dtype.kind == 'f':
            result[name].format = '.4g'
    result.sort('flux_ratio', reverse=True)
    return result
