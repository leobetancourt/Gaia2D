"""Ordered-subsets EM: Richardson-Lucy updates from one group of transits at a time.

Hudson & Larkin (1994), IEEE Trans. Med. Imaging 13, 601. RL is the EM algorithm for
Poisson data; OS-EM applies the same update to subsets of the scans in turn, so one pass
through the data makes as many image updates as there are subsets, for about the cost of
one RL iteration.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_array

from gaia2d.recon.rl import FactoredALProjection


def ordered_subsets(transits, angles, n_subsets):
    """Split rows into subsets of whole transits with balanced scan angles.

    transits: transit identifier of each row; angles: {identifier: scan angle [deg]}.
    Transits are sorted by scan axis (angle modulo 180 deg) and dealt out in turn, so every
    subset spans all directions. Subsets are processed in bit-reversed order, so successive
    ones differ as much as possible. Returns a list of row-index arrays.
    """
    transits = np.asarray(transits)
    ids = sorted(np.unique(transits).tolist(), key=lambda t: (angles[t] % 180., t))
    if not 1 <= n_subsets <= len(ids):
        raise ValueError(f'subsets must be between 1 and the number of transits ({len(ids)}).')
    subset_of = {t: k % n_subsets for k, t in enumerate(ids)}
    label = np.array([subset_of[t] for t in transits.tolist()])
    bits = max(1, int(n_subsets-1).bit_length())
    order = sorted(range(n_subsets), key=lambda k: int(format(k, f'0{bits}b')[::-1], 2))
    return [np.flatnonzero(label == k) for k in order]


def _rows(A, rows):
    """Selected rows of a sparse matrix or factored projection, as (forward, adjoint) functions."""
    if isinstance(A, FactoredALProjection):
        response = csr_array(A.response[rows])
        knots = np.unique(response.indices)         # keep only the AL knots these rows use
        response = csr_array(response[:, knots])
        projection = csr_array(A.projection[knots])
        response_t, projection_t = csr_array(response.T), csr_array(projection.T)
        return lambda x: response @ (projection @ x), lambda y: projection_t @ (response_t @ y)
    matrix = csr_array(csr_array(A)[rows])
    matrix_t = csr_array(matrix.T)
    return lambda x: matrix @ x, lambda y: matrix_t @ y


def OS_EM(F, A, n_side, subsets, n_iter=20, *, smooth_sigma_pix=.75, clip_correction=100., eps=1e-12,
          callback=None):
    """Reconstruct a flat image from samples F = A x with ordered-subsets EM.

    subsets: list of row-index arrays, processed in order. n_iter counts full passes through
    the data. For the rows S of each subset (equation 2 of the paper),

        x_j <- x_j * sum_{t in S} a_tj F_t / (A x)_t / sum_{t in S} a_tj ,

    leaving pixels the subset does not see unchanged. As in Richardson_Lucy, corrections are
    clipped and the image is smoothed after every update, so n_iter passes with n subsets
    correspond to n*n_iter RL iterations, and a single subset holding all rows is exactly RL.
    With noisy data OS-EM does not converge to the RL solution but cycles close to it.
    callback(pass_number, x) is called after each pass.
    Returns (x, info); info['rms'] combines the residuals each subset had just before its update.
    """
    F = np.asarray(F, float)
    if sorted(np.concatenate(subsets).tolist()) != list(range(F.size)):
        raise ValueError('subsets must contain every row exactly once.')
    blocks = []
    covered = np.zeros(A.shape[1], bool)
    for rows in subsets:
        forward, adjoint = _rows(A, rows)
        coverage = adjoint(np.ones(rows.size))
        seen = coverage > 0
        covered |= seen
        blocks.append((F[rows], forward, adjoint, np.where(seen, coverage, 1.), seen))
    x = np.full(A.shape[1], max(F.mean(), eps))
    x[~covered] = 0.
    rms = []
    for iteration in range(n_iter):
        squares = 0.
        for data, forward, adjoint, coverage, seen in blocks:
            model = forward(x)
            squares += float(np.sum((model-data)**2))
            correction = np.where(seen, adjoint(data/np.maximum(model, eps))/coverage, 1.)
            x = x*np.clip(correction, 1/clip_correction, clip_correction)
            if smooth_sigma_pix:
                x = gaussian_filter(x.reshape(n_side, n_side), smooth_sigma_pix).ravel()
            x = np.maximum(x, 0.)
            x[~covered] = 0.
        rms.append(np.sqrt(squares/F.size))
        if callback is not None:
            callback(iteration+1, x)
    return x, dict(n_iter=n_iter, rms=np.array(rms))
