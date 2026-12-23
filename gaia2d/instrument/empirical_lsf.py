"""Per-window empirical Gaia DR4 AL line-spread functions for the RL operators.

Wraps dr4_lsf (FaintLineResponse, WC1/WC2): the profile of each CCD window depends
on CCD row, AF strip, field of view, detector AC coordinate, epoch, and the source's
colour (nu_eff) and G. Responses are fractions of the total source charge per sample,
tabulated against sample-minus-source AL offset in mas, and already pixel-integrated
(do not convolve with a pixel again).

2D windows, once summed over AC, and gated windows use the ungated WC1 profile.

Usage: lsf = EmpiricalLSF(epoch_table, nu_eff, g); lsf.prepare(profiles);
then pass response_fn=lsf to rl.build_psf_A / build_psf_A_stacked.
"""
import numpy as np

from gaia2d.instrument.dr4_lsf import FaintLineResponse, interpolate
from gaia2d.instrument.epoch_images import transit_year

_RESPONSES = {}


def _response(wc):
    if wc not in _RESPONSES:
        _RESPONSES[wc] = FaintLineResponse(wc)
    return _RESPONSES[wc]


class EmpiricalLSF:
    def __init__(self, table, nu_eff, g, stage=None):
        self.table, self.nu, self.g, self.stage = table, float(nu_eff), float(g), stage
        self._curves = {}

    @staticmethod
    def key(p):
        return int(p['transit_id']), int(p['af'])

    def metadata(self, p):
        row = self.table[int(p['row'])]
        tid, af = int(p['transit_id']), int(p['af'])
        return dict(row=int(row['ccd_row']), ccd=af, fov=1+((tid >> 15) & 3),
                    year=transit_year(tid, row['res_ref_time']),
                    mu=float((tid & 0xfff)+int(row['ac_win_coord'][af])))

    def prepare(self, profiles):
        groups = {}
        for k, p in enumerate(profiles):
            n = np.asarray(p['observed']).shape[-1]
            wc = {12: 'wc2', 18: 'wc1'}.get(n)
            if wc is None:
                raise ValueError(f'No empirical LSF for {n}-sample windows')
            groups.setdefault(wc, []).append(k)
        for wc, ks in groups.items():
            meta = [self.metadata(profiles[k]) for k in ks]
            q = {key: np.array([m[key] for m in meta]) for key in meta[0]}
            n = len(ks)
            response = _response(wc)
            stage = self.stage
            if stage is None and response.requires_ac_geometry():
                # The selected WC1 fit needs each window's AC offset and scan rate, which the
                # collapsed profiles do not carry; fall back to the colour/G + focal-plane +
                # device layers, which do not.
                stage = 'focal_plane'
            curves = response.curves(**q, nu=np.full(n, self.nu), g=np.full(n, self.g), stage=stage)
            for k, c in zip(ks, curves):
                self._curves[self.key(profiles[k])] = (wc, c)
        return self

    def __call__(self, p, offsets_mas):
        wc, c = self._curves[self.key(p)]
        x = np.atleast_2d(offsets_mas)
        return interpolate(_response(wc).grid, np.broadcast_to(c, (x.shape[0], c.size)), x)
