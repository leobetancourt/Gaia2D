"""Shared PSF models and their across-scan-integrated AL profiles.

``gaussian`` and ``moffat`` are circular PSFs set by a FWHM. ``gaia`` is a
physical model of the Gaia optics and detector (``GaiaLSFModel``), anisotropic
in AL/AC and normalised to unit integral over the full plane: it supports the
1D LSF methods (``lsf``, ``sampled_lsf``) but not the sky-plane image kernels.
"""

import numpy as np
from dataclasses import (
    dataclass,
    field,
)
from functools import (
    lru_cache,
)
from gaia2d.instrument.noise import (
    CCD_EXPOSURE_TIME_S,
    DEFAULT_BACKGROUND_PER_SAMPLE,
    DEFAULT_CALIB_FLOOR,
    DEFAULT_SOURCE_SHOT_GAIN,
    GAIA_AF_READ_NOISE_E,
    sample_ccd_flux,
)
from pathlib import (
    Path,
)
from scipy.optimize import (
    brentq,
)
from scipy.special import (
    betainc,
    erf,
    gammaln,
)
from typing import (
    Optional,
)


DEFAULT_PSF_MODEL = "moffat"
DEFAULT_MOFFAT_BETA = 3.5
EUCLID_FWHM_ARCSEC = .16
GAIA_FWHM_ARCSEC = .1
LSF_TEMPLATE_VERSION = 1
_QUAD_X, _QUAD_W = np.polynomial.legendre.leggauss(32)
_trapz = getattr(np, "trapezoid", None) or np.trapz
PSF_MODELS = ("gaussian", "moffat", "gaia")


@dataclass(frozen=True)
class PSFConfig:
    model: str = DEFAULT_PSF_MODEL
    beta: float = DEFAULT_MOFFAT_BETA
    gaia: Optional["GaiaLSFModel"] = None   # model == "gaia" only; default GaiaLSFModel()

    def __post_init__(self):
        object.__setattr__(self, "model", str(self.model).lower())
        if self.model not in PSF_MODELS:
            raise ValueError("PSF model must be 'gaussian', 'moffat' or 'gaia'")
        if not np.isfinite(self.beta) or self.beta <= 1:
            raise ValueError("Moffat beta must exceed 1 for a normalizable 2D PSF")
        if self.model == "gaia" and self.gaia is None:
            object.__setattr__(self, "gaia", default_gaia_model())
        elif self.model != "gaia" and self.gaia is not None:
            raise ValueError("A GaiaLSFModel can only be given with model='gaia'")

    def _circular_only(self, what):
        if self.model == "gaia":
            raise NotImplementedError(
                f"{what} is not defined for the 'gaia' PSF: it is anisotropic in AL/AC, so a "
                "sky-plane kernel depends on the scan angle. Use GaiaLSFModel.psf in AL/AC pixels.")

    @staticmethod
    def _positive(value, name):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
        return float(value)

    def scale(self, fwhm):
        self._circular_only("scale")
        fwhm = self._positive(fwhm, "FWHM")
        if self.model == "gaussian":
            return fwhm / np.sqrt(8 * np.log(2))
        return fwhm / (2 * np.sqrt(np.expm1(np.log(2) / self.beta)))

    def kernel(self, fwhm_arcsec, pixel_scale_arcsec, truncate=None):
        """Unit-sum sampled 2D kernel; same truncation as the VIS notebook."""
        self._circular_only("kernel")
        scale = self.scale(fwhm_arcsec) / self._positive(pixel_scale_arcsec, "Pixel scale")
        truncate = (4. if self.model == "gaussian" else 6.) if truncate is None else truncate
        radius = max(1 if self.model == "gaussian" else 2,
                     int(np.ceil(self._positive(truncate, "Truncation") * scale)))
        y, x = np.mgrid[-radius:radius+1, -radius:radius+1]
        r2 = (x*x + y*y) / scale**2
        values = np.exp(-.5*r2) if self.model == "gaussian" else (1+r2)**(-self.beta)
        return values / values.sum()

    def density(self, east, north, fwhm_arcsec):
        """Continuous 2D PSF with unit integral over the full sky plane."""
        self._circular_only("density")
        scale = self.scale(fwhm_arcsec)
        r2 = (np.asarray(east)**2 + np.asarray(north)**2) / scale**2
        if self.model == "gaussian":
            return np.exp(-.5*r2) / (2*np.pi*scale**2)
        return (self.beta-1) * (1+r2)**(-self.beta) / (np.pi*scale**2)

    def lsf(self, eta, fwhm_arcsec, ac_window_arcsec=None, ac_center_arcsec=0.):
        """Integrate the normalized 2D PSF over AC, rather than taking a slice.

        A projected Moffat has exponent beta-1/2, not beta. Finite AC windows
        retain the corresponding fraction of the PSF; no AL normalization here.
        For ``gaia`` the FWHM is ignored (set by the optics) and the profile is
        not pixel-integrated; units are flux fraction per arcsec.
        """
        eta = np.asarray(eta, float)
        if self.model == "gaia":
            return self.gaia.lsf_arcsec(eta, ac_window_arcsec, ac_center_arcsec)
        scale = self.scale(fwhm_arcsec)
        half_ac = None if ac_window_arcsec is None else self._positive(ac_window_arcsec, "AC window") / 2
        if self.model == "gaussian":
            values = np.exp(-.5*(eta/scale)**2) / (np.sqrt(2*np.pi)*scale)
            return values if half_ac is None else values * .5 * (
                erf((half_ac-ac_center_arcsec)/(np.sqrt(2)*scale))
                - erf((-half_ac-ac_center_arcsec)/(np.sqrt(2)*scale)))
        a = 1 + (eta / scale)**2
        coefficient = np.exp(gammaln(self.beta-.5)-gammaln(self.beta-1)) / (np.sqrt(np.pi)*scale)
        values = coefficient * a**(.5-self.beta)
        if half_ac is not None:
            def primitive(z):
                return np.sign(z) * betainc(.5, self.beta-.5, z*z/(scale**2*a + z*z))
            values = values * .5 * (primitive(half_ac-ac_center_arcsec) - primitive(-half_ac-ac_center_arcsec))
        return values

    def sampled_lsf(self, eta_edges, fwhm_arcsec, ac_window_arcsec=None, normalize=None):
        """Flux per AL bin, integrated over both AL width and the AC window.

        ``normalize=None`` uses the model's convention: the legacy circular
        models rescale the window to unit sum; ``gaia`` does not, so the bins
        hold the true fraction of a unit-integral PSF (flux outside the window
        is lost) and ``phot_g_mean_flux * bins`` are the expected sample fluxes.
        """
        if normalize is None:
            normalize = self.model != "gaia"
        edges = np.asarray(eta_edges, float)
        if edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
            raise ValueError("AL edges must be finite and strictly increasing")
        scale = None if self.model == "gaia" else self.scale(fwhm_arcsec)
        if self.model == "gaia":
            centers, half_widths = .5*(edges[:-1]+edges[1:]), .5*np.diff(edges)
            eta = centers[:, None] + half_widths[:, None]*_QUAD_X
            values = half_widths * (self.lsf(eta, fwhm_arcsec, ac_window_arcsec) @ _QUAD_W)
        elif self.model == "gaussian":
            values = .5*np.diff(erf(edges / (np.sqrt(2)*scale)))
            if ac_window_arcsec is not None:
                values *= erf(self._positive(ac_window_arcsec, "AC window") / (2*np.sqrt(2)*scale))
        else:
            centers, half_widths = .5*(edges[:-1]+edges[1:]), .5*np.diff(edges)
            eta = centers[:, None] + half_widths[:, None]*_QUAD_X
            values = half_widths * (self.lsf(eta, fwhm_arcsec, ac_window_arcsec) @ _QUAD_W)
        if normalize:
            total = values.sum()
            if not np.isfinite(total) or total <= 0:
                raise ValueError("PSF has no flux in AL window")
            values = values / total
        return values


# ---------------------------------------------------------------------------
# Physical Gaia PSF: rectangular-pupil diffraction + detector + pedestal halo
# ---------------------------------------------------------------------------
FOCAL_LENGTH_M = 35.0
AL_PIXEL_M, AC_PIXEL_M = 10e-6, 30e-6
APERTURE_AL_M, APERTURE_AC_M = 1.45, 0.50
AL_PIXEL_ARCSEC = np.degrees(AL_PIXEL_M / FOCAL_LENGTH_M) * 3600   # 0.0589"
AC_PIXEL_ARCSEC = np.degrees(AC_PIXEL_M / FOCAL_LENGTH_M) * 3600   # 0.1768"
GAIA_AC_WINDOW_ARCSEC = 2.12
_HC_OVER_K_NM_K = 1.4387769e7   # hc/k in nm K
_LAMBDA_NM = np.linspace(330, 1050, 145)


def g_band_response(lam_nm):
    """Approximate Gaia G response (330-1050 nm): blue cut-on near 400 nm,
    flat through the optical, then a falling CCD QE to zero at 1050 nm.
    Replace with the published passband for colour-accurate work."""
    lam = np.asarray(lam_nm, float)
    blue = 1 / (1 + np.exp(-(lam - 400.) / 18.))
    red = np.clip((1050. - lam) / (1050. - 700.), 0, 1) ** 1.2
    return np.where((lam >= 330) & (lam <= 1050), blue * red, 0.)


def photon_spectrum(lam_nm, teff):
    """Detected photon rate per nm for a blackbody of ``teff`` (arbitrary norm)."""
    lam = np.asarray(lam_nm, float)
    return g_band_response(lam) * lam**-4 / np.expm1(_HC_OVER_K_NM_K / (lam * teff))


def nu_eff_from_teff(teff, lam_nm=None):
    """Photon-weighted mean inverse wavelength [um^-1], as in Rowell et al. (2021)."""
    lam = np.linspace(330, 1050, 721) if lam_nm is None else lam_nm
    w = photon_spectrum(lam, teff)
    return _trapz(w * 1e3 / lam, lam) / _trapz(w, lam)


def teff_from_nu_eff(nu_eff):
    """Blackbody temperature with the given nu_eff (approximate passband; T is
    only a device for building a spectrum, not a reliable stellar T_eff)."""
    lo, hi = 2000., 50000.
    nlo, nhi = nu_eff_from_teff(lo), nu_eff_from_teff(hi)
    if not nlo <= nu_eff <= nhi:
        raise ValueError(f"nu_eff must be in [{nlo:.3f}, {nhi:.3f}] um^-1 for this passband")
    return brentq(lambda t: nu_eff_from_teff(t) - nu_eff, lo, hi)


def _rect_pupil_lsf(pupil_m, pixel_m, lam_nm, weights, sigma_pix, boxes_pix,
                    halo_sigma_pix=0., n=2**15, du=1/16):
    """1D LSF in pixel units from its OTF, on a periodic grid of +-n*du/2 pixels.

    Pupil OTF (triangle, cutoff D/lambda) averaged over the photon ``weights``,
    times sinc(f*w) for each detector box width w, times Gaussian blurs
    (``sigma_pix`` diffusion, ``halo_sigma_pix`` scattered light). Every factor
    is 1 at f = 0, so the LSF integrates to exactly 1 over the grid period.
    """
    f = np.fft.fftfreq(n, du)                                   # cycles / pixel
    f_cut = pupil_m * (pixel_m / FOCAL_LENGTH_M) / (lam_nm * 1e-9)
    weights = np.asarray(weights, float) / np.sum(weights)
    otf = np.zeros(n)
    for fc, w in zip(f_cut, weights):
        otf += w * np.clip(1 - np.abs(f) / fc, 0, None)
    for width in boxes_pix:
        if width > 0:
            otf *= np.sinc(f * width)
    otf *= np.exp(-2 * (np.pi * f) ** 2 * (sigma_pix ** 2 + halo_sigma_pix ** 2))
    lsf = np.fft.fftshift(np.fft.ifft(otf).real) / du
    u = (np.arange(n) - n // 2) * du
    return u, lsf


@dataclass(frozen=True)
class GaiaLSFModel:
    """Physical Gaia PSF: diffraction core plus a broad, nearly flat pedestal.

        P(u, v) = (1 - f) * D_AL(u) D_AC(v)  +  f * H_AL(u) H_AC(v)

    u, v are AL and AC pixel coordinates (AL 10 um = 58.9 mas, AC 30 um =
    176.8 mas). D is polychromatic Fraunhofer diffraction by the rectangular
    1.45 m x 0.50 m pupil, averaged over a blackbody x approximate G passband
    with the given ``nu_eff``, through the detector MTF (TDI box, AC smear box,
    charge-diffusion Gaussian; optionally the 1-pixel box). H is D convolved
    with a wide isotropic Gaussian (``halo_sigma_arcsec``): a pedestal that is
    nearly flat over the 18 x 12 pixel window. P integrates to exactly 1 over
    the plane, so a source's model is ``phot_g_mean_flux * P`` and the flux
    falling outside a window is lost.

    The pedestal fraction is ``halo_frac``; if ``wfe_rms_nm`` is given instead
    it follows Marechal per wavelength, f = 1 - exp[-(2 pi wfe / lambda)^2].

    Parameters
    nu_eff            photon-weighted inverse wavelength [um^-1] (DR3: 1.24-1.72)
    sigma_al_pix      charge-diffusion Gaussian, AL pixels
    sigma_ac_pix      charge-diffusion Gaussian, AC pixels
    tdi_smear_pix     AL box from discrete TDI charge transfer (assumed 1/4 pixel)
    ac_smear_pix      AC box from AC motion during integration, |AC rate| * 4.42 s
    halo_frac         fraction of the flux in the pedestal
    halo_sigma_arcsec pedestal Gaussian sigma (isotropic on the sky)
    wfe_rms_nm        optional: chromatic pedestal fraction from rms wavefront error

    Defaults are the values tuned by hand against Rowell et al. (2021) Fig. 4
    in gaia_psf.ipynb (2026-10-20): nu_eff 1.3, sigma_ac 1.5 and ac_smear 2 to
    elongate the core across scan, pedestal 20% with sigma 1.5". That figure only constrains the level
    inside the window (~ halo_frac / (2 pi sigma_AL sigma_AC) per pixel); the
    split between halo_frac and halo_sigma_arcsec, and hence how much flux the
    window loses, is not constrained by it.
    """
    nu_eff: float = 1.3
    sigma_al_pix: float = 0.2
    sigma_ac_pix: float = 1.5
    tdi_smear_pix: float = 0.25
    ac_smear_pix: float = 2.0
    halo_frac: float = 0.2
    halo_sigma_arcsec: float = 1.5
    wfe_rms_nm: Optional[float] = None
    pupil_al_m: float = APERTURE_AL_M
    pupil_ac_m: float = APERTURE_AC_M
    _grids: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self):
        if not 0 <= self.halo_frac < 1:
            raise ValueError("halo_frac must be in [0, 1)")
        if self.wfe_rms_nm is not None and not (np.isfinite(self.wfe_rms_nm) and self.wfe_rms_nm >= 0):
            raise ValueError("wfe_rms_nm must be finite and nonnegative")
        for name in ("sigma_al_pix", "sigma_ac_pix", "tdi_smear_pix", "ac_smear_pix", "halo_sigma_arcsec"):
            if not (np.isfinite(getattr(self, name)) and getattr(self, name) >= 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        teff = teff_from_nu_eff(self.nu_eff)
        lam = _LAMBDA_NM
        w = photon_spectrum(lam, teff)
        w = w / w.sum()
        if self.wfe_rms_nm is None:
            scattered = np.full_like(lam, self.halo_frac)
        else:
            scattered = 1 - np.exp(-(2 * np.pi * self.wfe_rms_nm / lam) ** 2)
        w_core, w_halo = w * (1 - scattered), w * scattered
        frac = float(w_halo.sum())
        for axis, pupil, pix_m, pix_arcsec, sig, smear in (
                ("al", self.pupil_al_m, AL_PIXEL_M, AL_PIXEL_ARCSEC, self.sigma_al_pix, self.tdi_smear_pix),
                ("ac", self.pupil_ac_m, AC_PIXEL_M, AC_PIXEL_ARCSEC, self.sigma_ac_pix, self.ac_smear_pix)):
            for comp, weights, halo_sig in (("core", w_core if frac < 1 else w, 0.),
                                            ("halo", w_halo if frac > 0 else w,
                                             self.halo_sigma_arcsec / pix_arcsec)):
                for pixel_integrated in (False, True):
                    boxes = (smear, 1.) if pixel_integrated else (smear,)
                    self._grids[axis, comp, pixel_integrated] = _rect_pupil_lsf(
                        pupil, pix_m, lam, weights, sig, boxes, halo_sigma_pix=halo_sig)
                u, lsf = self._grids[axis, comp, False]
                du = u[1] - u[0]
                self._grids[axis, comp, "cdf"] = (u, np.cumsum(lsf) * du - .5 * lsf * du)
        self._grids["teff"] = teff
        self._grids["halo_frac"] = frac

    @property
    def teff(self):
        """Blackbody temperature used to build the ``nu_eff`` spectrum."""
        return self._grids["teff"]

    @property
    def scattered_frac(self):
        """Fraction of the flux in the pedestal (spectrum-averaged)."""
        return self._grids["halo_frac"]

    def _eval(self, axis, comp, x, pixel_integrated):
        u, lsf = self._grids[axis, comp, pixel_integrated]
        return np.interp(np.asarray(x, float), u, lsf, left=0., right=0.)

    def _mix(self, values):
        f = self.scattered_frac
        return (1 - f) * values("core") + f * values("halo")

    def al_lsf(self, u_pix, pixel_integrated=True):
        """AL LSF per AL pixel, integrated over all AC. ``pixel_integrated``
        includes the 1-pixel box: the flux fraction a pixel centred at u records."""
        return self._mix(lambda c: self._eval("al", c, u_pix, pixel_integrated))

    def ac_lsf(self, v_pix, pixel_integrated=True):
        """AC LSF per AC pixel, integrated over all AL."""
        return self._mix(lambda c: self._eval("ac", c, v_pix, pixel_integrated))

    def psf(self, u_pix, v_pix, pixel_integrated=True):
        """2D PSF per pixel (one AL x AC cell) on the grid u_pix (AL) x v_pix (AC).
        Returns shape (len(v_pix), len(u_pix)), AC along rows."""
        return self._mix(lambda c: np.outer(self._eval("ac", c, v_pix, pixel_integrated),
                                            self._eval("al", c, u_pix, pixel_integrated)))

    def _cdf(self, comp, x):
        """Exact integral from -inf to x of the linearly interpolated AC LSF."""
        u, cdf = self._grids["ac", comp, "cdf"]
        lsf = self._grids["ac", comp, False][1]
        du = u[1] - u[0]
        x = np.clip(np.asarray(x, float), u[0], u[-1] - 1e-9 * du)
        i = np.floor((x - u[0]) / du).astype(int)
        t = x - u[i]
        return cdf[i] + lsf[i] * t + .5 * (lsf[i + 1] - lsf[i]) * t * t / du

    def _window(self, comp, ac_offset, ac_window_arcsec):
        half = ac_window_arcsec / 2 / AC_PIXEL_ARCSEC
        c = np.asarray(ac_offset, float) / AC_PIXEL_ARCSEC
        return self._cdf(comp, c + half) - self._cdf(comp, c - half)

    def ac_window_fraction(self, ac_offset=0., ac_window_arcsec=GAIA_AC_WINDOW_ARCSEC):
        """Fraction of the flux inside an AC window whose centre is ``ac_offset`` arcsec away."""
        return self._mix(lambda c: self._window(c, ac_offset, ac_window_arcsec))

    def al_lsf_in_window(self, u_pix, ac_offset=0., ac_window_arcsec=GAIA_AC_WINDOW_ARCSEC,
                         pixel_integrated=False):
        """AL LSF per AL pixel of the flux inside the AC window (core and pedestal
        truncated separately). ``ac_window_arcsec=None`` integrates over all AC."""
        if ac_window_arcsec is None:
            return self.al_lsf(u_pix, pixel_integrated)
        return self._mix(lambda c: self._eval("al", c, u_pix, pixel_integrated)
                         * self._window(c, ac_offset, ac_window_arcsec))

    def lsf_arcsec(self, eta_arcsec, ac_window_arcsec=None, ac_center_arcsec=0.):
        """Not pixel-integrated AL LSF in flux fraction per arcsec (``PSFConfig.lsf``)."""
        return self.al_lsf_in_window(np.asarray(eta_arcsec, float) / AL_PIXEL_ARCSEC,
                                     ac_center_arcsec, ac_window_arcsec) / AL_PIXEL_ARCSEC

    def fwhm_pix(self, axis="al", pixel_integrated=True):
        u = self._grids[axis, "core", pixel_integrated][0]
        lsf = self._mix(lambda c: self._eval(axis, c, u, pixel_integrated))
        half, i = lsf.max() / 2, np.argmax(lsf)
        right = i + np.argmax(lsf[i:] < half)           # first sample below half max
        left = i - np.argmax(lsf[i::-1] < half)
        xr = np.interp(half, [lsf[right], lsf[right - 1]], [u[right], u[right - 1]])
        xl = np.interp(half, [lsf[left], lsf[left + 1]], [u[left], u[left + 1]])
        return xr - xl


@lru_cache(maxsize=1)
def default_gaia_model():
    return GaiaLSFModel()

# Digitized empirical effective AL line-spread functions.
def _reference_directory():
    return Path(__file__).resolve().parent / 'reference'


ROWELL_LSF_PATH = _reference_directory() / 'rowell2021_fig11_lsf.csv'


class RowellLSF:
    def __init__(self, path=ROWELL_LSF_PATH, fov=1):
        from gaia2d.instrument.noise import CCD_EXPOSURE_TIME_S
        from gaia2d.instrument.noise import DEFAULT_BACKGROUND_PER_SAMPLE
        from gaia2d.instrument.noise import DEFAULT_CALIB_FLOOR
        from gaia2d.instrument.noise import DEFAULT_SOURCE_SHOT_GAIN
        from gaia2d.instrument.noise import GAIA_AF_READ_NOISE_E
        from gaia2d.instrument.noise import sample_ccd_flux

        self.path = Path(path)
        self.fov = fov
        data = np.genfromtxt(self.path, delimiter=',', names=True)
        data = data[data['fov'] == fov]
        self.nu_grid = np.unique(data['nu_eff'])
        if self.nu_grid.size < 2:
            raise ValueError(f'No colour grid for FOV {fov}')
        self.curves = [np.sort(data[data['nu_eff'] == nu], order='al_pix') for nu in self.nu_grid]
        self.input_integrals = []
        for curve in self.curves:
            if not np.all(np.diff(curve['al_pix']) > 0) or not np.all(np.isfinite(curve['lsf'])):
                raise ValueError('LSF curves must have ordered positions and finite values')
            area = float(np.trapz(curve['lsf'], curve['al_pix']))
            if not np.isfinite(area) or area <= 0:
                raise ValueError('LSF curves must have positive finite integrals')
            self.input_integrals.append(area)
            curve['lsf'] /= area

    def evaluate(self, al_pix, nu_eff=1.55):
        from gaia2d.instrument.noise import CCD_EXPOSURE_TIME_S
        from gaia2d.instrument.noise import DEFAULT_BACKGROUND_PER_SAMPLE
        from gaia2d.instrument.noise import DEFAULT_CALIB_FLOOR
        from gaia2d.instrument.noise import DEFAULT_SOURCE_SHOT_GAIN
        from gaia2d.instrument.noise import GAIA_AF_READ_NOISE_E
        from gaia2d.instrument.noise import sample_ccd_flux

        if not np.isfinite(nu_eff) or not self.nu_grid[0] <= nu_eff <= self.nu_grid[-1]:
            raise ValueError('nu_eff is outside the digitized range [1.24, 1.72]')
        upper = int(np.clip(np.searchsorted(self.nu_grid, nu_eff), 1, len(self.nu_grid)-1))
        lower = upper-1
        fraction = (nu_eff-self.nu_grid[lower])/(self.nu_grid[upper]-self.nu_grid[lower])
        lo, hi = self.curves[lower], self.curves[upper]
        return ((1-fraction)*np.interp(al_pix, lo['al_pix'], lo['lsf'], left=0., right=0.)
                + fraction*np.interp(al_pix, hi['al_pix'], hi['lsf'], left=0., right=0.))

    def expected_profiles(self, east, north, flux, angles, *, nu_eff=1.55,
                          n_al=18, delta_eta=.059, ac_window_arcsec=2.12):
        from gaia2d.instrument.noise import CCD_EXPOSURE_TIME_S
        from gaia2d.instrument.noise import DEFAULT_BACKGROUND_PER_SAMPLE
        from gaia2d.instrument.noise import DEFAULT_CALIB_FLOOR
        from gaia2d.instrument.noise import DEFAULT_SOURCE_SHOT_GAIN
        from gaia2d.instrument.noise import GAIA_AF_READ_NOISE_E
        from gaia2d.instrument.noise import sample_ccd_flux

        east, north, flux = [np.atleast_1d(np.asarray(v, float)) for v in (east, north, flux)]
        if east.shape != north.shape or east.shape != flux.shape or east.ndim != 1:
            raise ValueError('Source positions and fluxes must be equal-length 1D arrays')
        if not np.all(np.isfinite([east, north, flux])) or np.any(flux < 0) or not len(flux):
            raise ValueError('Source arrays must be finite with nonnegative flux')
        angles = np.atleast_1d(np.asarray(angles, float))
        if not angles.size or angles.ndim != 1 or not np.all(np.isfinite(angles)):
            raise ValueError('Angles must be finite, in radians north through east')
        if n_al < 2 or int(n_al) != n_al or not np.isfinite(delta_eta) or delta_eta <= 0:
            raise ValueError('Invalid AL sampling')
        # Figure 11 is an effective response for one native AL pixel.
        if not np.isclose(delta_eta, .059, rtol=0, atol=1e-10):
            raise ValueError('Digitized effective LSF requires native 0.059 arcsec AL samples')
        nu = np.broadcast_to(np.asarray(nu_eff, float), flux.shape)
        eta = (np.arange(n_al)-(n_al-1)/2)*delta_eta
        profiles = np.zeros((len(angles), n_al))
        for j, psi in enumerate(angles):
            source_eta = east*np.sin(psi)+north*np.cos(psi)
            source_ac = east*np.cos(psi)-north*np.sin(psi)
            for k in range(len(flux)):
                if ac_window_arcsec is not None and abs(source_ac[k]) > ac_window_arcsec/2:
                    continue
                profiles[j] += flux[k]*self.evaluate((eta-source_eta[k])/.059, nu[k])
        return profiles

    def simulate(self, east, north, flux, angles, *, n_ccd=8, rng=None,
                 exposure_time_s=CCD_EXPOSURE_TIME_S, background=DEFAULT_BACKGROUND_PER_SAMPLE,
                 read_noise=GAIA_AF_READ_NOISE_E, add_noise=True, subtract_background=True,
                 source_shot_gain=DEFAULT_SOURCE_SHOT_GAIN, calib_floor=DEFAULT_CALIB_FLOOR,
                 **profile_options):
        from gaia2d.instrument.noise import CCD_EXPOSURE_TIME_S
        from gaia2d.instrument.noise import DEFAULT_BACKGROUND_PER_SAMPLE
        from gaia2d.instrument.noise import DEFAULT_CALIB_FLOOR
        from gaia2d.instrument.noise import DEFAULT_SOURCE_SHOT_GAIN
        from gaia2d.instrument.noise import GAIA_AF_READ_NOISE_E
        from gaia2d.instrument.noise import sample_ccd_flux

        expected = self.expected_profiles(east, north, flux, angles, **profile_options)
        scans = np.stack([sample_ccd_flux(
            p, n_ccd=n_ccd, rng=rng, exposure_time_s=exposure_time_s,
            background=background, read_noise=read_noise, add_noise=add_noise,
            subtract_background=subtract_background, source_shot_gain=source_shot_gain,
            calib_floor=calib_floor)[0] for p in expected])
        return scans, expected


# Figure 4 supplies illustrative mean G0 models, not calibrated colour families.
from scipy.interpolate import RegularGridInterpolator
PSF2D_DIRECTORY = _reference_directory() / "rowell2021_fig4"

class MeanPSF2D:
    def __init__(self,fov,directory=PSF2D_DIRECTORY):
        self.path=Path(directory)/f'fov{fov}_g0.npz'
        with np.load(self.path) as a:
            self.al=a['al_pix'].copy();self.ac=a['ac_pix'].copy();self.values=a['value'].copy()
            if int(a['component'])!=0:raise ValueError('Only mean G0 is a standalone PSF.')
        if (self.values.shape!=(len(self.ac),len(self.al)) or not np.isfinite(self.values).all()
                or np.any(self.values<0) or np.any(np.diff(self.al)<=0) or np.any(np.diff(self.ac)<=0)):
            raise ValueError('Invalid positive 2D mean PSF grid.')
        integral=float(np.trapz(np.trapz(self.values,self.al,axis=1),self.ac))
        if not np.isclose(integral,1.,rtol=1e-5):raise ValueError('Mean PSF must have unit saved-support integral.')
        self._pixel=RegularGridInterpolator((self.ac,self.al),self.values,bounds_error=False,fill_value=0.)
        self.offsets=np.arange(12)-5.5
        # The sum is bilinear between the union of shifted knots. Bracket
        # each finite-support edge within 1e-9 detector pixels, preserving its
        # jump to zero without spreading it across an ordinary interpolation cell.
        knots=(self.ac[:,None]-self.offsets[None,:]).ravel()
        edges=(self.ac[[0,-1],None]-self.offsets[None,:]).ravel()
        self.bin_ac=np.unique(np.r_[knots,edges-1.e-9,edges+1.e-9])
        aa,vv=np.meshgrid(self.al,self.bin_ac)
        binned=np.zeros_like(aa)
        for offset in self.offsets:
            binned+=self._pixel(np.column_stack(((vv+offset).ravel(),aa.ravel()))).reshape(aa.shape)
        self._binned=RegularGridInterpolator((self.bin_ac,self.al),binned,bounds_error=False,fill_value=0.)

    def pixel_response(self,u,v):
        u,v=np.broadcast_arrays(u,v)
        return self._pixel(np.column_stack((v.ravel(),u.ravel()))).reshape(u.shape)

    def binned_response(self,u,v):
        u,v=np.broadcast_arrays(u,v)
        return self._binned(np.column_stack((v.ravel(),u.ravel()))).reshape(u.shape)
