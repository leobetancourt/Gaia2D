"""Shared constants, coordinates and file hashes."""

import hashlib
from pathlib import Path

import numpy as np

ARCSEC_PER_RAD = 180./np.pi*3600


def basis(ra_deg, dec_deg):
    ra,dec=np.deg2rad([ra_deg,dec_deg])
    return (np.array([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)]),
            np.array([-np.sin(ra),np.cos(ra),0.]),
            np.array([-np.sin(dec)*np.cos(ra),-np.sin(dec)*np.sin(ra),np.cos(dec)]))


def sky_vectors(coords, ra_deg, dec_deg):
    r,p,q=basis(ra_deg,dec_deg)
    e,n=np.meshgrid(coords,coords)
    v=r[:,None]+p[:,None]*e.ravel()/ARCSEC_PER_RAD+q[:,None]*n.ravel()/ARCSEC_PER_RAD
    return v/np.linalg.norm(v,axis=0)


def local_coordinates(vectors, ra_deg, dec_deg):
    r,p,q=basis(ra_deg,dec_deg)
    denominator=r@vectors
    return (p@vectors)/denominator*ARCSEC_PER_RAD,(q@vectors)/denominator*ARCSEC_PER_RAD


def source_index(sources, source_id):
    source_ids = np.asarray(sources["source_id"])
    matches = np.where(source_ids == source_id)[0]
    if len(matches) == 0:
        matches = np.where(source_ids.astype(str) == str(source_id))[0]
    if len(matches) == 0:
        raise ValueError(f"source_id {source_id} was not found")
    if len(matches) > 1:
        raise ValueError(f"source_id {source_id} appears multiple times")
    return matches[0]


def file_hash(path, algorithm='sha256'):
    digest = hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()
