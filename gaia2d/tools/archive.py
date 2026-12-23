"""Query, download and cache Gaia DR4 catalogue rows and epoch images."""
import hashlib
import os
from pathlib import Path

import numpy as np
from astropy.table import Table, unique, vstack

from gaia2d.instrument import epoch_images


# nu_eff_used_in_astrometry (5-parameter solutions) or pseudocolour (6-parameter) sets the LSF colour.
COLUMNS = ('source_id, ra, dec, pmra, pmdec, parallax, phot_g_mean_mag, bp_rp, nu_eff_used_in_astrometry, '
           'pseudocolour, ipd_frac_multi_peak')


def default_cache_dir():
    return Path(os.environ.get('XDG_CACHE_HOME', Path.home()/'.cache'))/'gaia2d'


def write_table(table, path):
    """Write an ECSV through a temporary file, so an interruption leaves no partial table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial')
    table.write(temporary, format='ascii.ecsv', overwrite=True)
    temporary.replace(path)


def validate_catalogue(table):
    if not len(table):
        raise ValueError('No matching Gaia DR4 sources returned.')
    ids = table['source_id']
    if ids.dtype.kind not in 'iu' or np.ma.getmaskarray(ids).any():
        raise ValueError('Catalogue source IDs must be unmasked integers.')
    for key in ('ra', 'dec'):
        if not np.isfinite(np.ma.asarray(table[key], dtype=float).filled(np.nan)).all():
            raise ValueError('Catalogue has missing/nonfinite source positions.')


class Archive:
    """Gaia archive access behind a local cache. Connects only when something is missing."""

    def __init__(self, cache_dir=None, *, refresh=False, login=False, credentials_file=None):
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        self.refresh = refresh
        self.login = login
        self.credentials_file = credentials_file
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from astroquery.gaia import GaiaClass
            client = GaiaClass(show_server_messages=False)
            client.ROW_LIMIT = -1
            if self.login or self.credentials_file:
                client.login(credentials_file=str(self.credentials_file) if self.credentials_file else None)
            self._client = client
        return self._client

    def query(self, adql):
        path = self.cache_dir/'catalogues'/f'{hashlib.sha256(adql.encode()).hexdigest()}.ecsv'
        if path.exists() and not self.refresh:
            table = Table.read(path, format='ascii.ecsv')
        else:
            print('Querying Gaia DR4 catalogue …', flush=True)
            table = self.client.launch_job_async(adql, dump_to_file=False).get_results()
            # Empty cones are legitimate; the exact-ID query is checked by its caller.
            if len(table):
                validate_catalogue(table)
            write_table(table, path)
        if len(table):
            validate_catalogue(table)
        return table

    def select_sources(self, source_id, radius=None):
        """Return (all sources to fit, target row); ``radius`` in arcsec selects a cone."""
        target = self.query(f'SELECT {COLUMNS} FROM gaiadr4.gaia_source '
                            f'WHERE source_id = {source_id}')
        validate_catalogue(target)
        if len(target) != 1 or int(target['source_id'][0]) != source_id:
            raise ValueError('Exact DR4 source lookup did not return the requested identifier.')
        if radius is None:
            return target, target[0]
        ra, dec = float(target['ra'][0]), float(target['dec'][0])
        neighbours = self.query(f'SELECT {COLUMNS} FROM gaiadr4.gaia_source '
            "WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {ra:.17g}, {dec:.17g}, {radius/3600:.17g}))")
        sources = unique(vstack([target, neighbours], metadata_conflicts='silent'), keys='source_id')
        return sources, target[0]

    def epoch_table(self, source_id, ra, dec):
        """Return (validated epoch-image table, SHA-256 of its cached file)."""
        cache = self.cache_dir/'epoch_images'/str(source_id)/'epoch_images.xml'
        refresh = self.refresh
        table = None
        if cache.exists() and not refresh:
            try:
                table, _ = epoch_images.load_epoch_table(None, source_id, ra, dec, cache)
            except (ValueError, OSError, KeyError, TypeError):
                print(f'Replacing invalid epoch cache for {source_id}', flush=True)
                refresh = True
        if table is None:
            print(f'Downloading epoch images for {source_id} …', flush=True)
            table, _ = epoch_images.load_epoch_table(self.client, source_id, ra, dec, cache, refresh=refresh)
        return table, hashlib.sha256(cache.read_bytes()).hexdigest()
