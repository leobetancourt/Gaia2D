#!/usr/bin/env python3
"""Build gaia2d/detection/null_maxima.npz: null ring maxima from Euclid-confirmed single stars.

The nulls are the random-box single stars of the Gaia2D research repo (role = null in
epoch_sources.csv: Euclid VIS shows no neighbour within 1 arcsec), with their DR4 epoch images
already downloaded. Each is reconstructed with gaia2d.reconstruct itself, through a prepared cache,
so the nulls match what users get.

The cached catalogue rows have no proper motion, parallax or colour (the archive was unreachable
when the table was built), so motion is always fitted with a zero fallback and the empirical LSF
uses nu_eff = 1.5 for every star.

  python scripts/build_null_table.py reconstruct --sources .../epoch_sources.csv --epochs .../epoch_images \
      --work WORK --psf none [--workers 4] [--limit N]
  python scripts/build_null_table.py table --sources ... --work WORK --psf none empirical
"""
import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gaia2d.tools.archive import COLUMNS   # noqa: E402


def nulls(path):
    return [r for r in csv.DictReader(open(path)) if r['role'] == 'null']


def prepare_cache(cache, row, epochs):
    from astropy.table import MaskedColumn, Table
    sid = int(row['source_id'])
    adql = f'SELECT {COLUMNS} FROM gaiadr4.gaia_source WHERE source_id = {sid}'
    path = cache/'catalogues'/f'{hashlib.sha256(adql.encode()).hexdigest()}.ecsv'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        masked = lambda: MaskedColumn([0.], mask=[True])
        Table(dict(source_id=np.array([sid], np.int64), ra=[float(row['ra'])], dec=[float(row['dec'])],
                   pmra=masked(), pmdec=masked(), parallax=masked(),
                   phot_g_mean_mag=[float(row['phot_g_mean_mag'])], bp_rp=masked(),
                   nu_eff_used_in_astrometry=masked(), pseudocolour=masked(),
                   ipd_frac_multi_peak=[int(float(row['ipd_frac_multi_peak']))])).write(path, format='ascii.ecsv')
    link = cache/'epoch_images'/str(sid)/'epoch_images.xml'
    if not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to((epochs/str(sid)/'epoch_images.xml').resolve())


def one(args):
    """Reconstruct one null, keep only its ring maxima and settings (WORK/PSF/SID.json)."""
    row, epochs, work, psf = args
    import shutil
    import gaia2d
    from gaia2d import detection
    from gaia2d.tools import output
    output.plot_image = lambda *a, **k: None          # nulls need no PNG/PDF
    sid = row['source_id']
    done = work/psf/f'{sid}.json'
    if done.exists():
        return sid, 'cached'
    cache, folder = work/'cache', work/psf/sid
    prepare_cache(cache, row, epochs)
    try:
        rec = gaia2d.reconstruct(int(sid), psf=psf, cache_dir=cache, output_dir=folder)
        maxima = detection.ring_maxima(rec.image, rec.pixel_size, detection.NULL_SEPARATIONS)
        done.write_text(json.dumps(dict(source_id=int(sid), g=float(row['phot_g_mean_mag']),
                                        settings=rec.settings, maxima=maxima.tolist())))
        return sid, 'ok'
    except Exception as exc:                          # recorded, not fatal
        return sid, f'{type(exc).__name__}: {exc}'
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def reconstruct(a):
    rows = nulls(a.sources)[:a.limit]
    a.work.mkdir(parents=True, exist_ok=True)
    log = open(a.work/f'log_{a.psf}.txt', 'a')
    jobs = [(r, a.epochs, a.work, a.psf) for r in rows]
    with ProcessPoolExecutor(a.workers) as pool:
        for i, (sid, status) in enumerate(pool.map(one, jobs, chunksize=4)):
            log.write(f'{sid} {status}\n'); log.flush()
            if status not in ('ok', 'cached'):
                print(sid, status, flush=True)
    print('done', len(jobs))


def table(a):
    import gaia2d
    from gaia2d import detection
    tables = []
    for psf in a.psf:
        rows = [json.loads(p.read_text()) for p in sorted((a.work/psf).glob('*.json'))]
        settings = rows[0]['settings']
        keys = [k for k in detection.MATCHED_SETTINGS if k != 'source_id']
        bad = [r['source_id'] for r in rows if any(r['settings'].get(k) != settings.get(k) for k in keys)]
        if bad:
            raise ValueError(f'{psf}: {len(bad)} nulls have different settings')
        t = detection.null_table_from_maxima([r['maxima'] for r in rows], [r['g'] for r in rows], settings,
            source_ids=[r['source_id'] for r in rows],
            notes=(f'{len(rows)} Euclid-confirmed single stars (Gaia2D random-box nulls), reconstructed with '
                   f'gaia2d {gaia2d.__version__}, psf={psf}; nu_eff 1.5 and no catalogue astrometry.'))
        print(psf, 'nulls per G bin:', np.histogram(t['g'], t['g_edges'])[0])
        tables.append(t)
    detection.save_null_tables(tables, a.out)
    print('wrote', a.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('reconstruct')
    r.add_argument('--sources', type=Path, required=True)
    r.add_argument('--epochs', type=Path, required=True)
    r.add_argument('--work', type=Path, required=True)
    r.add_argument('--psf', default='none')
    r.add_argument('--workers', type=int, default=4)
    r.add_argument('--limit', type=int)
    t = sub.add_parser('table')
    t.add_argument('--sources', type=Path, required=True)
    t.add_argument('--work', type=Path, required=True)
    t.add_argument('--psf', nargs='+', default=['none', 'empirical'])
    t.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1]/'gaia2d/detection/null_maxima.npz')
    a = p.parse_args()
    {'reconstruct': reconstruct, 'table': table}[a.cmd](a)
