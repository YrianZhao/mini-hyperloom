"""Verify the public phase II tree, then rebuild both windows offline."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from contextlib import chdir

BASE = Path(__file__).resolve().parent


def inventory():
    entries = {}
    for line in (BASE / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        path = BASE / name
        if name in entries or path.resolve() != path or not path.is_relative_to(BASE):
            raise ValueError(f'Unsafe inventory entry {name}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Modified evidence: {name}')
        entries[name] = digest
    found = set()
    for path in BASE.rglob('*'):
        rel = path.relative_to(BASE)
        if '__pycache__' in rel.parts or path.name == '.DS_Store':
            continue
        if path.is_symlink():
            raise ValueError(f'Unexpected link: {rel}')
        if path.is_file() and rel.as_posix() != 'SHA256SUMS':
            found.add(rel.as_posix())
    if found != entries.keys():
        raise ValueError(f'Inventory differs: {sorted(found ^ entries.keys())[:5]}')
    print(f'Phase II inventory: {len(entries)} files', flush=True)
    return entries


def tests():
    suite = unittest.TestLoader().discover('tests')
    results = unittest.TextTestRunner().run(suite)
    if not results.wasSuccessful() or results.skipped:
        raise SystemExit('Incomplete tests')


def run(quick):
    if not __debug__ or sys.version_info[:2] != (3, 12):
        raise SystemExit('Use CPython 3.12 with assertions enabled')
    entries = inventory()
    from analysis_round import offline, render
    from mh2.review import compare_reports
    from pilot_replay import replay
    offline()
    with tempfile.TemporaryDirectory(prefix='mini-hyperloom-') as tmp:
        root = Path(tmp)
        for name in entries:
            if not quick and (name.startswith('night/report/') or name.startswith('pilot/night/report/')):
                continue
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE / name, dest)
        shutil.copytree(root / 'mh2', root / 'pilot/mh2')
        for sub, report, rebuild in [
            ('pilot', 'night/report', replay),
            ('.', 'night/report/final', lambda: render(Path('night/report/final'))),
        ]:
            with chdir(root / sub):
                if not quick:
                    rebuild()
                    total = compare_reports(BASE / sub / report, Path(report))
                    print(f'{sub}: {total} reconstructed reports match byte-for-byte', flush=True)
                tests()
    if inventory() != entries:
        raise RuntimeError('Source tree changed during replay')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true', help='Check files and run tests without rebuilding')
    run(parser.parse_args().quick)
