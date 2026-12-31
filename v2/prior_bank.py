"""Rebuild two full pilot banks from the previously sealed receipts, no GPU reuse in costs."""
from pathlib import Path
import shutil,tempfile,os
from mh2.common import read,write,digest
from mh2.measure import check_receipt
from mh2.bank import calibration,freeze_bank
from mh2.design import persist

ARCHIVE=Path('prior4/night')

def rebuild():
    # The pilot is counted once. Only its two 4B queues enter this comparison.
    for part in ('jobs', 'packets', 'plans', 'runs'):
        source = Path('pilot/night') / part
        target = ARCHIVE / part
        target.mkdir(parents=True, exist_ok=True)
        for entry in sorted(source.iterdir()):
            if part == 'packets':
                keep = entry.name in ('pilot4cal', 'pilot4bank')
            elif part == 'plans':
                keep = entry.name in ('p4a-cal.json', 'p4b-cal.json')
            elif part == 'jobs':
                keep = entry.name in ('p4a.json', 'p4b.json')
            else:
                keep = entry.name.startswith(('p4a-', 'p4b-', 'p4cala-', 'p4calb-'))
            if keep:
                if entry.is_dir():
                    shutil.copytree(entry, target / entry.name)
                else:
                    shutil.copyfile(entry, target / entry.name)
    start=Path.cwd()
    try:
        os.chdir('prior4')
        for tag in ['p4a','p4b']:
            cal=read('night/plans/'+tag+'-cal.json')
            assert calibration(cal['calibration'])==cal
            b=freeze_bank(tag,cal)
            assert len(b)==7 and all(len(v['items'])==(4 if k=='id' else 25) for k,v in b.items())
    finally:os.chdir(start)
    for tag in ['p4a','p4b']:
        for part in ['search','sealed']:
            f=Path(part)/(tag+'.json')
            r=read(ARCHIVE/f)
            persist(Path('night')/f,r)
            assert len(r['meta']['source'])==28
            print(f,digest(r)[:16])
