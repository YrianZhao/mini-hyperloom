import io,tarfile,shutil,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from mh2 import pilot_recovery as pr
from mh2.common import read,digest,encoded

def sample(d,alter=False):
    buf=io.BytesIO()
    items={k:(d/k).read_bytes() for k in read(d/'receipt.json')}
    if alter:items['client.log']=b'replaced receipt'
    items['receipt.json']=encoded({k:digest(v) for k,v in items.items()})
    with tarfile.open(mode='w:gz',fileobj=buf) as t:
        for f,b in items.items():
            spec=tarfile.TarInfo('runs/'+d.name+'/'+f)
            spec.size=len(b)
            t.addfile(spec,io.BytesIO(b))
    buf.seek(0)
    return buf

class TestLateReceipt(unittest.TestCase):
    def test_rehearsal(self):
        # Run against two completed jobs, with one held out in a throwaway directory.
        chain='p4a'
        original=pr.ROOT
        plan=original/'jobs'/'p4a.json'
        if not plan.exists():self.skipTest('private archive required')
        src=[original/'runs'/j for j in pr.specs(chain) if (original/'runs'/j/'receipt.json').is_file()]
        a,b=src[:2]
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'jobs').mkdir()
            shutil.copy2(plan,root/'jobs'/plan.name)
            shutil.copytree(a,root/'runs'/a.name)
            with patch.object(pr,'ROOT',root),patch.object(pr,'LATE',root/'recovered'):
                self.assertEqual(len(pr.snapshot(chain)[2]),1)
                self.assertEqual(pr.receive(chain,sample(b)),1)
                self.assertEqual(len(pr.snapshot(chain)[2]),2)
                self.assertEqual(pr.receive(chain,sample(a)),0)
                self.assertEqual(pr.receive(chain,sample(b)),0)
                self.assertFalse((root/'runs'/b.name).exists())
                with self.assertRaises(AssertionError):pr.receive(chain,sample(b,True))
                self.assertEqual(pr.receive(chain,sample(b)),0)
        with self.assertRaises(AssertionError):pr.inspect_tar(sample(a).read(),{b.name})
    def test_no_foreign_entries(self):
        for name in ('../p4a-xyz/receipt.json','runs/p4a-xyz/engine.raw','runs/./p4a-xyz/receipt.json'):
            b=io.BytesIO()
            with tarfile.open(mode='w:gz',fileobj=b) as f:
                f.addfile(tarfile.TarInfo(name))
            with self.assertRaises(AssertionError):pr.inspect_tar(b.getvalue(),{'p4a-xyz'})
