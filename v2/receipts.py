"""Reconcile the sanitized records, including failed and excluded launches."""
from mh2.inventory import api_rows, sum_api, gpu_rows, sum_gpu
from mh2.accounting import maximum_overlap
from mh2.measure import ROOT, read, lines, export
from utilization import decompose


def snapshot(out, strict=True):
    runs, batches = gpu_rows(full=True)
    invalid = read(ROOT / 'plans/invalid-launch.json')
    for r in runs:
        d = ROOT / 'runs' / r['run']
        r['valid'] = bool(r['ok'] and r['run'] not in invalid)
        r['slot'] = r['card']
        r['peak_temp'] = max((s['temp'] for s in lines(d / 'samples.jsonl')), default=None)
        if r['started']:
            assert r['port_closed'] and r['own_remaining'] == 0
            assert r['ready_checks'] == 4
            assert abs(r['end'] - r['begin'] - r['runtime_s']) < .0002
    valid = [r for r in runs if r['valid']]
    gpu, kept = sum_gpu(runs), sum_gpu(valid)
    calls = api_rows()
    api = sum_api(calls)
    assert (gpu['records'], gpu['starts'], gpu['good'], gpu['n_cards']) == (470, 469, 466, 5)
    assert (kept['good'], kept['timed']) == (465, 340776)
    assert (api['attempts'], api['success'], api['total'], api['length']) == (3863, 3852, 9452211, 142)
    export(out / 'runs.csv', runs)
    export(out / 'batches.csv', batches)
    occupancy = decompose(runs, batches, calls, out)
    overlap = dict(max_parallel_gpu=occupancy['concurrent_peak'],
                   max_parallel_api=maximum_overlap([(c['start'], c['wall_end']) for c in calls]))
    return dict(gpu=gpu, valid=kept, api=api, overlap=overlap)
