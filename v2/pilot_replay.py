"""Replay the first window and reconcile the late 4B measurements separately."""
import gzip
import json
from mh2 import (arc_audit, archive_pairs, bank, cache_budget, cache_scores,
                 diagnosis_report, field_cost, findings, host_audit, intake,
                 inventory, paired_evidence, sensitivity, triage, wave_audit)
from mh2.common import read, write
from mh2.measure import export, lines, ROOT


def replay():
    out = ROOT / 'report'
    out.mkdir(parents=True, exist_ok=True)
    cpu = host_audit.summarize()
    assert cpu['launched'] == 147 and cpu['formal_requests'] == 1692
    records, batches = inventory.gpu_rows(full=True)
    gpu = inventory.sum_gpu(records)
    assert (gpu['records'], gpu['starts'], gpu['timed']) == (67, 64, 50862)
    export(out / 'gpu_runs.csv', records)
    export(out / 'gpu_batches.csv', batches)
    api = inventory.api_rows()
    calls = inventory.sum_api(api)
    assert (calls['attempts'], calls['success'], calls['total']) == (3656, 3654, 9196517)
    export(out / 'api_usage.csv', api)
    export(out / 'api_totals.csv', inventory.api_groups(api, ['group']))
    with gzip.open(ROOT / 'plans/field-inputs.json.gz') as f:
        fields = json.load(f)
    count = 0
    for group, path in inventory.log_files():
        if group in ('cpu_live', 'cpu_stress', 'crossover', 'terminal'):
            for record in lines(path):
                response = record['response']
                key = response['input_hash']
                assert arc_audit.official_input(response, *fields[key]) == key
                count += 1
    assert count == 516
    for tag in ('p4a','p4b'):
        cal = read(ROOT / 'plans' / (tag + '-cal.json'))
        assert cal == bank.calibration(cal['calibration'])
        name = 'snap' + tag[1:]
        spec = read(ROOT / 'plans' / (name + '.json'))
        assert len(spec['runs']) == 6
        bank.freeze_bank(tag,cal,chosen=set(spec['runs']),alias=name,
                         reference=tuple(spec['reference']),budget=spec['budget'])
    intake.inspect()
    arc_audit.analyse()
    archive_pairs.execute()
    findings.compare(['snap4a','snap4b'], 'snap')
    diagnosis_report.execute()
    sensitivity.audit()
    triage.measure()
    cache_scores.audit()
    wave_audit.audit()
    paired_evidence.audit()
    cache_budget.audit()
    from mh2 import host_loop,stress_audit,stress_margin,crossover_audit,submit_report,cpu_paths,cpu_compare
    for engine in ('s','v'):
        priority = host_loop.audit(True,engine)
        cpu_paths.generate(engine,False,priority)
        stress = stress_audit.audit(engine)
        stress_margin.check(engine,stress,True)
        cpu_paths.generate(engine,True,stress)
    cpu_compare.execute([False,True])
    crossover_audit.audit()
    submit_report.audit()
    field_cost.audit()
    from mh2 import effort_plot, fresh_trial, pool_probe, scale_cpu
    effort_plot.create()
    for engine in ('s','v'):
        scale_cpu.audit(engine)
    pool_probe.audit()
    fresh_trial.audit()
    write(out / 'totals.json', dict(gpu=gpu, api=calls, cpu=cpu))
