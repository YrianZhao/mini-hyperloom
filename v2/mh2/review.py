"""Offline artifact checks for public evidence."""
import re,gzip
PROHIBITED=re.compile(rb'(?i)(?:\b[0-9a-f]{32}\.[0-9a-z_-]{12,}|Bearer\s+[a-z0-9_.-]{12,}|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|GPU-[a-f0-9-]{36})')
def check_payload(path,raw):
    # Inspect request packs after decoding but hash the exact stored bytes.
    body=gzip.decompress(raw) if path.suffix=='.gz' else raw
    if PROHIBITED.search(body):raise ValueError('redaction required: '+str(path))

def report_names(root):
    return {p.relative_to(root) for p in root.rglob('*') if p.is_file() and not p.name.startswith('.')}

def compare_reports(source,replay):
    original=report_names(source)
    fresh=report_names(replay)
    if original!=fresh:raise ValueError('unmatched report names '+str(sorted(original^fresh)[:10]))
    for key in sorted(fresh):
        if (source/key).read_bytes()!=(replay/key).read_bytes():
            raise ValueError('result mismatch '+str(key))
    return len(fresh)
