"""Kamara skill calibration. Only fresh pairs from this workflow count."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import struct
from collections import Counter

DOMAINS = ('code', 'data', 'engineering', 'logic')
EXAM = {d: [f'cal-{d}-{i:02}' for i in range(1, 7)] for d in DOMAINS}
CONTROLS = ['k37-repair-12', 'k37-repair-05', 'k38-logic-01', 'k38-logic-06', 'k38-engineering-06']
MANDATORY = sum(EXAM.values(), []) + CONTROLS
KNOWN = {f'{prefix}-{d}-{i:02}': d
         for prefix, domains, n in (('cal', DOMAINS, 6), ('k38', DOMAINS, 6),
                                   ('k37', ('repair', 'semantics', 'synthesis', 'composition'), 12))
         for d in domains for i in range(1, n+1)}
INTERRUPTED = {'timeout', 'timeouterror', 'worker_error', 'worker_limit_or_failure', 'incomplete',
               'server_error', 'transport', 'unfinished_generation', 'connectionerror', 'urlerror'}
FIELDS = ('complete', 'correct', 'seconds', 'tokens', 'rss_kib', 'peak_rss_kib', 'failure', 'passed', 'total',
          'applied', 'peak_delta', 'finish', 'answer_sha256', 'executed', 'syntax_ok', 'rule', 'node')


def number(x):
    return x if type(x) in (int, float) and math.isfinite(x) and x >= 0 else 0


def valid_adapter(raw):
    if len(raw) < 16:
        return False
    magic, d, nv, k = struct.unpack_from('<4i', raw)
    if (magic, d, nv) != (3816, 2560, 248320) or not 1 <= k <= 512 or len(raw) != 16 + 68*(d+k):
        return False
    ids = struct.unpack_from(f'<{k}i', raw, 16)
    return (len(set(ids)) == k and min(ids) >= 0 and max(ids) < nv
            and all(math.isfinite(x) for x, in struct.iter_unpack('<f', raw[16+4*k:])))


def valid(row):
    return (row.get('complete') is True and type(row.get('correct')) is bool
            and not row.get('invalid') and row.get('finish') in (None, 'stop')
            and str(row.get('failure')).lower() not in INTERRUPTED)


def compare(ids, obs):
    res = dict(planned=len(ids), paired=0, base=0, adapted=0, gained=[], lost=[],
               incomplete=[], base_completed=0, base_correct_all=0)
    for key in ids:
        arms = obs.get(key, {})
        b, a = arms.get('base', {}), arms.get('adapted', {})
        if valid(b):
            res['base_completed'] += 1
            res['base_correct_all'] += int(b['correct'])
        if not (valid(b) and valid(a)):
            res['incomplete'].append(key)
            continue
        res['paired'] += 1
        res['base'] += int(b['correct'])
        res['adapted'] += int(a['correct'])
        if a['correct'] != b['correct']:
            res['gained' if a['correct'] else 'lost'].append(key)
    return res


def load_phase(folder, phase, issues, observations):
    def warn(msg):
        issues.append(phase + ' ' + msg)

    def read(name, stream=False):
        path = folder / name
        rows = []
        if path.is_file():
            try:
                text = path.read_text(encoding='utf-8')
                for line in text.splitlines() if stream else [text]:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    if not isinstance(item, dict):
                        raise ValueError
                    json.dumps(item, allow_nan=False)
                    rows.append(item)
            except (OSError, ValueError, RecursionError):
                warn('invalid ' + name)
                if name == 'cpu-health.jsonl':
                    rows.clear()
        return rows if stream else (rows[0] if rows else {})

    report, cp = read('cpu-report.json'), read('cpu-checkpoint.json')
    health = read('cpu-health.jsonl', True)
    h = health[-1] if health else {}
    if report.get('phase') != phase:
        warn('missing or mismatched report')
        report = {}
    if cp.get('phase') != phase or not cp.get('identity'):
        warn('missing or mismatched checkpoint')
        cp = {}
    if (h.get('closed') is not True or h.get('cancelled') is not True
            or h.get('phase', phase) != phase):
        warn('session closure unverified')
    if (report.get('verified') is not True or report.get('original_shards_restored') is not True
            or report.get('errors') or report.get('request_errors')):
        warn('technical verification failed or incomplete')

    training = cp.get('training') or report.get('training') or {}
    if not isinstance(training, dict):
        training = {}
    active = cp.get('active')
    if (not training or training != report.get('training') or training != cp.get('training')
            or type(active) is not bool or active is not report.get('active')):
        warn('adapter settings mismatch')
    raw = b''
    if cp:
        try:
            raw = base64.b64decode(cp.get('adapter_b64', ''), validate=True)
            digest = hashlib.sha256(raw).hexdigest()
            if (digest != cp.get('adapter_sha256') or digest != report.get('adapter_sha256')
                    or ((active or raw) and not valid_adapter(raw))):
                raise ValueError
        except (ValueError, TypeError):
            warn('adapter digest or encoding mismatch')
            raw = b''

    rows = report.get('results')
    fallback = not isinstance(rows, list) or not rows
    if fallback:
        warn('no reported results, progress only')
        rows = [r for r in read('cpu-progress.jsonl', True) if r.get('stage') == 'k3cal_result']
    for src in rows:
        if not isinstance(src, dict):
            warn('invalid result')
            continue
        key, arm = src.get('id'), src.get('arm')
        if (not isinstance(key, str) or key not in KNOWN or KNOWN[key] != src.get('domain')
                or arm not in ('base', 'adapted')):
            warn('unknown task or arm')
            continue
        group = observations.setdefault(key, {})
        if arm in group:
            group[arm]['invalid'] = True
            warn(f'duplicate {key} {arm}')
            continue
        row = group[arm] = {k: src[k] for k in FIELDS if k in src}
        row.update(phase=phase, progress_only=fallback)
        if arm == 'adapted' and valid(row) and (not active or not number(row.get('applied'))
                                                or not number(row.get('peak_delta'))):
            row['invalid'] = True
            warn('adapter application unverified for ' + key)
    info = dict(attempt=int(folder.name.rsplit('-', 1)[1]), report=bool(report), checkpoint=bool(cp),
                verified=report.get('verified') is True, rows=len(rows), progress_only=fallback,
                closed=h.get('closed'), cancelled=h.get('cancelled'), errors=report.get('errors', []),
                request_errors=report.get('request_errors', []), elapsed_seconds=report.get('elapsed_seconds'),
                original_shards_restored=report.get('original_shards_restored'), active=active,
                training=training, adapter_sha256=cp.get('adapter_sha256'))
    return info, raw, cp.get('identity')


def summarize(root, directory=Path('.')):
    target = directory / 'k3cal-adapter.bin'
    target.unlink(missing_ok=True)
    obs, phases, issues, notes, versions = {}, {}, [], [], []
    out = dict(experiment='K3-CAL', promotion=False, research_only=True, phases=phases, observations=obs,
               issues=issues, notes=notes, timing={}, historical_controls_used=0)
    for phase in ('learn', 'verify'):
        prefix = f'kamara-k3-cal-{phase}-'
        folders = {int(p.name[len(prefix):]): p for p in root.glob(prefix + '*')
                   if p.is_dir() and re.fullmatch(prefix + '[0-9]+', p.name)}
        if not folders:
            issues.append(phase + ' missing artifact')
            continue
        info, raw, identity = load_phase(folders[max(folders)], phase, issues, obs)
        phases[phase] = info
        versions.append((raw, identity, info['training'], info['active'], info['attempt']))
    if len(versions) == 2 and versions[0] != versions[1]:
        issues.append('checkpoint identity, adapter, settings or workflow attempt changed')
    tr = phases.get('learn', {}).get('training', {})
    out['technical_verified'] = not issues and len(versions) == 2
    out['dev_passed'] = tr.get('dev_passed') is True
    out['training_complete'] = tr.get('fit') == 64 and tr.get('dev') == 16
    if not out['dev_passed']:
        notes.append('Development gate failed or unavailable.')
    if not out['training_complete']:
        notes.append('Training or development sample incomplete.')
    if out['technical_verified'] and versions[0][0]:
        raw = versions[0][0]
        target.write_bytes(raw)
        out['adapter'] = dict(path=target.name, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                              scaled=True, active=versions[0][3], chosen=tr.get('chosen'))
    if not out.get('adapter', {}).get('active') or not number(tr.get('chosen')):
        notes.append('No verified active adapter with a positive scale.')

    for arm in ('base', 'adapted'):
        rows = [arms[arm] for arms in obs.values() if arm in arms]
        seconds = sum(number(x.get('seconds')) for x in rows)
        tokens = sum(number(x.get('tokens')) for x in rows)
        out['timing'][arm] = dict(n=len(rows), seconds=round(seconds, 3), tokens=tokens,
            tokens_per_second=round(tokens/seconds, 4) if seconds else None,
            # Legacy records contain only VmHWM, named rss_kib.
            peak_rss_kib=max((number(x.get('peak_rss_kib',x.get('rss_kib'))) for x in rows), default=0) or None,
            max_sampled_rss_kib=max((number(x.get('rss_kib')) for x in rows if 'peak_rss_kib' in x), default=0) or None,
            failures=dict(Counter(str(x['failure']) for x in rows if x.get('failure'))))

    domains = out['domains'] = {d: compare(ids, obs) for d, ids in EXAM.items()}
    out['controls'] = compare(CONTROLS, obs)
    extras = sorted(set(obs) - set(MANDATORY))
    out['optional'] = compare(extras, obs)
    out['optional_domains'] = {d: compare([k for k in extras if KNOWN[k] == d], obs)
                               for d in sorted({KNOWN[k] for k in extras})}
    out['paired'] = sum(d['paired'] for d in domains.values())
    out['coverage_complete'] = out['paired'] == 24 and out['controls']['paired'] == len(CONTROLS)
    out['comparison_complete'] = bool(out['coverage_complete'] and out['technical_verified']
                                     and out.get('adapter', {}).get('active') and number(tr.get('chosen')))
    total = compare(MANDATORY + extras, obs)
    out['gained'], out['lost'], out['incomplete'] = total['gained'], total['lost'], total['incomplete']
    if not out['coverage_complete']:
        notes.append('Mandatory comparison incomplete.')
    if out['lost']:
        notes.append('Regression detected. No improvement accepted.')
    out['quality_passed'] = bool(out['comparison_complete'] and out['training_complete'] and out['dev_passed']
                                 and not out['lost'] and all(d['gained'] for d in domains.values()))
    return out


def render(out):
    tr = out['phases'].get('learn', {}).get('training', {})
    lines = ['## Kamara K3-CAL · research only · original model unchanged',
             f"Technical verification {out['technical_verified']} · complete comparison {out['comparison_complete']} · four-skill target {out['quality_passed']} · promotion disabled",
             f"Fit {tr.get('fit', 0)}/64 · dev {tr.get('dev', 0)}/16 · dev passed {out['dev_passed']} · rank {tr.get('rank')} · scale {tr.get('chosen')}",
             f"Calibration positions {tr.get('features')} · dev positions {tr.get('dev_features')} · token preference wins {tr.get('baseline', {}).get('wins')} → {tr.get('selected', {}).get('wins')}",
             '', 'Only completed pairs from this run contribute to the scores. Unverified results are diagnostic.',
             '', '| Skill | Pairs | Base | Adapted | Gains | Losses | Base alone (correct / completed) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for key, d in list(out['domains'].items()) + [('Controls', out['controls']), ('Optional', out['optional'])]:
        lines.append(f"| {key} | {d['paired']}/{d['planned']} | {d['base']} | {d['adapted']} | {len(d['gained'])} | {len(d['lost'])} | {d['base_correct_all']}/{d['base_completed']} |")
    lines += ['', f"New pairs {out['paired']}/24 · mandatory coverage complete {out['coverage_complete']}"]
    for key in ('gained', 'lost', 'incomplete'):
        if out[key]:
            lines.append('- ' + key + ' · ' + ', '.join(out[key]))
    for phase, p in out['phases'].items():
        lines.append(f"- {phase} · verified {p['verified']} · kernel closed {p['closed']} · cancellation accepted {p['cancelled']} · original files verified {p['original_shards_restored']} · {p['elapsed_seconds']} s")
    for key in out['lost'] + out['incomplete']:
        arms = out['observations'].get(key, {})
        for arm, row in arms.items():
            if row.get('failure') or row.get('invalid'):
                reason = row.get('failure') or 'invalid'
                rule = f" · rule {row['rule']} · {row.get('node')}" if row.get('rule') else ''
                lines.append(f"- {key} · {arm} · {reason}{rule}")
    for arm, t in out['timing'].items():
        lines.append(f"- {arm} · {t['n']} answers · {t['seconds']} s · {t['tokens_per_second']} end-to-end tok/s · shared process peak {t['peak_rss_kib']} KiB · max sampled RSS {t['max_sampled_rss_kib']} KiB")
    if 'adapter' in out:
        a = out['adapter']
        lines.append(f"- {a['path']} · {a['bytes']} bytes · already scaled · SHA-256 {a['sha256']}")
    return '\n'.join(lines + ['- ' + x for x in out['issues'] + out['notes']]) + '\n'


def main(root):
    out = summarize(root)
    Path('k3cal-summary.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    summary = render(out)
    tr = out['phases'].get('learn', {}).get('training', {})
    print('K3CAL_DEV_SCORES', json.dumps(tr.get('scores', [])))
    print(summary)
    if os.getenv('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as stream:
            stream.write(summary)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
