"""Read-only, one-decode-ahead route forecasts. Candidate diagnostics only."""
import ast
from k37prepare import read,replace


def patch(p):
    line,=[v for v in p.splitlines() if v.startswith('K3_DISPATCH=')]
    c=ast.literal_eval(line.split('=',1)[1])
    marker='static bool kio_plan(int slot, const uint8_t active[512], int mode, bool decode) {'
    c=replace(c,marker,read('k17_predict.inc')+'\n'+marker)
    c=replace(c,'    ++kio_calls;','    k17_observe(slot,active,decode);\n    ++kio_calls;')
    c=replace(c,'    k15_report();','    k15_report();\n    k17_snapshot();')
    p=replace(p,line,'K3_DISPATCH='+repr(c))
    marker='import threading\n_stop37='
    p=replace(p,marker,read('k17_predict.py').split('\n# RUNTIME\n',1)[1]+'\n\n'+marker)
    for anchor,spaces in [("r['cycle15'][stage]=row",4),
                          ("rows.append(row)\n        emit('k16_control'",8)]:
        prefix=' '*spaces
        p=replace(p,prefix+anchor,prefix+"if env.get('K17_PREDICT')=='1':\n"+prefix+
                  "    row['predict17']=k17_predict((root/'pool.log').read_text(errors='replace'),steps,len(ids))\n"+
                  prefix+anchor)
    compile(p,'k17-shadow','exec')
    return p


# RUNTIME
_K17_KEYS=('ready','opportunities','misses','first','recurrent_hits','last_hits',
           'recurrent_misses_found','last_misses_found','miss_bytes',
           'recurrent_miss_bytes_found','last_miss_bytes_found')


def k17_predict_check(info,n):
    if n not in (6,9,17):
        raise ValueError('unknown shadow series')
    steps=min(8,n-2)
    if (info.get('shadow') is not True or info.get('steps')!=steps
        or any(type(info.get(k))!=int or info[k]<0 for k in _K17_KEYS)
        or info['ready']!=144*steps or info['opportunities']!=1446*steps
        or not info['first']<=info['misses']<=info['opportunities']
        or not 422400*info['misses']<=info['miss_bytes']<=524800*info['misses']):
        raise ValueError('invalid shadow coverage')
    for kind in ('recurrent','last'):
        hits=info[kind+'_hits']
        found=info[kind+'_misses_found']
        payload=info[kind+'_miss_bytes_found']
        if (not found<=hits<=info['opportunities'] or found>info['misses']-info['first']
            or hits-found>info['opportunities']-info['misses']
            or not 422400*found<=payload<=min(524800*found,info['miss_bytes'])):
            raise ValueError('invalid shadow hits')
    return True


def k17_predict(log,steps,n):
    import re
    # The first single-token dispatch seeds history. For the longer request
    # report only the fresh suffix, never the repeated nine-token prefix.
    count=min(8,n-2)
    matches=re.findall(r'K17_SHADOW '+r' '.join([r'(\d+)']*len(_K17_KEYS))+r'\n',log)
    if len(steps)!=n-1 or len(matches)<n-1:
        raise ValueError('missing shadow observations')
    rows=[]
    for raw,step in zip(matches[-count:],steps[-count:]):
        item=dict(zip(_K17_KEYS,map(int,raw)))
        if (item['ready']!=144 or item['opportunities']!=step['hits']+step['misses']
            or item['misses']!=step['misses'] or item['first']!=step['misses']-step['reloads']):
            raise ValueError('shadow and native demand disagree')
        rows.append(item)
    report={k:sum(row[k] for row in rows) for k in _K17_KEYS}
    report.update(shadow=True,steps=count)
    k17_predict_check(report,n)
    return report
