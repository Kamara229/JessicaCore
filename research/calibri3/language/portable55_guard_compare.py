"""Independent native target-level comparison. No training or generation.
Conservative historical reserve upper bound is sufficient, not necessary.
Run on complete segmented outputs from identical frozen fixtures."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
FOCUS=[1944,1957,1959,1960,1965]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(root,label):
    manifest=json.loads((root/'manifest.json').read_text())
    assert all(sha(root/p)==h for p,h in manifest['sha256'].items())
    g=json.loads((root/'fixtures.json').read_text())[label]
    n=len(g['targets']);ma=np.full(n,np.nan);ce=ma.copy();w=ma.copy();cover=set()
    for p in sorted((root/'benchmark').glob(label+'_[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9].npz')):
        start,stop=map(int,p.stem.split('_')[1:]);assert 0<=start<stop<=len(g['prefixes'])
        assert not cover.intersection(range(start,stop));cover.update(range(start,stop))
        with np.load(p,allow_pickle=False) as z:
            ix=z['index'];assert len(ix)==len(set(ix)) and np.all((0<=ix)&(ix<n)) and np.isnan(ma[ix]).all()
            assert all(start<=g['targets'][i][0]<stop for i in ix)
            ma[ix]=z['margin'];ce[ix]=z['ce'];w[ix]=z['weight']
    assert len(cover)==len(g['prefixes']) and np.isfinite(ma).all() and np.isfinite(ce).all()
    assert np.array_equal(w,[t[3] for t in g['targets']])
    return ce,ma,w
def main():
    p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert sha(a.baseline/'fixtures.json')==sha(a.candidate/'fixtures.json')
    report={'fixtures_sha':sha(a.baseline/'fixtures.json'),'groups':{},'historical_reserve_rule':'upper bound min(0.02, F55 positive margin); failure is inconclusive','training_performed':False,'candidate_accepted':False}
    for label in ('legacy','school'):
        c0,m0,w=load(a.baseline,label);c,m,w1=load(a.candidate,label);assert np.array_equal(w,w1)
        expected={'legacy':(1054,.5834334850420149),'school':(1186,8.020240756265775)}[label]
        anchor=m0>0;assert int(anchor.sum())==expected[0] and abs(float(np.average(c0,weights=w))-expected[1])<1e-10
        reserve=np.where(anchor,np.minimum(m0*.5,.02),0.)
        # F55 independently preserved all historical anchors; their reserve
        # cannot exceed .02 or the actual F55 margin.
        upper=np.where(anchor,np.minimum(m0,.02),0.)
        row={'targets':len(m),'correct':int((m>0).sum()),'gained_indices':np.flatnonzero(~anchor&(m>0)).tolist(),'lost_indices':np.flatnonzero(anchor&(m<=0)).tolist(),'immediate_reserve_fail_indices':np.flatnonzero(anchor&(m<reserve)).tolist(),'conservative_reserve_fail_indices':np.flatnonzero(anchor&(m<upper)).tolist(),'ce':float(np.average(c,weights=w)),'ce_gain':float(np.average(c0-c,weights=w))}
        if label=='legacy':row['weak_margin']=float(m[1141])
        else:row['focus_margins']=m[FOCUS].tolist();row['focus_changes']=(m[FOCUS]-m0[FOCUS]).tolist()
        report['groups'][label]=row
    l,s=report['groups']['legacy'],report['groups']['school']
    report['immediate_protection']=all(not r['lost_indices'] and not r['immediate_reserve_fail_indices'] for r in (l,s))
    report['sufficient_cumulative_protection']=report['immediate_protection'] and all(not r['conservative_reserve_fail_indices'] for r in (l,s))
    report['h55_improvement']=l['ce_gain']>=-1e-8 and s['ce_gain']>0 and l['weak_margin']>=.025 and min(s['focus_changes'])>=0 and s['focus_changes'][2]>.10
    report['sufficient_h55_guard']=report['sufficient_cumulative_protection'] and report['h55_improvement']
    # Exact H55 SHA verification, historical audit and generation are
    # separate gates; a failed sufficient bound does not reject H55.
    a.out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
