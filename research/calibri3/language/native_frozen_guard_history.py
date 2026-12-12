"""Validated immutable historical observations, independent of the current host.

Historical scores are evidence from the pinned original runs, not a prediction
cache claiming that different native binaries give bitwise identical outputs.
Novel candidates always require fresh full inference. Same-host baseline reuse
is a separate strict cache operation.
"""
import json,time,hashlib
from pathlib import Path
import numpy as np
from .native_guard_cache import digest,hash_json,load_entry,cumulative_reserve

STAGES=('a1015','b54','f54','h54','b55','f55')
INDEX=Path(__file__).with_name('frozen_guard_history_a1155.json')

def fixture_hash(prefixes,targets):
    return hash_json({'prefixes':[list(map(int,p)) for p in prefixes],
        'targets':[[int(i),int(k),int(y),float(w)] for i,k,y,w in targets]})

class FrozenHistory:
    def __init__(self,root):
        self.root=Path(root)
        self.index=json.loads(INDEX.read_text())
        assert self.index['schema']==1 and self.index['source_run']==47892095472
        assert set(self.index['checkpoints'])==set(STAGES)
        self.rows={}
        for stage in STAGES:
            expected=self.index['checkpoints'][stage]
            folder=self.root/stage
            report=json.loads((folder/'CACHE_REPORT.json').read_text())
            assert report['stage']==stage and report['immutable']
            assert not any(report[k] for k in ('training_performed','dev_scored','exam_accessed','candidate_accepted'))
            assert report['files']==expected['files']
            entries=folder/'entries'
            assert {p.name for p in entries.iterdir() if p.is_file()}==set(expected['files'])
            assert all(digest(entries/n)==v for n,v in expected['files'].items())
            for label in ('legacy','school'):
                row=expected['groups'][label];record=row['record'];i=record['identity']
                assert str(record['source_run'])==str(self.index['source_run'])
                assert record['source_commit']==self.index['source_commit']
                assert i['plans']==report['plans']
                assert record['key']==hash_json(i)
                assert json.loads((entries/(record['key']+'.json')).read_text())==record
                assert report['groups'][label]==row['metrics']
                ce,ma=load_entry(entries,i)
                assert int((ma>0).sum())==row['metrics']['correct']
                self.rows[stage,label]=(ce,ma,i)
        for label in ('legacy','school'):
            ids=[self.rows[stage,label][2] for stage in STAGES]
            for k in ('role','tokenizer','recipe','head','copy','ordered_fixture','prefixes','targets','metric_code'):
                assert all(i[k]==ids[0][k] for i in ids),k
    def observations(self,stage,label,plans,prefixes,targets,tok,recipe,head,copy,role):
        ce,ma,i=self.rows[stage,label]
        expected=dict(plans=[digest(p) for p in plans],role=digest(role),
            tokenizer=digest(tok),recipe=digest(recipe),head=digest(head),copy=digest(copy),
            ordered_fixture=fixture_hash(prefixes,targets),prefixes=len(prefixes),targets=len(targets))
        for k,v in expected.items():assert i[k]==v,(stage,label,k)
        w=np.asarray([s[3] for s in targets],dtype=np.float64)
        assert abs(float(np.average(ce,weights=w))-self.index['checkpoints'][stage]['groups'][label]['metrics']['ce'])<1e-12
        return ce.copy(),ma.copy()
    def report(self):
        report={'index_sha256':digest(INDEX),'source_run':self.index['source_run'],'groups':{},'candidate_accepted':False,'fresh_inference':False}
        for label in ('legacy','school'):
            ms=[self.rows[stage,label][1] for stage in STAGES]
            reserve=cumulative_reserve(ms);base=ms[-1]
            protected=np.logical_or.reduce([m>0 for m in ms])
            assert np.array_equal(protected,base>0)
            assert np.all(base[protected]>=reserve[protected])
            row={'targets':len(base),'protected':int(protected.sum()),'lost_historical':int((protected&(base<=0)).sum()),
                'reserve_fail':int((protected&(base<reserve)).sum()),'min_slack':float((base-reserve)[protected].min()),
                'reserve_sha256':hashlib.sha256(reserve.astype('<f8').tobytes()).hexdigest(),
                'checkpoints':{s:int((m>0).sum()) for s,m in zip(STAGES,ms)}}
            report['groups'][label]=row
        return report

def main():
    start=time.perf_counter()
    history=FrozenHistory('inputs/guard_history')
    report=history.report()
    report['load_and_verify_seconds']=time.perf_counter()-start
    out=Path('frozen_guard_audit');out.mkdir(exist_ok=True)
    (out/'REPORT.json').write_text(json.dumps(report,indent=2))
    print('FROZEN_HISTORY_AUDIT',json.dumps(report),flush=True)

if __name__=='__main__':main()
