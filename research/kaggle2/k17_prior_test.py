"""Local fail-closed tests for K17's predecessor gate. No network or model."""
import copy
import hashlib
import io
import json
import unittest
from unittest.mock import patch
import zipfile

import k17_prior as k
from k14_prior import IDENTITY


def metadata():
    job=dict(id=k.JOB,name='compare',run_id=k.RUN,head_sha=k.SHA,run_attempt=1,
             status='completed',conclusion='success')
    run=dict(job,id=k.RUN,head_branch=k.BRANCH,path='.github/workflows/kamara-k16-cpu.yml')
    art=dict(id=k.ARTIFACT,name=f'kamara-16-measurements-{k.RUN}',expired=False,
             workflow_run=dict(id=k.RUN,head_sha=k.SHA),digest='sha256:'+k.DIGEST)
    return run,job,art


def sample():
    m=k.identity()
    blocks=dict(complete=True,seed_sha256=k.TOKEN_SHA,
                rows=[dict(width=1,exact=True,routes_sha256=k.ROUTES)])
    out=dict(complete=True,scored=False,controls16=[],route='diagnostic_only',
             final=dict(tile16=dict(used_mask=4),layout16=dict(checks=144)))
    for key in ['cold','warm','suffix']:
        a,b=k.SUFFIX if key=='suffix' else (k.TOKEN_SHA,k.OUTPUT_SHA)
        out[key]=dict(tokens=17 if key=='suffix' else 9,token_sha256=a,output_sha256=b,
                      last8=dict(interval_tps=m[key]))
    out['suffix']['last8'].update(intervals=8,mean_ms_by_component=dict(io_path=m['suffix_io_ms']),
                                  expert_read_MB_per_step=m['suffix_MB'],sums=dict(misses=2400,reloads=0))
    for key,(a,b) in k.CONTROLS.items():
        out['controls16'].append(dict(id=key,token_sha256=a,output_sha256=b,tokens=6,scored=False,
            prompt_sha256=hashlib.sha256(k.PROMPTS[key].encode()).hexdigest(),decode=dict(interval_tps=m[key])))
    keys=('cold','warm','suffix','ru','code')
    n=sum(x[0] for x in k.K12_MODULES)
    flags=dict(verified=False,quality_passed=False,goal_met=False)
    r=dict(flags,experiment='Kamara 1.6 Packed CPU',cpu_only=True,shards_ok=True,errors=[],arms=[],
           comparisons={},suite_sha256=k.SUITE,runtime_commit='9a811bab3c4242226acfcdff4b75e64d590a1e0f',
           promotion=False,ple_rebuilt=False,source_ple_loaded=False,adapter=False,session_under_16gb=True,
           source_unchanged=True,modules_unchanged=True,local_removed=True,session_peak_bytes=m['peak_bytes'],
           session_cgroup=dict(includes_setup=True,missing=0,samples=10,peak_bytes=12_000_000_000,
                               kernel_peak_bytes=m['peak_bytes']),
           module_bytes=n,ple_sha256=k.K12_MODULES[-1][1],
           local_copy=dict(verified=True,bytes=n,files=[dict(bytes=b,source_sha256=h) for b,h in k.K12_MODULES]),
           disk_checks=[dict(bytes=b,sha256=h) for b,h in k.K12_MODULES*2],
           blocks15=blocks,cycle15=out,reference16=copy.deepcopy(dict(out,blocks=blocks)),
           paired16=dict(parity=dict.fromkeys(keys,True),exact=True,scored=False),
           codec16=dict(complete=True,deployed=False),compute16=dict(mask=4))
    c=dict(flags,closed=True,kernel_closed=True,cancel_accepted=True,diagnostic_verified=True,
           route='diagnostic_only')
    d=dict(c,sha=k.SHA,run_id=str(k.RUN),request_replay='',peak_bytes=m['peak_bytes'],pair_exact=True,
           sample_speeds={key:dict(candidate=m[key],reference=m[key]) for key in keys})
    p=dict(IDENTITY,closed=True,verified=True,extra_reference={str(i):'x' for i in range(6)},
           previous_diagnostic=k.anchor.anchor.anchor.identity(),last_screen=k.anchor.anchor.identity(),
           resident15=k.anchor.identity())
    return r,c,d,p


class Prior(unittest.TestCase):
    def test_archive_and_metadata(self):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:
            for name,value in zip(('report','closure','decision','prior'),sample()):
                z.writestr('cpu-'+name+'.json',json.dumps(value))
        blob=buf.getvalue()
        with patch.object(k,'DIGEST',hashlib.sha256(blob).hexdigest()):
            run,job,art=metadata()
            got=k.release(run,job,art,blob)
            k.prepared(json.loads(json.dumps(got)))
            self.assertEqual(got['packed16'],k.identity())
            for data in [(dict(run,run_attempt=2),job,art,blob),(run,dict(job,status='queued'),art,blob),
                         (run,job,dict(art,expired=True),blob),(run,job,art,blob+b'x')]:
                with self.assertRaises(ValueError):
                    k.release(*data)
            got['packed16']['controls']['code'][0]='changed'
            with self.assertRaises(ValueError):
                k.prepared(got)

    def test_rejections(self):
        r,c,d,p=sample()
        for obj,key,bad in [(c,'kernel_closed',False),(d,'request_replay','A'),(d,'verified',True),
                            (r,'source_unchanged',False),(r['disk_checks'][-1],'sha256','changed'),
                            (r['session_cgroup'],'missing',1),(r['codec16'],'deployed',True),
                            (r['reference16']['controls16'][1],'output_sha256','changed'),
                            (r['cycle15']['suffix'],'token_sha256','changed'),
                            (r['cycle15']['suffix']['last8']['sums'],'misses',2399),
                            (r['blocks15']['rows'][0],'routes_sha256','changed'),
                            (r['paired16']['parity'],'ru',False),(p,'resident15',{})]:
            with self.subTest(key=key),patch.dict(obj,{key:bad}),self.assertRaises(ValueError):
                k.baseline(r,c,d,p)


if __name__=='__main__':
    unittest.main()
