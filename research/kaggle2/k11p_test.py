"""Offline tests of the pinned server seams, lifecycle, and nanosecond ledger."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import yaml

from k11p_prepare import payload, transport, wire, prior
from k11p_report import summarize, IDS, ARMS, SUITE, SPEED
from k11p_trace import K11P_TABLE
from k3local_reads_test import declarations

SRC=Path(os.environ.get('K3_LLAMA_SRC',Path(__file__).resolve().parents[2]/'upstream'))


class TokenProfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code=payload(48)
        cls.ns=declarations(cls.code)

    def timeline(self,n=128):
        m=1000000
        events=[]
        graphs=[]
        detail=np.zeros((n,51,8),dtype='<u8')
        for i in range(n):
            t=i*1000
            events.extend([[int(i>0),1 if i else 70,(t+10)*m,(t+970)*m,0,0,0,0,0],
                           [2,i+1,(t+990)*m,(t+995)*m,(t+995)*m*3,10*i,i,2*i,3*i]])
            ops=dict.fromkeys(self.ns['K11P_OPS'],0)
            ops.update(moe=760*m,attention=70*m,output=35*m,other=5*m,sync=25*m,recur=5*m)
            k=dict.fromkeys(self.ns['K11E_FIELDS'],0)
            k.update(projections=144,compute_ns=240*m,plan_ns=20*m,setup_ns=10*m,
                     lean_plan_ns=330*m,lean_wait_ns=288*m,fill_ns=48*m,sync_ns=96*m,
                     fill_wait_ns=48*m,calls=96,bytes=192*m,reload_bytes=96*m,hits=48,
                     misses=96,reloads=48)
            graphs.append(dict(start_ns=(t+30)*m,end_ns=(t+930)*m,ns=900*m,buckets=ops,
                               k11e=list(k.values()),experts=144,batch=1 if i else 70,
                               moe_wait_ns=8*m,other_mm_ns=m))
            detail[i,:48,:]=[3,5*m,6*m,m,m,2*m,1,2]
            detail[i,48:,:]=16*detail[i,0,:]
        return graphs,events,detail

    def test_clock_and_negative_controls(self):
        clock=self.ns['k11p_clock']
        g,e,_=self.timeline()
        pre,steps,keep=clock(g,e,128)
        self.assertEqual((pre['batch_tokens'],len(steps),sum(keep)),(70,127,127))
        self.assertEqual(sum(steps[0][k] for k in K11P_TABLE),10**9)
        stats=self.ns['k11p_stats'](steps)
        self.assertEqual(stats['mean_ms_by_component']['io_path'],426.)
        self.assertEqual(stats['optimistic_zero_io_ms'],574.)
        self.assertEqual(stats['cpu_equivalent_cores'],3.)
        with self.assertRaises(ValueError):
            clock(g,e[:-1],128)
        for ix,field,value in ((0,'start_ns',0),(1,'experts',143),(1,'batch',2),(1,'ns',99)):
            z=deepcopy(g)
            z[ix][field]=value
            with self.assertRaises(ValueError):
                clock(z,e,128)
        g[1]['k11e'][4]*=2
        with self.assertRaises(ValueError):
            clock(g,e,128)

    def record(self,n):
        graphs,events,d=self.timeline(n)
        out=[]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'k11-graphs.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in graphs))
            (root/'k11-server.txt').write_text(''.join(' '.join(map(str,x))+'\n' for x in events))
            d.tofile(root/'k11detail.bin')
            report={}
            row=dict(id='speed-1',tokens=n,finish='length',predicted_ms=1000*(n-1),ttft_s=1.,
                     decode_tps=n/max(n-1,1),answer_sha256='a'*64)
            def emit(stage,**kw):
                out.append(dict(stage=stage,**kw))
            self.ns['k11p_variant']='baseline'
            self.ns['k11p_partial'](root,row,emit)
            self.ns['k11p_collect'](root,report,'baseline',row,emit)
            self.ns['k11p_clear'](root)
            self.assertEqual(list(root.iterdir()),[])
        self.assertNotIn('by_layer_format',out[-1])
        if n>1:
            self.assertEqual(out[0]['stage'],'k11p_partial')
        return report,row

    def test_partial_and_full_report(self):
        r,row=self.record(1)
        self.assertFalse(r['profiles'][0]['valid'])
        r,row=self.record(128)
        rec=r['profiles'][0]
        self.assertTrue(rec['valid'],rec.get('reason'))
        r['profiles']=[dict(rec,id=q,variant=v) for v in ARMS for q in IDS]
        r['step_data']={v:{q:deepcopy(r['step_data']['baseline']['speed-1']) for q in SPEED} for v in ARMS}
        r['arms']=[dict(variant=v,rows=[dict(row,id=q) for q in IDS]) for v in ARMS]
        train=dict(sha256='c'*64,fit=48,data_sha256='b'*64)
        r.update(suite_sha256=SUITE,training=train,session_peak_bytes=18_123_456_789,
                 comparisons={'pool':dict(technical=True,quality_passed=True,goal_met=False)})
        past=dict(training=train.copy(),verified=True,suite_sha256=SUITE,
                  answers={v:{q:'a'*64 for q in IDS} for v in ARMS})
        closed=dict(verified=True,kernel_closed=True,cancel_accepted=True,closed=True)
        summary,raw=summarize(json.loads(json.dumps(r)),past,closed,[])
        self.assertEqual(len(raw),762)
        self.assertTrue(summary['profile_verified'] and summary['prior_reproduced'])
        self.assertEqual(summary['over_cap_bytes'],2_123_456_789)
        self.assertFalse(summary['goal_on_controls_only'])
        self.assertEqual(summary['arms']['adaptive']['layers'][1]['packed_ms'],5.)
        past['training']['sha256']='d'*64
        self.assertFalse(summarize(r,past,closed,[])[0]['prior_reproduced'])
        self.assertFalse(summarize(r,past,{},[])[0]['profile_verified'])
        r['step_data']['baseline']['speed-1'][0][0]+=1
        self.assertFalse(summarize(r,past,closed,[])[0]['profile_verified'])
        partial,raw=summarize({},past,{},[dict(stage='k11p_partial',id='speed-1',variant='adaptive')])
        self.assertTrue(partial['partial_requests'])
        self.assertFalse(partial['profile_verified'] or raw)

    def test_pinned_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=Path('tools/server/server-context.cpp')
            (root/p.parent).mkdir(parents=True)
            shutil.copyfile(SRC/p if (SRC/p).is_file() else SRC/p.name,root/p)
            self.ns['k11p_patch_server'](root)
            body=(root/p).read_text()
            self.assertEqual(body.count('k11timing::record('),2)
            self.assertIn('batch.tokens[off].is_prompt',body)
            code='#include <cassert>\n#define GGML_ASSERT assert\n'+self.ns['K11P_SERVER']+"""
int main() {
    k11timing::record(2,1,1,k11timing::now());
    return 0;
}"""
            exe=root/'server_test'
            subprocess.run(['g++','-std=c++17','-Wall','-Werror','-x','c++','-','-o',str(exe)],
                           input=code.encode(),check=True)
            subprocess.run([str(exe)],env=dict(os.environ,K11_DIR=str(root)),check=True)
            line=(root/'k11-server.txt').read_text().split()
            self.assertEqual((line[:3],len(line)),(['2','1','1'],9))

    def test_wire_and_queue(self):
        w={}
        exec(wire(),w)
        rule='k11p_pack(r,pool_events)'
        calls=[]
        journal=[json.dumps(dict(pool_seq=1,stage='k11p_profile'))]
        def perform(src,expr,limit):
            calls.append(src)
            self.assertIn(rule,expr)
            if src:
                raise OSError('transport')
            return repr(self.ns['k11p_pack'](dict(nonce='ok',data='x'*1200000),journal))
        seen=[]
        result=w['measure'](perform,lambda:None,'one', 'ok',90,w['Events'](seen.append),(OSError,))
        self.assertEqual((len(result['data']),calls,len(seen)),(1200000,['one',''],1))
        self.assertIn('kamara-11-local-modular-t1-r1-52558576325',transport())
        self.assertIn('kamara-k3-lean-modular-t1-r1-52548294925',transport(True))
        self.assertIn("('train',LEARN_CAL[:48],train)",self.code)
        self.assertIn('K11P_NATIVE=',self.code)
        self.assertIn("r['training']=info",self.code)
        self.assertTrue(self.code.index('k11p_clear(root)')<self.code.index('row=ram_ask('))
        with self.assertRaises(ValueError):
            payload(28)
        path=Path(__file__).resolve().parents[2]/'.github/workflows/kamara-k11-profile.yml'
        jobs=yaml.safe_load(path.read_text())['jobs']
        self.assertNotIn('concurrency',jobs['predecessor'])
        self.assertEqual(jobs['compare']['needs'],'predecessor')
        self.assertEqual(jobs['compare']['concurrency'],{'group':'qwen-kaggle-k01a','cancel-in-progress':False})
        runs=[a.get('run','') for a in jobs['compare']['steps']]
        stages=[s.split()[-1] for s in runs if 'k11_steps.py' in s]
        self.assertCountEqual(stages,list(prior.MILESTONES))
        self.assertEqual(stages[stages.index('fit'):],
            'fit onwarm first second third on offwarm offspeed off paired finish'.split())
        self.assertIn("for variant,mode in [('adaptive','A'),('baseline','O')]",self.code)
        self.assertLess(self.code.index("r['arms'].sort("),self.code.index("g=k11_gate("))
        self.assertLess(next(i for i,x in enumerate(runs) if 'k11p_after.py check' in x),
                        next(i for i,x in enumerate(runs) if x.endswith('modular start')))


if __name__=='__main__':
    unittest.main()
