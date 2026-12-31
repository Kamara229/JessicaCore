"""Causal draft/commit accounting on synthetic private traces. No Kaggle session."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import k141_prepare
import k15_draft
from k3local_reads_test import declarations


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=k15_draft.patch(k141_prepare.payload())
        cls.ns=declarations(cls.p)

    def setUp(self):
        scope=tempfile.TemporaryDirectory()
        self.addCleanup(scope.cleanup)
        self.root=Path(scope.name)
        self.ns.update(root=self.root,env={'K15_LIVE':'1'},k13_spec_width=8,emit=lambda *a,**k:None,
                       _k14_safe=lambda phase:None,k14_budget=lambda a,b:None,
                       k11_counts=lambda mode:dict(hist=[9,0,0,0,0],changed=0,peak_relative=0),
                       k11p_totals=lambda gs:({'attention':12},{'bytes':202,'reload_bytes':10,'compute_ns':21}))

    def pair(self,live=True,change=False,rejection=0):
        prompt=self.ns['K15_DRAFT_PROMPT']
        root=self.root
        def fake_http(text,until):
            self.assertEqual(text,prompt)
            self.assertEqual((root/'k15-live.once').exists(),live)
            self.assertFalse((root/'k14-token.tmp').read_bytes())
            self.assertFalse((root/'k15-verify.tmp').read_bytes())
            ids=list(range(9))
            if change:
                ids[-1]+=1
            d=7 if live else 0
            a=d-rejection
            if live:
                (root/'k15-verify.tmp').write_text('1 7 %d 1\n'%rejection)
            (root/'k11-server.txt').write_text('0 16 1 11\n2 1 11 12\n1 %d 14 255\n'%(d+1))
            (root/'k11-graphs.jsonl').write_text(json.dumps(dict(batch=d+1,start_ns=15)))
            with (root/'k14-token.tmp').open('w') as f:
                for i,tok in enumerate(ids):
                    print(1000+i*(50000000 if live else 100000000),tok,d if i else 0,a if i else 0,file=f)
            elapsed=1 if live else 2
            return ids,dict(tokens=9,drafted=d,accepted=a,wall_s=elapsed,end_to_end_tps=9/elapsed,
                            token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                            output_sha256='0'*64,max_decode_batch=d+1)
        with patch.dict(self.ns,_k15_http=fake_http):
            value=self.ns['k15_draft_request'](prompt,10000,live)
        for flag in ('k15-live.once','k15-verify.tmp','k14-token.tmp'):
            self.assertFalse((root/flag).exists())
        return value

    def test_exact(self):
        base,live=self.pair(False),self.pair()
        out=self.ns['k15_draft_compare'](*base,*live,8)
        self.assertTrue(out['verified'] and out['exact'] and out['active'])
        self.assertEqual((out['accepted'],out['rejected'],out['live_tps'],out['live_wall_tps']),(7,0,20,9))
        self.assertEqual(out['speedup'],2)
        self.assertFalse(out['scored'])
        self.assertNotIn(' A B C D',json.dumps(out))

    def test_rejection_and_divergence(self):
        base=self.pair(False)
        live=self.pair(change=True,rejection=3)
        out=self.ns['k15_draft_compare'](*base,*live,8)
        self.assertEqual((out['drafted'],out['accepted'],out['rejected']),(7,4,3))
        self.assertFalse(out['verified'] or out['exact'])
        self.assertIsNone(out['speedup'])

    def test_missing_proposals(self):
        _,ref=self.pair(False)
        out=self.ns['k15_draft_summary'](ref,dict(ref,live=True),8)
        self.assertFalse(out['active'] or out['verified'])
        self.assertIsNone(out['acceptance'])

    def test_accounting_rejects_bad_evidence(self):
        _,ref=self.pair(False)
        ids,trial=self.pair()
        for altered in [dict(trial,accepted=1),dict(trial,verification=[[1,7,9,0]]),
                        dict(trial,verification=[[1,4,0,1],[3,3,0,0]]),dict(trial,request_sha256='x'),
                        dict(trial,wall_s=.3),dict(trial,live=False),dict(trial,tps=99)]:
            with self.assertRaises(ValueError):
                self.ns['k15_draft_summary'](ref,altered,8)
        with self.assertRaises(ValueError):
            self.ns['k15_draft_compare'](ids,ref,ids[:-1],trial,8)

    def test_unarmed_and_cleanup(self):
        def failed(*args):
            self.assertTrue((self.root/'k15-live.once').exists())
            raise TimeoutError('synthetic timeout')
        with patch.dict(self.ns,_k15_http=failed),self.assertRaises(TimeoutError):
            self.ns['k15_draft_request']('abc',1000,True)
        self.assertEqual(list(self.root.iterdir()),[])
        for name in ('k13-width','k13-reject.once','k13-reject.audit','k15-rollback.once','k15-rollback.tmp'):
            (self.root/name).touch()
            with self.assertRaises(ValueError):
                self.ns['k15_draft_request']('abc',1000,True)
            (self.root/name).unlink()

    def rollback(self,draft=7,rejected=7,change=False):
        root=self.root
        base=self.pair(False)
        def fake_http(text,until):
            self.assertEqual(text,self.ns['K15_DRAFT_PROMPT'])
            for flag in ('k15-live.once','k15-rollback.once','k15-rollback.tmp','k15-verify.tmp'):
                self.assertEqual((root/flag).read_bytes(),b'')
            ids=list(range(9))
            if change:
                ids[-1]+=15
            if draft:
                (root/'k15-rollback.once').unlink()
                (root/'k15-rollback.tmp').write_text('1 7 125000\n')
                (root/'k15-verify.tmp').write_text('1 7 %d 1\n'%rejected)
            with (root/'k14-token.tmp').open('w') as f:
                for i,tok in enumerate(ids):
                    print(1000+i*100000000,tok,draft if i else 0,draft-rejected if i else 0,file=f)
            return ids,dict(tokens=9,drafted=draft,accepted=draft-rejected,wall_s=1,end_to_end_tps=9,
                            token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                            output_sha256='0'*64,max_decode_batch=draft+1)
        with patch.dict(self.ns,_k15_http=fake_http):
            value=self.ns['k15_rollback'](10000,*base)
        for flag in ('k15-live.once','k15-rollback.once','k15-rollback.tmp','k15-verify.tmp','k14-token.tmp'):
            self.assertFalse((root/flag).exists())
        return value

    def test_rollback_isolated(self):
        value=self.rollback()
        self.assertTrue(value['verified'] and value['attempted'] and value['exact'])
        self.assertFalse(value['scored'])
        self.assertEqual(value['draft'],value['rejected'])
        self.assertEqual(value['tokens_after_correction'],7)
        self.assertNotIn('125000',json.dumps(value))
        self.assertFalse(any('tps' in k or 'wall' in k for k in value))
        self.assertIn('llama_vocab_eos(vocab)',self.ns['K15_FORCE'])

    def test_no_rollback_credit(self):
        missing=self.rollback(0,0)
        self.assertFalse(missing['attempted'] or missing['verified'])
        self.assertEqual(missing['reason'],'no_causal_draft')
        self.assertFalse(self.rollback(change=True)['verified'])
        self.assertFalse(self.rollback(rejected=4)['verified'])

    def test_native_gate_and_ordinary_sampler(self):
        self.assertIn('if \'K15_LIVE\' not in e:',self.p)
        self.assertIn('k15_allow ? slot.get_n_draft_max() : 0',self.ns['K15_GATE'])
        self.assertIn('!slot.spec_is_replay',self.ns['K15_AUDIT'])
        self.assertIn('synth_probs.empty()',self.ns['K15_AUDIT'])
        self.assertEqual(self.ns['k13_spec_flags'](8),['--spec-type','ngram-simple',
            '--spec-ngram-simple-size-n','3','--spec-ngram-simple-size-m','7'])
        sent=[]
        class Http:
            def __init__(self,*args,**kwargs):
                pass
            def request(self,method,endpoint,body,headers):
                sent.append((method,endpoint,json.loads(body)))
                raise TimeoutError('early exit')
            def close(self):
                pass
        class Server:
            def poll(self):
                return 0
        with patch.dict(self.ns,ram_server=Server(),ctl38=lambda mode:None,
                        k11p_partial=lambda *a:None),patch('http.client.HTTPConnection',Http):
            with self.assertRaises(TimeoutError):
                self.ns['_k15_http']('prefix',self.ns['time'].monotonic()+500)
        self.assertEqual(sent,[('POST','/completion',dict(prompt='prefix',n_predict=9,ignore_eos=True,
            return_tokens=True,cache_prompt=False,stream=False,temperature=0,seed=12345))])


if __name__=='__main__':
    unittest.main()
