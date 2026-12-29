"""Offline predecessor and privacy tests. Never contact Actions or Kaggle."""
import hashlib
import io
import json
import unittest
from unittest.mock import patch
import zipfile

import k11p_after as gate


def snapshot(job='completed',run='completed',conclusion='success'):
    return (dict(id=gate.RUN,head_sha=gate.SHA,head_branch='research/kamara-moe-pool-test',
                 run_attempt=1,status=run,conclusion=conclusion,path='.github/workflows/kamara-k11.yml'),
            dict(id=gate.JOB,run_id=gate.RUN,head_sha=gate.SHA,name='compare',status=job,
                 run_attempt=1,conclusion=conclusion))


def encoded(*samples):
    return [json.dumps(x).encode() for pair in samples for x in pair]


class Gating(unittest.TestCase):
    def test_no_pending_preemption(self):
        states=encoded(snapshot('pending','pending'),snapshot('queued','in_progress'),
                       snapshot('in_progress','in_progress'))
        waits=[]
        with patch.object(gate,'get',side_effect=states):
            gate.predecessor('wait',clock=lambda:0,sleep=waits.append)
        self.assertEqual(waits,[60,60])
        states=encoded(snapshot('completed','in_progress'),snapshot())
        waits.clear()
        with patch.object(gate,'get',side_effect=states):
            self.assertEqual(gate.predecessor('check',clock=lambda:0,sleep=waits.append),snapshot())
        self.assertEqual(waits,[10])

    def test_foreign_jobs_and_reruns(self):
        for i,k,v in [(0,'id',1),(0,'head_sha','bad'),(0,'run_attempt',2),
                      (1,'name','preflight'),(1,'run_id',1),(1,'id',1),(1,'head_sha','bad')]:
            pair=snapshot()
            pair[i][k]=v
            with patch.object(gate,'get',side_effect=encoded(pair)),self.assertRaises(ValueError):
                gate.predecessor('check')

    def test_filter_artifact(self):
        train=dict(fit=48,sha256='a'*64,data_sha256='b'*64,raw='PRIVATE')
        rows=[dict(id=k,answer_sha256='c'*64,answer='PRIVATE') for k in gate.IDS]
        report=dict(training=train,verified=True,suite_sha256=gate.SUITE,arms=[
            dict(variant=v,rows=rows) for v in ('baseline','adaptive')])
        status=dict(closed=True,kernel_closed=True,cancel_accepted=True,verified=True)
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w') as z:
            z.writestr('cpu-report.json',json.dumps(report))
            z.writestr('cpu-closure.json',json.dumps(status))
            z.writestr('../untrusted','PRIVATE')
        raw=stream.getvalue()
        item=dict(name='kamara-11-measurements-'+str(gate.RUN),id=8,expired=False,
                  digest='sha256:'+hashlib.sha256(raw).hexdigest())
        with patch.object(gate,'get',side_effect=[json.dumps(dict(artifacts=[item])),raw]):
            result=gate.prior(*snapshot(),gate.evidence())
        self.assertTrue(result['verified'] and result['closed'])
        self.assertEqual(result['training']['fit'],48)
        self.assertEqual(result['answers']['adaptive']['speed-3'],'c'*64)
        self.assertNotIn('PRIVATE',json.dumps(result))
        item['digest']='bad'
        with patch.object(gate,'get',side_effect=[json.dumps(dict(artifacts=[item])),raw]),self.assertRaises(ValueError):
            gate.evidence()

    def test_terminal_failure_and_partial_metadata(self):
        run,job=snapshot(conclusion='failure')
        positive=(b'2026-12-29T16:00:12.23Z K3CAL_SESSION_REQUESTING\n'
                  b'K3CAL_KERNEL_CLOSED\nK3CAL_CLEANUP {"ids":1,"accepted":1,"requested":true}\n')
        with patch.object(gate,'get',return_value=positive):
            result=gate.prior(run,job,{})
        self.assertTrue(result['closed'])
        self.assertFalse(result['verified'])
        self.assertEqual(result['training'],{})
        for bad in (b'',positive.replace(b'accepted":1',b'accepted":0'),
                    positive.replace(b'K3CAL_KERNEL_CLOSED',b'JUPYTER_KERNEL_DELETE_UNCONFIRMED'),
                    positive+b'K3CAL_NO_SESSION_REQUESTED\n',b'K3CAL_KERNEL_CLOSED\n'):
            with patch.object(gate,'get',return_value=bad),self.assertRaises(ValueError):
                gate.prior(run,job,{})
        with patch.object(gate,'get',return_value=b'K3CAL_NO_SESSION_REQUESTED\n'):
            result=gate.prior(run,job,{'cpu-closure.json':{'closed':False}})
        self.assertTrue(result['no_session'])
        self.assertFalse(result['closed'] or result['verified'])

    def test_signed_redirect_no_token(self):
        class Opener:
            def __init__(self,target):
                self.target=target
                self.calls=[]
            def open(self,q,timeout):
                self.calls.append(q.get_header('Authorization'))
                if len(self.calls)==1:
                    raise gate.HTTPError(q.full_url,302,'redirect',{'Location':self.target},None)
                return io.BytesIO(b'zip')
        good=Opener('https://production.blob.core.windows.net/file?sig=test')
        with patch.dict(gate.os.environ,GH_TOKEN='synthetic'),patch.object(gate,'build_opener',return_value=good):
            self.assertEqual(gate.download('test'),b'zip')
        self.assertEqual(good.calls,['Bearer synthetic',None])
        bad=Opener('https://blob.core.windows.net.evil.test')
        with patch.dict(gate.os.environ,GH_TOKEN='synthetic'),patch.object(gate,'build_opener',return_value=bad):
            with self.assertRaises(ValueError):
                gate.download('test')
        self.assertEqual(len(bad.calls),1)


if __name__=='__main__':
    unittest.main()
