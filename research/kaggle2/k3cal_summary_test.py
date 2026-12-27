"""Synthetic fixture checks. Never use real model or historical scores."""
import base64
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from k3cal_summary import KNOWN, MANDATORY, render, summarize


def make_row(key, arm):
    return dict(id=key, domain=KNOWN[key], arm=arm, complete=True,
                correct=arm=='adapted' or not key.startswith('cal-') or not key.endswith('01'),
                applied=2, peak_delta=.08, seconds=2, tokens=5, rss_kib=900)


class SummaryTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bin = self.root/'k3cal-adapter.bin'
        self.raw = struct.pack('<5i', 3816, 2560, 248320, 1, 7) + bytes(68*2560+64)
        self.info = {}
        for phase, ids in [('learn', MANDATORY[:12]), ('verify', MANDATORY[12:])]:
            folder = self.root / f'kamara-k3-cal-{phase}-1'
            folder.mkdir()
            shared = dict(phase=phase, active=True, adapter_sha256=hashlib.sha256(self.raw).hexdigest(),
                          training=dict(fit=64, dev=16, features=120, rank=8, chosen=.5,
                                        dev_passed=True, scores=[]))
            cp = dict(shared, identity=dict(exam='shared'),
                      adapter_b64=base64.b64encode(self.raw).decode())
            report = dict(shared, verified=True, original_shards_restored=True, errors=[],
                          results=[make_row(k,a) for k in ids for a in ('base','adapted')])
            health = dict(phase=phase, closed=True, cancelled=True)
            self.info[phase] = (folder, cp, report, health)

    def run_summary(self):
        for folder, cp, report, health in self.info.values():
            for name, data in [('checkpoint.json',cp),('report.json',report),('health.jsonl',health)]:
                if data:
                    (folder/('cpu-'+name)).write_text(json.dumps(data))
        out = summarize(self.root,self.root)
        json.dumps(out,allow_nan=False)
        self.assertFalse(out['promotion'])
        self.assertIn('research only',render(out))
        return out

    def test_complete(self):
        out = self.run_summary()
        self.assertTrue(out['quality_passed'])
        self.assertEqual((out['paired'], out['controls']['paired']), (24,5))
        self.assertEqual(self.bin.read_bytes(), self.raw)
        self.assertEqual(len(out['gained']),4)
        self.assertEqual(out['timing']['adapted']['tokens_per_second'],2.5)
        self.assertEqual(out['timing']['adapted']['peak_rss_kib'],900)
        self.assertIsNone(out['timing']['adapted']['max_sampled_rss_kib'])

    def test_shared_peak_and_current_rss(self):
        self.info['learn'][2]['results'][0].update(rss_kib=450,peak_rss_kib=1400)
        metrics=self.run_summary()['timing']['base']
        self.assertEqual((metrics['peak_rss_kib'],metrics['max_sampled_rss_kib']),(1400,450))

    def test_control_loss(self):
        row = self.info['verify'][2]['results'][-1]
        row.update(correct=False, failure='policy', rule=43, node='Call')
        out = self.run_summary()
        self.assertTrue(out['comparison_complete'])
        self.assertFalse(out['quality_passed'])
        self.assertEqual(out['lost'], [row['id']])
        self.assertIn('rule 43',render(out))

    def test_optional_loss(self):
        rows = self.info['verify'][2]['results']
        rows.extend([make_row('k37-semantics-01', arm) for arm in ('base','adapted')])
        rows[-1].update(correct=False)
        out = self.run_summary()
        self.assertEqual(out['optional']['paired'],1)
        self.assertEqual(out['controls']['paired'],5)
        self.assertFalse(out['quality_passed'])

    def test_unfinished_and_missing(self):
        rows = self.info['verify'][2]['results']
        rows.pop(-2)
        rows[0].update(failure='unfinished_generation')
        out = self.run_summary()
        self.assertFalse(out['coverage_complete'])
        self.assertEqual((out['paired'], out['controls']['paired']), (23,4))
        self.assertEqual(len(out['incomplete']),2)
        self.assertFalse(out['lost'])

    def test_progress_only(self):
        folder, _, report, _ = self.info['verify']
        (folder/'cpu-progress.jsonl').write_text(''.join(json.dumps(dict(x,stage='k3cal_result'))+'\n'
                                                       for x in report['results']))
        report.clear()
        out = self.run_summary()
        self.assertFalse(out['technical_verified'])
        self.assertFalse(out['comparison_complete'])
        self.assertTrue(out['phases']['verify']['progress_only'])
        self.assertFalse(self.bin.exists())

    def test_identity_and_digest_and_closure(self):
        _, cp, _, health = self.info['verify']
        self.run_summary()
        cp['identity']['exam'] = 'different'
        self.assertFalse(self.run_summary()['technical_verified'])
        self.assertFalse(self.bin.exists())
        cp['identity']['exam'] = 'shared'
        health['closed'] = False
        self.assertFalse(self.run_summary()['technical_verified'])
        health['closed'] = True
        cp['adapter_b64'] = 'broken'
        self.assertFalse(self.run_summary()['technical_verified'])

    def test_inactive_or_duplicate(self):
        rows = self.info['learn'][2]['results']
        rows[1]['peak_delta'] = 0
        rows.append(rows[2])
        out = self.run_summary()
        self.assertFalse(out['technical_verified'])
        self.assertEqual(out['paired'],22)
        self.assertEqual(out['timing']['base']['n'],29)

    def test_rejected_dev(self):
        for _,cp,_,_ in self.info.values():
            cp['training']['dev_passed']=False
        out = self.run_summary()
        self.assertTrue(out['comparison_complete'])
        self.assertFalse(out['quality_passed'])
        self.assertTrue(out['adapter']['scaled'])


if __name__=='__main__':
    unittest.main()
