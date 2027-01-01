"""Synthetic IQ2 records only. No model, network or Kaggle allocation."""
import json
import random
import unittest

import k16_calibri
import k16_prepare
import k17_bank as bank
from k3local_reads_test import declarations


class Bank(unittest.TestCase):
    def test_both_layouts(self):
        for fmt,n in [(1,422400),(2,524800)]:
            rng=random.Random(700+fmt)
            model=bank.kb_fit(fmt,[bytes(n)])
            books=bank.kb_load(fmt,model)
            for raw in (bytes(n),rng.randbytes(n),bytes([255])*n,rng.randbytes(n//2)+bytes(n//2)):
                self.assertEqual(bank.kb_join(fmt,*bank.kb_fields(fmt,raw)),raw)
                frame,extra=bank.kb_pack(fmt,raw,books)
                self.assertLessEqual(len(frame),n)
                self.assertEqual(bank.kb_unpack(fmt,frame,books),raw)
            self.assertGreater(extra,0)
            for bad in (frame[:-1],frame+b'x',b'\xff'+frame[1:]):
                with self.assertRaises(ValueError):
                    bank.kb_unpack(fmt,bad,books)
            with self.assertRaises(ValueError):
                bank.kb_load(fmt,model[:5]+bytes(len(model)-5))

    def test_emitted(self):
        src=bank.patch(k16_calibri.patch(k16_prepare.payload()))
        ns=declarations(src)
        study={'__name__':'trial'}
        exec(ns['_K16_CODEC_CHILD'],study)
        self.assertIn("item['calibri']=kb_study(fmt,train,test)",ns['_K16_CODEC_CHILD'])
        for fmt,(name,n) in enumerate([('IQ2_XXS',422400),('IQ2_S',524800)],1):
            rng=random.Random(190+fmt)
            training=[rng.randbytes(n//10)+bytes(n-n//10) for _ in range(4)]
            test=[rng.randbytes(n) if i%4==0 else bytes(n//2)+rng.randbytes(n//2)
                  for i in range(12)]
            info=study['kb_study'](fmt,training,test)
            self.assertEqual(info['raw_fallback'],3)
            self.assertTrue(info['smaller_bytes'])
            row=dict(format=name,calibration=4,heldout=12,raw_bytes=12*n,calibri=info)
            self.assertTrue(bank.check(json.loads(json.dumps(row))))
            for k,v in [('verified_records',11),('raw_fallback',12),('header_bytes',0),
                        ('exact',False),('decode_ns',0),('packed_bytes',1),('page_bytes',1)]:
                with self.assertRaises(ValueError):
                    bank.check(dict(row,calibri=dict(info,**{k:v})))


if __name__=='__main__':
    unittest.main()
