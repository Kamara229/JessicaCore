"""Offline fixtures only. No Kaggle request or model weight is used."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import k3mod_publish as publisher


URL = 'https://storage.googleapis.com/upload/storage/v1/kaggle?upload_id=PRIVATE-URL'
SLUG = 'kamara-modules-123456'


class Connection:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.sent = []

    def put(self, url, **kwargs):
        assert url == URL and not kwargs['allow_redirects'] and kwargs['stream']
        assert kwargs['auth'](42) == 42
        headers = kwargs['headers']
        assert int(headers['Content-Length']) == len(kwargs['data'])
        self.sent.append((headers['Content-Range'], len(kwargs['data'])))
        args = next(self.replies)
        if isinstance(args, Exception):
            raise args
        code, recorded = args
        return contextlib.nullcontext(Obj(status_code=code, headers={'Range': recorded} if recorded else {}))


class Storage(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.remote = dict(mod_dir=self.folder, json=json)
        exec(publisher.upload_source(), self.remote)
        self.http = Connection([(200, None)]*8)
        self.file = self.module('Kamara-1.0-00003-of-00003.gguf', b'a'*384)
        self.objects = []
        self.created = []
        self.private = True
        self.state = 'ready'
        self.listing = [self.file]
        self.client = Obj(blobs=Obj(blob_api_client=Obj(start_blob_upload=self.start)),
            datasets=Obj(dataset_api_client=Obj(create_dataset=self.create, get_dataset_metadata=self.metadata)))
        self.sdk = Obj(build_kaggle_client=lambda:contextlib.nullcontext(self.client),
                       dataset_status=lambda handle:self.state,
                       dataset_list=lambda mine,search:[Obj(ref='owner/'+SLUG,is_private=True)],
                       dataset_list_files=lambda handle,page_size:Obj(
                           error_message='', next_page_token='',
                           files=[Obj(name=r['name'], total_bytes=r['bytes']) for r in self.listing]))
        mocks = {
            'requests':Obj(Session=lambda:contextlib.nullcontext(self.http)),
            'kagglesdk.blobs.types.blob_api_service':Obj(
                ApiStartBlobUploadRequest=Obj, ApiBlobType=Obj(DATASET='DATASET')),
            'kagglesdk.datasets.types.dataset_api_service':Obj(
                ApiCreateDatasetRequest=Obj, ApiDatasetNewFile=Obj, ApiGetDatasetMetadataRequest=Obj),
        }
        self.enterContext(patch.dict(sys.modules, mocks))
        self.enterContext(patch.object(publisher.time,'sleep',lambda _:None))

    def module(self, name, data):
        (self.folder/name).write_bytes(data)
        return dict(name=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    def start(self, req):
        self.assertEqual(req.type, 'DATASET')
        self.assertIsInstance(req.content_length, int)
        self.objects.append(req)
        return Obj(token='PRIVATE-TOKEN-'+str(len(self.objects)),create_url=URL)

    def create(self, req):
        self.created.append(req)
        return Obj(status='ok',error='')

    def metadata(self, req):
        self.assertEqual(req.owner_slug, 'owner')
        self.assertEqual(req.dataset_slug, SLUG)
        return Obj(error_message='',info=Obj(is_private=self.private,dataset_slug=SLUG))

    def execute(self, code, expr, seconds):
        self.assertNotIn('PRIVATE-TOKEN',code)
        self.assertNotIn(URL,expr)
        exec(code,self.remote)
        return repr(eval(expr,self.remote))

    def send(self, files, probe=None):
        return publisher.publish(self.sdk,'owner',self.execute,files,SLUG,probe)

    def test_upload_and_reuse(self):
        records = [self.file,self.module('kamara-modules.json', b'{}'),
                   self.module('kamara-run.py', b'pass'),self.module('ple.k37', b'hello')]
        self.listing = records
        with contextlib.redirect_stdout(io.StringIO()) as out:
            probe = publisher.probe_upload(self.sdk,self.execute,self.file)
            self.assertFalse(self.created)
            result = self.send(records, probe)
        self.assertEqual(len(self.objects),len(records))
        self.assertEqual(len(self.created),1)
        self.assertTrue(result['verified'] and result['private'])
        self.assertEqual(result['files'], {r['name']:r['bytes'] for r in records})
        self.assertEqual(self.created[0].slug,SLUG)
        self.assertIs(self.created[0].is_private,True)
        self.assertEqual([i.token for i in self.created[0].files], ['PRIVATE-TOKEN-'+str(i) for i in range(1,5)])
        self.assertNotIn('PRIVATE-',out.getvalue()+repr(result)+repr(probe))

    def test_accept_expected_origins_only(self):
        self.assertTrue(publisher._mod_destination(URL))
        for bad in ('http://storage.googleapis.com/test?ok=1','https://storage.googleapis.com.attacker/a?x=1',
                    'https://storage.googleapis.com@invalid.test/test?x=1','https://x@storage.googleapis.com/a?x=1',
                    'https://storage.googleapis.com/a?x=1#test','https://storage.googleapis.com/a',
                    'https://storage.googleapis.com:8765/a?x=1','https://www.googleapis.com/drive/a?x=1'):
            self.assertFalse(publisher._mod_destination(bad))

    def test_digest_and_identity(self):
        for f in (dict(self.file,sha256='0'*64),dict(self.file,bytes=5)):
            with self.assertRaises(RuntimeError):
                self.send([f])
        link = self.folder/'link.gguf'
        link.symlink_to(self.folder/self.file['name'])
        with self.assertRaises(RuntimeError):
            self.send([dict(self.file,name=link.name)])
        self.assertFalse(self.http.sent)
        self.assertFalse(self.created)

    def test_invalid_list(self):
        probe = publisher.probe_upload(self.sdk,self.execute,self.file)
        for files in ([], [self.file,self.file], [dict(self.file,name='../outside')],
                      [dict(self.file,sha256='f'*64)], [dict(self.file,name='a b')]):
            with self.assertRaises(ValueError):
                self.send(files,probe)
        self.assertEqual(len(self.objects),1)
        self.assertFalse(self.created)

    def test_private_required(self):
        self.private = False
        with self.assertRaisesRegex(ValueError,'private metadata'):
            self.send([self.file])
        self.assertEqual(len(self.created),1)

    def test_listing_fallback_and_conflict(self):
        self.private = None
        self.assertTrue(publisher._private(self.sdk,self.client,'owner',SLUG))
        self.sdk.dataset_list = lambda mine,search:[Obj(ref='other/'+SLUG,is_private=True)]
        self.assertFalse(publisher._private(self.sdk,self.client,'owner',SLUG))
        self.private = True
        self.sdk.dataset_list = lambda mine,search:[Obj(ref='owner/'+SLUG,is_private=False)]
        with self.assertRaisesRegex(ValueError,'listing mismatch'):
            publisher._private(self.sdk,self.client,'owner',SLUG)

    def test_processing_error(self):
        self.state = 'error'
        with self.assertRaisesRegex(ValueError,'processing failed'):
            self.send([self.file])

    def test_redact_transfer(self):
        self.http = Connection([(403,None)])
        with self.assertRaises(RuntimeError) as err:
            self.send([self.file])
        self.assertIn('403', str(err.exception))
        self.assertNotIn('PRIVATE-', str(err.exception))
        self.assertFalse(self.created)
        def fail(*args):
            raise ConnectionError('PRIVATE-TOKEN '+URL)
        with self.assertRaises(RuntimeError) as err:
            publisher.probe_upload(self.sdk, fail, self.file)
        self.assertNotIn('PRIVATE-', str(err.exception))

    def test_recovery_probe_and_partial_ack(self):
        self.http = Connection([ConnectionError(URL),(308,'bytes=0-112'),(308,'bytes=0-255'),(201,None)])
        result = self.send([self.file])
        self.assertTrue(result['verified'])
        self.assertEqual(self.http.sent, [('bytes 0-383/384',384),('bytes */384',0),
                                        ('bytes 113-383/384',271),('bytes 256-383/384',128)])

    def test_bounded_window_and_offsets_over_four_gib(self):
        start = 37_568_095_648-64
        http = Connection([(308,'bytes=0-%d' % (start+31)),(200,None)])
        for k in (0,32):
            self.assertEqual(publisher._mod_put(http,URL,b'x'*32,start+k,start+64),0)
        self.assertEqual(http.sent[-1],('bytes 37568095616-37568095647/37568095648',32))
        big = self.module('large.gguf',b's' * (32 << 20)+b'123')
        self.listing = [big]
        self.http = Connection([(308,'bytes=0-33554431'),(200,None)])
        with patch.object(os,'preadv',side_effect=OSError(22,'direct unavailable')):
            result = self.send([big])
        self.assertTrue(result['verified'])
        self.assertEqual([n for _,n in self.http.sent],[32<<20,3])

    def test_reject_bad_range_or_early_success(self):
        for reply in ((308,'bytes=0-900'),(308,'bytes=2-3'),(308,'invalid'),(200,None),(307,None)):
            self.assertNotEqual(publisher._mod_put(Connection([reply]),URL,b's',0,100),0)
        self.assertNotEqual(publisher._mod_put(Connection([(500,None)]*12),URL,b's',0,1),0)


if __name__ == '__main__':
    unittest.main()
