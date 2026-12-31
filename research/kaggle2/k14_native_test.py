"""Build the final patched server and GGML code against the exact CPU source tree."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import k11p_native_test
from k14_prepare import payload
from k3local_reads_test import declarations

SRC = Path(os.environ.get('K3_LLAMA_SRC', Path(__file__).resolve().parents[2]/'upstream')).resolve()


class Native(unittest.TestCase):
    def test_combined_native(self):
        p = payload()
        with patch.object(k11p_native_test.k11_prepare, 'payload', return_value=p):
            k11p_native_test.Native().test_generated_engine()
        ns = declarations(p)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            name = 'tools/server/server-context.cpp'
            for path in (name,'include/llama.h'):
                (src/path).parent.mkdir(parents=True)
                shutil.copyfile(SRC/path, src/path)
            for op in ('k11p_patch_server','k13_patch_blocks','k14_token_patch','k13_spec_patch_server'):
                self.assertEqual(ns[op](src), hashlib.sha256((src/name).read_bytes()).hexdigest())
            flags=['-I'+str(SRC/d) for d in ('tools/server','common','include','ggml/include',
                                              'tools/mtmd','vendor','vendor/nlohmann','.','src')]
            subprocess.run(['g++','-std=c++17','-fsyntax-only',*flags,src/name],check=True,timeout=120)


if __name__ == '__main__':
    unittest.main()
