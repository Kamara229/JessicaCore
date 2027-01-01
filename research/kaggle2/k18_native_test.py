"""Compile the complete emitted CPU and server hooks, including overlap counters."""
import unittest
from unittest.mock import patch
import k11p_native_test
import k14_native_test
from k18_prepare import payload


class Integrated(unittest.TestCase):
    def test_native(self):
        p=payload()
        # This version inserts new timing snapshots in the emitted profiler.
        read=k11p_native_test.read
        def generated(name):
            if name=='k11p_expert.py':
                return p[p.index('K11E_FIELDS = ('):p.index('def k11p_patch(src):')]
            return read(name)
        with patch.object(k14_native_test,'payload',return_value=p), \
                patch.object(k11p_native_test,'read',side_effect=generated):
            k14_native_test.Native().test_combined_native()


if __name__ == '__main__':
    unittest.main()
