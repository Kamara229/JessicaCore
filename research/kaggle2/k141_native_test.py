"""Exercise the combined patches against the pinned b12966 CPU sources."""
import unittest
from unittest.mock import patch
import k14_native_test
from k141_prepare import payload


class Integrated(unittest.TestCase):
    def test_native(self):
        with patch.object(k14_native_test,'payload',payload):
            k14_native_test.Native().test_combined_native()


if __name__ == '__main__':
    unittest.main()
