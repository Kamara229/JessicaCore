import mmap
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research.kaggle2 import k3ram_probe as probe


class MemoryProbeTest(unittest.TestCase):
    @unittest.skipUnless(Path("/proc/self/smaps").exists(), "needs Linux procfs")
    def test_real_process(self):
        pid = os.getpid()
        before = probe.ram_probe(pid)
        self.assertGreater(before["rss_kib"], 0)
        self.assertGreaterEqual(before["peak_rss_kib"], before["rss_kib"])
        self.assertGreaterEqual(before["major_faults"], 0)
        with tempfile.TemporaryDirectory() as folder:
            names = ["a b.gguf", "table.k37a", "aux.k35", "custom.bin"]
            paths = [Path(folder, name) for name in names]
            pages = []
            try:
                for path in paths:
                    path.write_bytes(b"x" * mmap.PAGESIZE)
                    with path.open("rb") as handle:
                        page = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
                        pages.append(page)
                        self.assertEqual(page[0], ord("x"))
                paths[1].unlink()
                maps = probe.ram_maps(pid, paths[-1])
                self.assertGreaterEqual(maps["gguf_rss_kib"], mmap.PAGESIZE // 1024)
                self.assertGreaterEqual(maps["ple_rss_kib"], 3 * mmap.PAGESIZE // 1024)
                self.assertGreaterEqual(maps["smaps_rss_kib"], maps["ple_rss_kib"] + maps["gguf_rss_kib"])
            finally:
                for page in pages:
                    page.close()

    def test_unavailable_proc(self):
        with patch.object(Path, "open", side_effect=PermissionError):
            self.assertTrue(all(x is None for x in probe.ram_probe(1).values()))
            self.assertTrue(all(x is None for x in probe.ram_maps(1).values()))

    def test_status_and_fault_fields(self):
        files = {"status": "VmHWM: 900 kB\nVmRSS: 500 kB\nRssAnon: 50 kB\nRssFile: 450 kB\n",
                 "stat": "101 (name ) x) R 4 5 6 7 8 9 10 11 12 13", "io": "read_bytes: 42\n"}
        with patch.object(probe, "_ram_read", side_effect=lambda path: files.get(path.name, "")):
            row = probe.ram_probe(101)
            self.assertEqual([row[k] for k in ("peak_rss_kib", "rss_kib", "anon_kib", "file_kib",
                                               "major_faults", "minor_faults", "read_bytes")],
                             [900, 500, 50, 450, 12, 10, 42])
            self.assertIsNone(row["cgroup_current_bytes"])

    def test_group_resolution(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "cgroup").write_text("0::/bench\n")
            (root / "memory.current").write_text("999")
            self.assertEqual(probe._ram_group(root, root), (None,) * 4)
            sub = root / "bench"
            sub.mkdir()
            (sub / "memory.current").write_text("1234")
            (sub / "memory.max").write_text("max")
            (sub / "memory.stat").write_text("anon 600\nfile 400\n")
            self.assertEqual(probe._ram_group(root, root), (1234, None, 400, 600))
            (root / "cgroup").write_text("5:memory:/\n")
            sub = root / "memory"
            sub.mkdir()
            (sub / "memory.usage_in_bytes").write_text("800")
            (sub / "memory.limit_in_bytes").write_text("1200")
            (sub / "memory.stat").write_text("total_cache 230\ntotal_rss 502\n")
            self.assertEqual(probe._ram_group(root, root), (800, 1200, 230, 502))


if __name__ == "__main__":
    unittest.main()
