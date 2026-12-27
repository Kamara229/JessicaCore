"""Linux memory samples for the CPU runner. Missing counters stay null."""
from pathlib import Path as _ram_Path


def _ram_read(path):
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def _ram_num(text):
    value = text.strip()
    return int(value) if value.isdecimal() else None


def _ram_fields(text):
    fields = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            fields[parts[0].rstrip(":")] = _ram_num(parts[1])
    return fields


def _ram_group(proc, root):
    # Read the server's own group, never substitute the host's total.
    for line in _ram_read(proc / "cgroup").splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        group_id, controllers, path = parts
        if not path.startswith("/") or ".." in path.split("/"):
            continue
        if group_id == "0" and not controllers:
            base = root / path.lstrip("/")
            usage, limit = "memory.current", "memory.max"
        elif "memory" in controllers.split(","):
            base = root / "memory" / path.lstrip("/")
            usage, limit = "memory.usage_in_bytes", "memory.limit_in_bytes"
        else:
            continue
        current = _ram_num(_ram_read(base / usage))
        if current is None:
            continue
        cap = _ram_num(_ram_read(base / limit))
        if cap is not None and cap >= 2**60:  # v1 unlimited sentinel
            cap = None
        stats = _ram_fields(_ram_read(base / "memory.stat"))
        if controllers:
            return current, cap, stats.get("total_cache", stats.get("cache")), stats.get("total_rss", stats.get("rss"))
        return current, cap, stats.get("file"), stats.get("anon")
    return None, None, None, None


def ram_probe(pid):
    """Cheap sample. Process RSS includes mapped pages, cgroup totals overlap it."""
    proc = _ram_Path("/proc") / str(int(pid))
    status = _ram_fields(_ram_read(proc / "status"))
    io = _ram_fields(_ram_read(proc / "io"))
    # Field 3 starts after the final ')' of the command name.
    stat = _ram_read(proc / "stat").rpartition(")")[2].split()
    current, cap, file_bytes, anon_bytes = _ram_group(proc, _ram_Path("/sys/fs/cgroup"))
    return dict(rss_kib=status.get("VmRSS"), peak_rss_kib=status.get("VmHWM"),
                anon_kib=status.get("RssAnon"), file_kib=status.get("RssFile"),
                shmem_kib=status.get("RssShmem"), cgroup_current_bytes=current,
                cgroup_limit_bytes=cap, cgroup_file_bytes=file_bytes,
                cgroup_anon_bytes=anon_bytes, read_bytes=io.get("read_bytes"),
                major_faults=_ram_num(stat[9]) if len(stat) > 9 else None,
                minor_faults=_ram_num(stat[7]) if len(stat) > 7 else None)


def ram_maps(pid, archive=None):
    """Scan smaps at phase boundaries only. Totals count resident pages in KiB."""
    wanted = _ram_Path(archive).name if archive else None
    gguf = ple = total = 0
    seen = False
    kind = None
    try:
        with (_ram_Path("/proc") / str(int(pid)) / "smaps").open(errors="replace") as stream:
            for line in stream:
                if line.startswith("Rss:"):
                    rss = int(line.split()[1])
                    seen = True
                    total += rss
                    if kind == "gguf":
                        gguf += rss
                    elif kind == "ple":
                        ple += rss
                elif "-" in line.split(" ", 1)[0]:
                    fields = line.split(None, 5)
                    name = fields[5].rstrip().removesuffix(" (deleted)").rsplit("/", 1)[-1] if len(fields) == 6 else ""
                    kind = None
                    if name == wanted or name.lower().endswith((".k37a", ".k35")):
                        kind = "ple"
                    elif name.lower().endswith(".gguf"):
                        kind = "gguf"
    except (OSError, ValueError, IndexError):
        seen = False
    return dict(gguf_rss_kib=gguf if seen else None, ple_rss_kib=ple if seen else None,
                smaps_rss_kib=total if seen else None)
