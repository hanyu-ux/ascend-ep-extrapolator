#!/usr/bin/env python3
"""Print one small copy/paste packet from an existing device-engine result.

Default selectors: bs2-s7, dp4, hc-26. No CSV/trace scan or new sampling. Output
is one ASCII JSON line with hashes; copy that entire line, including end=true.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import profile_ep128 as core
from ep128_device_engine_share import export_existing
from ep128_json_stream import read_json


def latest_result(parent, case_name, rank):
    """Inspect only small engine summaries; never fall back to old swimlanes."""
    candidates = []
    for directory in core._io_path(parent).iterdir():
        if not directory.is_dir():
            continue
        summary = directory / ("u_device_engines_" + rank + "_summary.json")
        if not summary.is_file():
            continue
        data = read_json(summary, select_fields={"schema": None, "rank": None, "cases": {
            key: None for key in ("case", "rank", "bs", "S", "status")}})
        matches = [row for row in data.get("cases", []) if row.get("case") == case_name and row.get("rank") == rank]
        if (data.get("schema") == "u_device_engine_export_v1" and data.get("rank") == rank
                and len(matches) == 1 and matches[0].get("status") == "READY"
                and (case_name != "bs2-s7" or (matches[0].get("bs"), matches[0].get("S")) == (2, 7))):
            candidates.append((summary.stat().st_mtime_ns, str(directory), directory))
    if not candidates:
        raise ValueError("No completed native-engine result for " + case_name + " / " + rank + " in current directory")
    return core._source_path(max(candidates)[2])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="Existing engine directory/case JSON; default finds the latest successful matching result here")
    parser.add_argument("--case", default="bs2-s7", dest="case_name")
    parser.add_argument("--rank", default="dp4")
    parser.add_argument("--round", default="hc-26", dest="round_id")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    for name in (args.case_name, args.rank, args.round_id):
        if not name or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-" for c in name):
            parser.error("Case/rank/round identifiers must contain only letters, digits, dots, hyphens or underscores")
    try:
        source = core._source_path(args.source) if args.source is not None else latest_result(Path.cwd(), args.case_name, args.rank)
        parent = source if core._io_path(source).is_dir() else source.parent
        out = args.out if args.out is not None else parent / "single_round_share"
        _, manifest = export_existing(source, out, case_name=args.case_name, rank=args.rank, round_id=args.round_id)
        packet = core._io_path(core._source_path(out) / manifest["parts"][0]).read_bytes()
    except (OSError, ValueError, KeyError, TypeError, UnicodeError) as error:
        parser.error(type(error).__name__ + ": " + str(error))
    sys.stdout.write(packet.decode("ascii"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
