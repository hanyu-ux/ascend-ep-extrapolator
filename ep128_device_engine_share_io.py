"""Resolve one completed native-engine case without opening raw captures.

Only the current engine summary namespace or an explicit standalone case JSON
is accepted. A missing summary never falls back to an old swimlane monolith.
"""

from pathlib import Path, PureWindowsPath

import profile_ep128 as core
from ep128_json_stream import read_json


_CASE_FIELDS = {key: None for key in (
    "case", "rank", "bs", "S", "status", "error", "export_version", "capture_mode",
    "actual_bs_status", "batch_identity_scope", "declaration_validation", "input_identity_validation",
    "source_model", "diagnostic_config", "kernel_path", "kernel_sha256", "trace_path", "trace",
    "rounds", "host_events", "device_anchors", "device_task_links",
)}
_CASE_FIELDS.update(host_scan={"device_trace_metadata_events": None},
                    device_engines={"schema": None, "tasks": None})
_SUMMARY_FIELDS = {"schema": None, "rank": None,
                   "cases": {"case": None, "rank": None, "case_file": None}}


def _stamp(path):
    stat = core._io_path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _case_file(directory, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Selected engine-summary entry has no relative case_file")
    raw = Path(value)
    windows = PureWindowsPath(value)
    if raw.is_absolute() or raw.anchor or windows.drive or windows.root:
        raise ValueError("Engine-summary case_file must be a relative path")
    # Saved Windows summaries remain readable in cross-platform validation.
    target = core._source_path(directory / Path(value.replace("\\", "/")))
    if not target.is_relative_to(directory):
        raise ValueError("Engine-summary case_file escapes the source directory")
    return target


def load_existing_case(source, *, case_name="bs2-s7", rank="dp4"):
    """Return the projected case, exact input hash, and protected source paths.

    The selected case file is traversed once through EOF. Its SHA256 is taken
    from that same streaming traversal, without a second read for hashing.
    Kernel/trace paths are protected as metadata only; neither is opened.
    """
    if not isinstance(case_name, str) or not case_name:
        raise ValueError("Expected a nonempty exact case name")
    if not isinstance(rank, str) or not rank or any(char not in
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-" for char in rank):
        raise ValueError("Expected a simple exact rank identifier")
    source = core._source_path(source)
    protected = set()
    summary_stats, summary_path, summary_stamp = {}, None, None
    if core._io_path(source).is_dir():
        summary_path = source / ("u_device_engines_" + rank + "_summary.json")
        if not core._io_path(summary_path).is_file():
            raise ValueError("No native device-engine summary found: " + str(summary_path) +
                             "; old swimlane directories/monoliths are not used as a fallback")
        summary_stamp = _stamp(summary_path)
        summary = read_json(summary_path, select_fields=_SUMMARY_FIELDS, stats=summary_stats)
        if not isinstance(summary, dict) or not isinstance(summary.get("cases"), list):
            raise ValueError("Expected a native device-engine summary with a top-level cases array")
        if summary.get("rank") != rank:
            raise ValueError("Engine summary rank differs from requested " + rank)
        matches = [entry for entry in summary["cases"] if isinstance(entry, dict)
                   and entry.get("case") == case_name and entry.get("rank") == rank]
        if len(matches) != 1:
            raise ValueError("Expected exactly one engine-summary case/rank: " + case_name + " / " + rank)
        selected_path = _case_file(source, matches[0].get("case_file"))
        protected.add(summary_path)
    else:
        if source.name == "u_swimlane_" + rank + ".json":
            raise ValueError("An old swimlane monolith is not a standalone native-engine case; "
                             "provide the completed engine output directory or its case JSON")
        selected_path = source
    selected_stamp = _stamp(selected_path)
    stats = {}
    case = read_json(selected_path, select_fields=_CASE_FIELDS, stats=stats)
    if not isinstance(case, dict) or case.get("case") != case_name or case.get("rank") != rank:
        raise ValueError("Standalone case identity differs from requested " + case_name + " / " + rank +
                         "; aggregate/old swimlane JSON is not automatically selected")
    engines = case.get("device_engines")
    if not isinstance(engines, dict) or not isinstance(engines.get("tasks"), list):
        raise ValueError("Selected case has no saved native device-engine task catalog")
    if _stamp(selected_path) != selected_stamp or (summary_path is not None and _stamp(summary_path) != summary_stamp):
        raise ValueError("Existing engine evidence changed while resolving the selected case")
    protected.add(selected_path)
    for key in ("kernel_path", "trace_path"):
        value = case.get(key)
        if isinstance(value, str) and value:
            path = Path(value).expanduser()
            protected.add(core._source_path(path if path.is_absolute() else selected_path.parent / path))
    source_info = {"path": str(selected_path), "sha256": stats["sha256"], "bytes": stats["bytes_read"],
                   "parser_max_buffer_bytes": stats["max_buffer_bytes"],
                   "read_mode": "ONE_PASS_EXISTING_CASE_PROJECTION",
                   "scope": "Existing output JSON only; no kernel CSV or raw trace is opened"}
    if summary_path is not None:
        source_info.update(source_summary_path=str(summary_path), source_summary_sha256=summary_stats["sha256"])
    return case, source_info, protected
