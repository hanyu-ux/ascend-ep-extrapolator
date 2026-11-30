"""Write full device evidence in its worker; merge only small CSV file parts.

No case evidence tree crosses the process boundary or is decoded again to build
the final CSVs. Inputs stay read-only. Timestamp conversion mutates only the new
analysis result, preserving the established JSON wire representation.
"""

from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
import shutil
import tempfile

import profile_ep128 as core


TABLE_KINDS = ("tasks", "rounds", "phases", "status", "communication_envelopes")
STAMP_KEYS = {"start_ns", "end_ns", "origin_ns", "timestamp_ns", "clock_offset_ns",
              "csv_start_ns", "trace_start_ns"}


def wire_in_place(value, key=""):
    """Match swimlane ``wire`` JSON without cloning the evidence tree.

    JSON emits tuples as arrays already. Their elements have no field key, so
    only their nested mutable containers require traversal, not replacement.
    """
    if isinstance(value, dict):
        for name, child in value.items():
            value[name] = wire_in_place(child, name)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            value[index] = wire_in_place(child)
    elif isinstance(value, tuple):
        for child in value:
            wire_in_place(child)
    elif type(value) is int and (key in STAMP_KEYS or key.endswith("_start_ns") or key.endswith("_end_ns")):
        return str(value)
    return value


def save_case(entry, index, out, rank, write_tables, progress=None):
    """Persist one full result and return only its small manifest metadata.

    CSV tables are produced while this result is already in worker memory. The
    final JSON is published only after all five table parts have been written.
    ``write_tables`` is the existing table writer, not a second JSON reader.
    """
    out = Path(out)
    stem = "u_device_engines_" + rank
    name = "case-" + str(index + 1).zfill(6)
    case_file = out / (stem + "_cases") / (name + ".json")
    part_dir = out / (stem + "_case_csv") / name
    wire_in_place(entry)
    if progress:
        progress(entry["case"] + ": saving full evidence and CSV parts (no IPC evidence tree)")
    parts = write_tables((entry,), part_dir, rank, progress)
    if len(parts) != len(TABLE_KINDS):
        raise ValueError("Device engine table writer did not return all five CSVs")
    core.atomic_json(core._io_path(case_file), entry, progress)
    engines = entry.get("device_engines") or {}
    summary = {key: entry.get(key) for key in
               ("case", "rank", "bs", "S", "status", "error", "trace_passes", "selected_round_count")}
    summary.update(case_file=str(case_file.relative_to(out)), task_count=engines.get("task_count"),
                   classification_counts=engines.get("classification_counts"),
                   physical_task_counts=engines.get("physical_task_counts"),
                   diagnostic_count=len(engines.get("diagnostics") or []),
                   diagnostic_counts=dict(Counter(row.get("status", "UNKNOWN") for row in engines.get("diagnostics") or [])),
                   source_reuse=(entry.get("device_task_links") or {}).get("source_reuse"))
    return {"case_file": str(case_file), "csv_parts": {kind: str(path) for kind, path in zip(TABLE_KINDS, parts)},
            "summary": summary}


@contextmanager
def _atomic_binary_writer(path):
    """The binary equivalent of core.atomic_writer, including Windows close."""
    path = core._io_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix="." + path.name + ".", delete=False) as stream:
            temporary = Path(stream.name)
            yield stream
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def merge_case_csvs(cases, out, rank, progress=None):
    """Concatenate case parts in manifest order, preserving exact CSV bytes.

    Only fixed field-name headers are read as lines. Data is copied as bounded
    binary chunks, including quoted multiline or arbitrarily large fields. All
    final files remain unchanged if an input read/header check fails.
    """
    out = Path(out)
    paths = [out / ("u_device_engines_" + rank + "_" + kind + ".csv") for kind in TABLE_KINDS]
    headers = {}
    with ExitStack() as stack:
        writers = {kind: stack.enter_context(_atomic_binary_writer(path)) for kind, path in zip(TABLE_KINDS, paths)}
        found_case = False
        for metadata in cases:
            found_case = True
            for kind, writer in writers.items():
                if progress:
                    progress(metadata["summary"]["case"] + ": merging " + kind + " CSV part")
                with core._io_path(metadata["csv_parts"][kind]).open("rb") as source:
                    header = source.readline()
                    if not header.startswith(b"\xef\xbb\xbf") or not header.endswith(b"\n"):
                        raise ValueError("Invalid device engine CSV part header: " + str(source.name))
                    if kind not in headers:
                        headers[kind] = header
                        writer.write(header)
                    elif header != headers[kind]:
                        raise ValueError("Device engine CSV part headers differ: " + kind)
                    shutil.copyfileobj(source, writer, length=1024 * 1024)
        if not found_case:
            raise ValueError("No completed device engine case CSV parts")
    return paths
