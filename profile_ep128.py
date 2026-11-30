#!/usr/bin/env python3
"""Offline HC layer means, three communication scenarios and per-card throughput.

Standard library only. Measure eight main and three draft layers from native
kernel CSVs, exclude main0 from reference means, and select one shared rank by
its source full-cycle mean before all estimates. The renderer consumes the
results without estimating again.
"""
import argparse
from array import array
import bisect
import collections
import codecs
from contextlib import contextmanager, nullcontext
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from functools import lru_cache
import hashlib
import html
import json
import math
import ntpath
from pathlib import Path
import re
import statistics
import sqlite3
import sys
import tempfile
import time

from ep128_attention_prepare import analyze_attention_prepare
from ep128_interval_index import MaxEndIntervalIndex

SCHEMA_VERSION = 2
PROFILE_VERSION = "20261123.1.u_hotspots"
ACCEPTANCE_SEMANTICS = "mean_output_fraction_including_bonus"
METHOD1_EXTRA_US = 14.0
ESTIMATE_XLSX = "10T模型推理估算.xlsx"

A_PRE = re.compile(r"(?:^|_)HcPre(?:V\d+)?(?:_|$)", re.I)
A_POST = re.compile(r"(?:^|_)HcPost(?:V\d+)?(?:_|$)", re.I)
A_DISPATCH = re.compile(r"MoeDistributeDispatch", re.I)
A_NATIVE_DISPATCH = re.compile(r"(?:aclnn)?MoeDistributeDispatch(?:V([123]))?", re.I)
A_COMBINE = re.compile(r"MoeDistributeCombine", re.I)
A_INDEXER = re.compile(r"LightningIndexer|IndexerTopK|SparseIndexer", re.I)


@dataclass(slots=True)
class ATask:
    row_index: int
    start_ns: int
    end_ns: int
    wait_ns: int
    name: str
    op_type: str
    device_id: str | None
    model_id: str | None
    stream_id: str | None
    task_id: str | None
    context_id: str | None
    batch_id: str | None
    subtask_id: str | None
    input_shapes: str
    output_shapes: str
    input_dtypes: str
    output_dtypes: str
    task_type: str | None
    op_state: str | None
    row_indices: list = field(default_factory=list)
    wait_available: bool = True
    pmu: dict = field(default_factory=dict)

    @property
    def label(self):
        return self.op_type + " " + self.name


def _io_path(value):
    """Use Win32 extended paths for I/O, including long descendants of short roots."""
    path = Path(value)
    if sys.platform != "win32":
        return path
    # Normalize relative paths and dot segments before adding the prefix: Win32
    # does not normalize them in its extended-path namespace. No filesystem I/O.
    name = ntpath.abspath(str(path))
    if not name.startswith(("\\\\?\\", "\\\\.\\")):
        name = "\\\\?\\UNC\\" + name[2:] if name.startswith("\\\\") else "\\\\?\\" + name
    return Path(name)


def _source_path(value):
    """Resolve through the I/O path while keeping report provenance paths ordinary."""
    name = str(_io_path(value).resolve())
    if sys.platform == "win32":
        if name[:8].upper() == "\\\\?\\UNC\\":
            name = "\\\\" + name[8:]
        elif name.startswith("\\\\?\\"):
            name = name[4:]
    return Path(name)


def a_sha(path):
    digest = hashlib.sha256()
    with _io_path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def a_id(value):
    if value is None or str(value).strip() in ("", "N/A", "None", "null"):
        return None
    value = str(value).strip()
    return str(int(value)) if re.fullmatch(r"[+-]?\d+", value) else value


def a_alias(row, names, label, normalize=None):
    entries = []
    for name in names:
        value = row.get(name)
        if value is None or str(value).strip() in ("", "N/A", "None", "null"):
            continue
        entries.append((name, normalize(value) if normalize else str(value).strip()))
    if entries and any(value != entries[0][1] for _, value in entries):
        raise ValueError("conflicting CSV aliases for " + label + ": " + str(entries))
    return entries[0][1] if entries else None


def a_ns(value, label="timestamp", missing=False):
    # Trace JSON already supplies exact Decimal timestamps. Retain the number
    # instead of formatting and reparsing it for every timed event. Other
    # types keep the original conversion and Decimal-context rounding rules.
    decimal_value = type(value) is Decimal
    if not decimal_value and (value is None or str(value).strip() in ("", "N/A", "None")):
        if missing:
            return None
        raise ValueError(label + " is missing")
    try:
        number = value if decimal_value else Decimal(str(value).strip())
        if not number.is_finite():
            raise ValueError(label + " must be finite")
        return int((number * 1000).to_integral_value())
    except (ArithmeticError, ValueError) as error:
        raise ValueError(label + " must be finite microseconds: " + str(value)) from error


def a_exact_ns(value, label):
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        return int(value)
    raise ValueError(label + " must be an exact integer nanosecond string or integer")


_A_PMU_FIELDS = {
    "aicore_time_us": "us", "aiv_time_us": "us",
    "aic_total_cycles": "cycles", "aiv_total_cycles": "cycles",
    "aic_icache_miss_rate": "ratio", "aiv_icache_miss_rate": "ratio",
    "cube_utilization": "ratio", "block_num": "count", "mix_block_num": "count",
}
for _pmu_core, _pmu_pipes in (("aic", ("mac", "vec", "scalar", "mte1", "mte2", "mte3", "fixpipe")),
                              ("aiv", ("mac", "vec", "scalar", "mte1", "mte2", "mte3", "fixpipe"))):
    for _pmu_pipe in _pmu_pipes:
        _A_PMU_FIELDS[_pmu_core + "_" + _pmu_pipe + "_ratio"] = "ratio"
        _A_PMU_FIELDS[_pmu_core + "_" + _pmu_pipe + "_time_us"] = "us"
del _pmu_core, _pmu_pipes, _pmu_pipe


_A_PMU_DOC = "https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_performance_data.md"
_A_PMU_MSPROF_DOC = "https://mstt.readthedocs.io/en/latest/msprof/source/user_guide/profile_data_file_references/"
_A_PMU_EXPORT_SCOPE = ("exported row only; task-based and block/sub-block exports have different core "
                       "aggregation; not inferred as a whole-device total")
_A_PMU_LEGACY_FIELDS = tuple(_A_PMU_FIELDS.items())
_A_PMU_FIELD_INFO = {field: {"unit": unit, "scope": "reported_core_execution",
    "description": "Exporter-reported hardware counter; pipelines can overlap.",
    "source": _A_PMU_MSPROF_DOC, "estimated": False, "aggregation": _A_PMU_EXPORT_SCOPE}
    for field, unit in _A_PMU_LEGACY_FIELDS}
_A_PMU_EXTRA_HEADERS = {}


def _a_register_pmu(field, unit, scope, description, headers, *, estimated=False, source=_A_PMU_DOC,
                    products=None):
    """Register documented names only; retain the exporter's memory units."""
    _A_PMU_FIELDS[field] = unit
    _A_PMU_FIELD_INFO[field] = {"unit": unit, "scope": scope, "description": description,
        "source": source, "source_header": headers[0] if headers else field,
        "products": products, "estimated": estimated, "aggregation": _A_PMU_EXPORT_SCOPE}
    for header in (field, *headers):
        # Retain unit punctuation: GB/s, GB*s and GBs are not interchangeable.
        normalized = re.sub(r"[_\s]", "", header.lower())
        _A_PMU_EXTRA_HEADERS[normalized] = field


# KB is deliberately not converted to bytes: these documents do not resolve
# whether KB is decimal or binary. GM-channel traffic is not equated to HBM
# transactions; cache hits and exporter/core aggregation must be established
# separately before a quantitative external-memory roofline can use it.
for _pmu_name, _pmu_scope in (("read_main_memory", "reported_main_memory"),
        ("write_main_memory", "reported_main_memory"), ("gm_to_l1", "gm_to_l1_channel"),
        ("l0c_to_l1", "internal_l0c_to_l1"), ("l0c_to_gm", "l0c_to_gm_channel"),
        ("gm_to_ub", "gm_to_ub_channel"), ("ub_to_gm", "ub_to_gm_channel")):
    _pmu_raw = _pmu_name + "_datas"
    _a_register_pmu(_pmu_raw + "_kb", "KB", _pmu_scope,
        "Reported transfer amount in KB; KB-to-byte scale is unspecified.",
        (_pmu_raw + "(KB)",), source=_A_PMU_DOC + "#memory-memory-readwrite-bandwidth-rate",
        products="Atlas A2/A3; Ascend 950PR/950DT")

_a_register_pmu("l1_to_gm_datas_kb_estimate", "KB", "l1_to_gm_channel",
    "Estimated L1-to-GM amount; preserve KB without a byte conversion.",
    ("L1_to_GM_datas(KB)(estimate)",), estimated=True,
    source=_A_PMU_DOC + "#memory-memory-readwrite-bandwidth-rate", products="Atlas A2/A3")

# Use explicitly spelled combinations from the product tables, rather than
# expanding an ai* documentation wildcard into unverified AIC/AIV columns.
# In particular AIC UB<->GM is an Atlas-inference entry, not an A2/A3 claim.
for _pmu_raw, _pmu_scope, _pmu_section, _pmu_products in (
        ("aiv_gm_to_ub_bw", "gm_to_ub_channel", "memory", "Atlas A2/A3; Ascend 950PR/950DT"),
        ("aiv_ub_to_gm_bw", "ub_to_gm_channel", "memory", "Atlas A2/A3; Ascend 950PR/950DT"),
        ("aic_gm_to_ub_bw", "gm_to_ub_channel", "memory", "Atlas inference (310P)"),
        ("aic_ub_to_gm_bw", "ub_to_gm_channel", "memory", "Atlas inference (310P)"),
        ("aic_main_mem_read_bw", "reported_main_memory", "memory", "Atlas inference (310P)"),
        ("aic_main_mem_write_bw", "reported_main_memory", "memory", "Atlas inference (310P)"),
        ("aic_l1_read_bw", "internal_l1", "memory", "Atlas A2/A3; Ascend 950PR/950DT; Atlas inference"),
        ("aic_l1_write_bw", "internal_l1", "memory", "Atlas A2/A3; Ascend 950PR/950DT; Atlas inference"),
        ("aic_l0a_read_bw", "internal_l0a", "memoryl0", "Atlas A2/A3; Ascend 950PR/950DT; Atlas inference"),
        ("aic_l0a_write_bw", "internal_l0a", "memoryl0", "Atlas A2/A3; Ascend 950PR/950DT; Atlas inference"),
        ("aic_l0b_read_bw", "internal_l0b", "memoryl0", "Atlas A2/A3; Ascend 950PR/950DT; Atlas inference"),
        ("aic_l0b_write_bw", "internal_l0b", "memoryl0", "Atlas A2/A3; Ascend 950PR/950DT; Atlas inference"),
        ("aic_l0c_read_bw_cube", "internal_l0c_cube", "memoryl0", "Atlas A2/A3; Ascend 950PR/950DT; Atlas inference"),
        ("aic_l0c_write_bw_cube", "internal_l0c_cube", "memoryl0", "Atlas A2/A3; Ascend 950PR/950DT; Atlas inference"),
        ("aic_l0c_read_bw", "internal_l0c_vector", "memoryl0", "Atlas inference (310P)"),
        ("aic_l0c_write_bw", "internal_l0c_vector", "memoryl0", "Atlas inference (310P)"),
        ("aiv_ub_read_bw_vector", "internal_ub_vector", "memoryub", "Atlas A2/A3; Ascend 950PR/950DT"),
        ("aiv_ub_write_bw_vector", "internal_ub_vector", "memoryub", "Atlas A2/A3; Ascend 950PR/950DT"),
        ("aiv_ub_read_bw_scalar", "internal_ub_scalar", "memoryub", "Atlas A2/A3"),
        ("aiv_ub_write_bw_scalar", "internal_ub_scalar", "memoryub", "Atlas A2/A3"),
        ("aic_ub_read_bw_vector", "internal_ub_vector", "memoryub", "Atlas inference (310P)"),
        ("aic_ub_write_bw_vector", "internal_ub_vector", "memoryub", "Atlas inference (310P)"),
        ("aic_ub_read_bw_scalar", "internal_ub_scalar", "memoryub", "Atlas inference (310P)"),
        ("aic_ub_write_bw_scalar", "internal_ub_scalar", "memoryub", "Atlas inference (310P)"),
        ("aiv_ub_read_bw_gm", "ub_to_gm_channel", "memoryub", "Ascend 950PR/950DT"),
        ("aiv_ub_write_bw_gm", "gm_to_ub_channel", "memoryub", "Ascend 950PR/950DT")):
    _pmu_anchor = {"memory": "memory-memory-readwrite-bandwidth-rate", "memoryl0": "memoryl0-l0-readwrite-bandwidth-rate",
                   "memoryub": "memoryub-ub-readwrite-bandwidth-rate"}[_pmu_section]
    _a_register_pmu(_pmu_raw + "_gbps", "GB/s", _pmu_scope,
        "Reported channel bandwidth over the exporter's total-cycle interval; channels are not summed.",
        (_pmu_raw + "(GB/s)",), source=_A_PMU_DOC + "#" + _pmu_anchor, products=_pmu_products)

for _pmu_raw, _pmu_products in (("aic_cube_fops", "Atlas A2/A3; Atlas inference"),
        ("aic_vec_fops", "Atlas inference (310P)"), ("aiv_vec_fops", "Atlas A2/A3")):
    _a_register_pmu(_pmu_raw, "operations", "reported_compute_operations",
        "Reported floating-point operation count; not effective algorithm FLOPs or FLOPs per second.",
        (), source=_A_PMU_DOC + "#arithmeticutilization-execution-time-and-ratios-of-cube-and-vector-instructions",
        products=_pmu_products)

_a_register_pmu("aic_l2_cache_hit_rate", "ratio", "l2_cache",
    "Exporter-reported cache-hit fraction; not a bandwidth utilization measure.", ("aic_l2_cache_hit_rate(%)",),
    source=_A_PMU_DOC + "#l2cache-l2-cache-hit-rate", products="Atlas inference (310P)")

for _pmu_name in ("gm_to_l1", "l0c_to_l1", "l0c_to_gm", "gm_to_ub", "ub_to_gm"):
    _pmu_raw = _pmu_name + "_bw_usage_rate"
    _a_register_pmu(_pmu_raw, "ratio", _pmu_name + "_channel",
        "Reported bandwidth usage for this single transfer channel.", (_pmu_raw + "(%)",),
        source=_A_PMU_DOC + "#memory-memory-readwrite-bandwidth-rate", products="Atlas A2/A3; Ascend 950PR/950DT")
_a_register_pmu("l1_to_gm_bw_usage_rate_estimate", "ratio", "l1_to_gm_channel",
    "Estimated usage fraction of the L1-to-GM transfer channel.",
    ("L1_to_GM_bw_usage_rate(%)(estimate)",), estimated=True,
    source=_A_PMU_DOC + "#memory-memory-readwrite-bandwidth-rate", products="Atlas A2/A3")
del _pmu_name, _pmu_scope, _pmu_raw, _pmu_section, _pmu_products, _pmu_anchor


def _a_pmu_header(header):
    """Resolve optional hardware counters without changing timed-row parsing."""
    raw = str(header).lower().replace("μ", "u").replace("µ", "u").replace("％", "%")
    normalized = re.sub(r"[^a-z0-9]", "", raw)
    extra = _A_PMU_EXTRA_HEADERS.get(re.sub(r"[_\s]", "", raw))
    if extra is not None:
        return extra, .01 if _A_PMU_FIELDS[extra] == "ratio" and "%" in raw else 1.
    if normalized in ("aictime", "aictimeus", "aictimemicroseconds"):
        return "aicore_time_us", 1.
    for field, unit in _A_PMU_LEGACY_FIELDS:
        base = re.sub(r"[^a-z0-9]", "", field[:-3] if unit == "us" else field)
        if unit == "us":
            if normalized in (base, base + "us", base + "microseconds"):
                return field, 1.
            if normalized == base + "ns":
                return field, .001
            if normalized == base + "ms":
                return field, 1000.
        elif normalized in (base, base + "percent", base + "percentage", base + "pct"):
            return field, .01 if unit == "ratio" and ("%" in raw or normalized != base or field == "cube_utilization") else 1.
    return None


class _ANativePmu(dict):
    """Parser-validated native counters, with no extra serialized fields.

    A capture is read completely (including duplicate conflicts) before its
    tasks enter the immutable indexed analysis. Reuse those validated values
    instead of copying/revalidating every counter in every clipped stage.
    Manually constructed task dictionaries still take the validation path.
    """
    __slots__ = ()


@lru_cache(maxsize=8192)
def _a_pmu_value(raw, unit, factor):
    """Pure bounded cache for recurring zero/missing/ratio CSV strings."""
    text = raw.strip()
    if text.lower() in ("", "n/a", "none", "null", "--", "-"):
        return None, False
    text = text.replace("％", "%")
    percent = text.endswith("%")
    try:
        if percent and unit != "ratio":
            raise ValueError("percent suffix is only valid for optional PMU ratios")
        value = float(text[:-1].strip() if percent else text)
        value *= .01 if percent else factor
        if (not math.isfinite(value) or value < 0 or unit == "ratio" and value > 1
                or unit in ("count", "cycles") and not value.is_integer()):
            raise ValueError("invalid optional PMU value")
        return value, False
    except (ValueError, TypeError, OverflowError):
        return None, True


def _a_read_pmu(row, columns):
    values, invalid = {}, set()
    for header, field, factor in columns:
        raw = row.get(header)
        if raw is None:
            continue
        value, invalid_value = _a_pmu_value(raw if isinstance(raw, str) else str(raw),
                                           _A_PMU_FIELDS[field], factor)
        if invalid_value:
            invalid.add(field)
        elif value is not None:
            if field in values and not math.isclose(values[field], value, rel_tol=1e-9, abs_tol=1e-12):
                invalid.add(field)
            else:
                values[field] = value
    for field in invalid:
        values.pop(field, None)
    # Native execution type is useful even when hardware counters were not
    # collected. Keep both columns: generic Task Type=KERNEL must not erase
    # Accelerator Core=AI_CPU, and contradictory native types stay auditable.
    engine_fields = {"tasktype", "coretype", "coretypes", "acceleratorcore",
                     "engine", "enginetype", "executionengine", "processortype",
                     "processor", "devicetype", "kerneltype"}
    hints = [{"location": "csv", "field": key,
              "normalized_field": re.sub(r"[^a-z0-9]", "", key.lower()), "value": value}
             for key, value in row.items() if isinstance(key, str)
             and re.sub(r"[^a-z0-9]", "", key.lower()) in engine_fields
             and value is not None and str(value).strip()]
    if not values and not invalid and not hints:
        return {}
    result = _ANativePmu(metrics=values, invalid_fields=sorted(invalid),
                         core_type=str(row.get("Accelerator Core") or row.get("Task Type") or "").strip())
    if hints:
        result["native_engine_hints"] = hints
    return result


def _a_merge_pmu(left, right):
    """Duplicate native events remain one event, even with optional counters."""
    metrics = dict(left.get("metrics", {}))
    invalid = set(left.get("invalid_fields", ())) | set(right.get("invalid_fields", ()))
    for field, value in right.get("metrics", {}).items():
        if field in metrics and not math.isclose(metrics[field], value, rel_tol=1e-9, abs_tol=1e-12):
            invalid.add(field)
        else:
            metrics[field] = value
    for field in invalid:
        metrics.pop(field, None)
    constructor = _ANativePmu if isinstance(left, _ANativePmu) and isinstance(right, _ANativePmu) else dict
    result = constructor(metrics=metrics, invalid_fields=sorted(invalid),
                         core_type=left.get("core_type") or right.get("core_type") or "")
    kinds = list(dict.fromkeys(str(kind) for item in (left, right)
                              for kind in (item.get("core_types") or [item.get("core_type")]) if kind))
    if len(kinds) > 1:
        result["core_types"] = kinds
    hints = []
    for item in (left, right):
        for hint in item.get("native_engine_hints", []):
            if hint not in hints:
                hints.append(hint)
    if hints:
        result["native_engine_hints"] = hints
    return result


def read_capture(path, rank):
    """Keep original row references and metadata; deduplicate identical events."""
    path = _source_path(path)
    access = _io_path(path)
    before = access.stat()
    tasks, seen, devices, duplicates, warnings = [], {}, set(), 0, []
    with access.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        normalized_headers = [str(name).strip() for name in reader.fieldnames or []]
        if len(set(normalized_headers)) != len(normalized_headers):
            raise ValueError(str(path) + ": duplicate CSV header")
        reader.fieldnames = normalized_headers
        headers = set(normalized_headers)
        pmu_columns = [(header, *resolved) for header in normalized_headers
                       if (resolved := _a_pmu_header(header)) is not None]
        for alternatives in (("Name", "Op Name"), ("Start Time(us)", "Start Time (us)"),
                             ("Duration(us)", "Duration (us)")):
            if not headers.intersection(alternatives):
                raise ValueError(str(path) + ": missing CSV column " + alternatives[0])
        for index, row in enumerate(reader, 1):
            if None in row:
                raise ValueError(str(path) + f": extra fields in data record {index}")
            stamp = a_alias(row, ("Start Time(us)", "Start Time (us)"), "start",
                            lambda value: a_ns(value, "start"))
            if stamp is None:
                warnings.append(f"data record {index}: no device start; not a timed task")
                continue
            duration = a_alias(row, ("Duration(us)", "Duration (us)"), "duration",
                               lambda value: a_ns(value, "duration"))
            if duration is None or duration < 0:
                raise ValueError(str(path) + f": invalid duration in data record {index}")
            name = a_alias(row, ("Name", "Op Name"), "name")
            if not name:
                raise ValueError(str(path) + f": missing name in data record {index}")
            metadata = {}
            for key, aliases in {
                "device_id": ("Device_id", "Device ID", "Device Id", "device_id"),
                "model_id": ("Model ID", "Model Id", "model_id"),
                "stream_id": ("Stream ID", "Stream Id", "stream_id"),
                "task_id": ("Task ID", "Task Id", "task_id"),
                "context_id": ("Context ID", "Context Id", "context_id"),
                "batch_id": ("Batch ID", "Batch Id", "batch_id"),
                "subtask_id": ("Subtask ID", "Subtask Id", "SubTask ID", "subtask_id"),
            }.items():
                metadata[key] = a_alias(row, aliases, key, a_id)
            if metadata["device_id"] is not None:
                devices.add(metadata["device_id"])
            wait = a_alias(row, ("Wait Time(us)", "Wait Time (us)"), "wait",
                           lambda value: a_ns(value, "wait"))
            if wait is not None and wait < 0:
                raise ValueError("negative Wait Time in data record " + str(index))
            values = dict(start_ns=stamp, end_ns=stamp + duration, wait_ns=wait or 0, wait_available=wait is not None,
                          name=name, op_type=str(row.get("Type") or "").strip(), **metadata,
                          input_shapes=str(row.get("Input Shapes") or ""),
                          output_shapes=str(row.get("Output Shapes") or ""),
                          input_dtypes=str(row.get("Input Data Types") or ""),
                          output_dtypes=str(row.get("Output Data Types") or ""),
                          task_type=a_alias(row, ("Task Type", "Accelerator Core"), "task_type")
                          if not (row.get("Task Type") and row.get("Accelerator Core"))
                          else str(row["Task Type"]).strip(),
                          op_state=a_alias(row, ("OP State", "Op State"), "op_state"))
            key = tuple(values.items())
            pmu = _a_read_pmu(row, pmu_columns)
            if key in seen:
                duplicates += 1
                seen[key].row_indices.append(index)
                seen[key].pmu = _a_merge_pmu(seen[key].pmu, pmu)
            else:
                task = ATask(row_index=index, row_indices=[index], pmu=pmu, **values)
                seen[key] = task
                tasks.append(task)
    if len(devices) > 1:
        raise ValueError(str(path) + ": multiple device IDs " + str(sorted(devices)))
    if not tasks or not any(task.end_ns > task.start_ns for task in tasks):
        raise ValueError(str(path) + ": no timed device tasks")
    digest = a_sha(path)
    after = access.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(str(path) + ": CSV changed while being read; wait for export to complete")
    return {"rank": str(rank), "path": str(path), "sha256": digest,
            "tasks": sorted(tasks, key=lambda task: (task.start_ns, task.end_ns, task.row_index)),
            "device_id": next(iter(devices)) if devices else None, "duplicate_rows": duplicates,
            "parse_warnings": warnings}


def a_union(intervals):
    output = []
    for left, right in sorted(intervals):
        if right <= left:
            continue
        if output and left <= output[-1][1]:
            output[-1] = (output[-1][0], max(output[-1][1], right))
        else:
            output.append((left, right))
    return output


def a_stats(tasks, start, end):
    clipped = [(max(start, task.start_ns), min(end, task.end_ns))
               for task in tasks if task.start_ns < end and task.end_ns > start]
    return {"wall_ms": (max((b for _, b in clipped), default=start) -
                        min((a for a, _ in clipped), default=start)) / 1e6,
            "busy_union_ms": sum(b - a for a, b in a_union(clipped)) / 1e6,
            "kernel_sum_ms": sum(b - a for a, b in clipped) / 1e6,
            "calls": len(clipped)}


def a_schedule(model, case):
    main = model.get("num_hidden_layers")
    if (type(main) is not int or main < 1 or main != 8
            or case.get("draft_layers", 3) != 3 or case.get("draft_passes", 1) != 1):
        raise ValueError("V2 source contract requires exactly 8 main layers and 3 draft layers in one pass")
    ratios = model.get("compress_ratios")
    if not isinstance(ratios, list) or len(ratios) < main:
        raise ValueError("source compress_ratios must cover configured main layers")
    ratios = ratios[:main] + (ratios[main:main+3] if len(ratios) >= main+3 else [0, 0, 0])
    if any(type(value) is not int or value not in (0, 4, 128) for value in ratios):
        raise ValueError("unsupported source attention ratio")
    count = model.get("num_hash_layers")
    if type(count) is not int or not 0 <= count <= main:
        raise ValueError("num_hash_layers must be an integer in [0,main depth]")
    return [("main" if i < main else "draft", i if i < main else i - main,
             {0: "SWA", 4: "CSA", 128: "HCA"}[value], "hash" if i < count else "normal")
            for i, value in enumerate(ratios)]


def a_hc_cycles(tasks, model, case):
    schedule = a_schedule(model, case)
    starts = [task.start_ns for task in tasks]
    pre = [task for task in tasks if A_PRE.search(task.name) or A_PRE.search(task.op_type)]
    dispatch = [task for task in tasks if A_DISPATCH.search(task.label)]
    ds = [task.start_ns for task in dispatch]
    blocks = []
    for first, ffn, following in zip(pre, pre[1:], pre[2:]):
        if bisect.bisect_left(ds, ffn.start_ns) != bisect.bisect_left(ds, first.start_ns):
            continue
        if bisect.bisect_left(ds, following.start_ns) - bisect.bisect_left(ds, ffn.start_ns) != 1:
            continue
        selected = tasks[bisect.bisect_left(starts, first.start_ns):bisect.bisect_left(starts, following.start_ns)]
        combines = [task for task in selected if A_COMBINE.search(task.label)]
        attn_posts = [task for task in selected if task.start_ns < ffn.start_ns and
                      (A_POST.search(task.name) or A_POST.search(task.op_type))]
        ffn_posts = [task for task in selected if task.start_ns >= ffn.start_ns and
                     (A_POST.search(task.name) or A_POST.search(task.op_type))]
        if not combines or not attn_posts or not ffn_posts:
            continue
        if len(combines) != 1 or len(attn_posts) != 1 or len(ffn_posts) != 1:
            raise ValueError("ambiguous HC/communication markers; no complete-layer claim was made")
        routed = next(task for task in selected if ffn.start_ns <= task.start_ns < following.start_ns
                      and A_DISPATCH.search(task.label))
        chain = (first, attn_posts[0], ffn, routed, combines[0], ffn_posts[0], following)
        if any(left.end_ns > right.start_ns for left, right in zip(chain, chain[1:])):
            raise ValueError("invalid HC dependency order: overlapping or reversed source markers")
        blocks.append({"start_ns": first.start_ns, "end_ns": ffn_posts[0].end_ns,
                       "next_start_ns": following.start_ns,
                       "csa": any(task.start_ns < ffn.start_ns and A_INDEXER.search(task.label)
                                  and "metadata" not in task.label.lower() for task in selected)})
    size = len(schedule)
    phase = case.get("phase_offset")
    if phase is not None:
        if type(phase) is not int or not 0 <= phase < size:
            raise ValueError(f"phase_offset must be a verified integer slot in [0,{size})")
        if any(block["csa"] for block in blocks) and any(
                block["csa"] != (schedule[i % size][2] == "CSA") for i, block in enumerate(blocks[phase:])):
            raise ValueError("phase_offset contradicts observed CSA order")
    else:
        candidates = []
        for candidate in range(size):
            count = (len(blocks) - candidate) // size
            if count >= 2 and all(blocks[candidate + i]["csa"] == (schedule[i % size][2] == "CSA")
                                  for i in range(count * size)):
                candidates.append(candidate)
        if len(candidates) != 1:
            raise ValueError("cannot uniquely align source CSA period; require verified phase_offset, never guessed")
        phase = candidates[0]
    result = []
    for index in range(phase, len(blocks) - size, size):
        selected = blocks[index:index + size]
        if any(left["next_start_ns"] != right["start_ns"] for left, right in zip(selected, selected[1:])):
            continue
        if selected[-1]["next_start_ns"] != blocks[index + size]["start_ns"]:
            continue
        start, end = selected[0]["start_ns"], blocks[index + size]["start_ns"]
        inside = tasks[bisect.bisect_left(starts, start):bisect.bisect_left(starts, end)]
        if sum(bool(A_DISPATCH.search(task.label)) for task in inside) != size or sum(
                bool(A_COMBINE.search(task.label)) for task in inside) != size:
            raise ValueError(f"source HC cycle does not contain exactly {size} Dispatch and {size} Combine markers")
        result.append({"round_id": "hc-" + str(len(result) + 1), "start": start, "end": end,
                       "hc_blocks": list(zip(selected, schedule))})
    return result


def a_dims(value):
    return [[int(number) for number in re.findall(r"-?\d+", part)] for part in value.split(";")]


def a_dispatch_inputs(task):
    """Resolve supported device CSV layouts without searching arbitrary slots.

    The observed V3 graph export may prepend a one-dimensional INT32 input
    before x/expert_ids. That layout requires aligned dtype evidence; the
    Python API's argument positions alone do not describe this device row.
    """
    unknown = {'layout': 'unknown', 'x_shape': None, 'expert_ids_shape': None,
               'x_index': None, 'expert_ids_index': None, 'reason': None}
    schemas = [match.group(1) or '1' for value in (task.op_type, task.name)
               if (match := A_NATIVE_DISPATCH.fullmatch(value.strip()))]
    if not schemas or len(set(schemas)) != 1:
        return {**unknown, 'reason': 'native Dispatch schema is missing or conflicting'}
    shapes = a_dims(task.input_shapes)
    raw_dtypes = task.input_dtypes.strip()
    dtypes = [re.sub(r'[^A-Z0-9]', '', value.upper())
              for value in raw_dtypes.split(';')] if raw_dtypes else []
    if dtypes and len(dtypes) != len(shapes):
        return {**unknown, 'reason': 'shape/dtype input slots are not aligned'}

    def matrix(shape):
        return len(shape) == 2 and all(value > 0 for value in shape)

    def int32(value):
        return value in ('INT32', 'DTINT32', 'TORCHINT32')

    def activation(value):
        return value in ('FLOAT', 'FLOAT32', 'DTFLOAT', 'DTFLOAT32', 'FP32',
                         'BF16', 'DTBF16', 'BFLOAT16', 'DTBFLOAT16', 'TORCHBFLOAT16',
                         'FLOAT16', 'DTFLOAT16', 'FP16', 'HALF', 'TORCHFLOAT16',
                         'INT8', 'DTINT8', 'TORCHINT8',
                         'FLOAT8E4M3FN', 'DTFLOAT8E4M3FN', 'FLOAT8E5M2', 'DTFLOAT8E5M2')

    def resolved(layout, x_index, ids_index):
        return {'layout': layout, 'x_shape': shapes[x_index],
                'expert_ids_shape': shapes[ids_index], 'x_index': x_index,
                'expert_ids_index': ids_index, 'reason': None}

    if (len(shapes) >= 2 and matrix(shapes[0]) and matrix(shapes[1])
            and (not dtypes or activation(dtypes[0]) and int32(dtypes[1]))):
        return resolved('standard', 0, 1)
    if (schemas[0] == '3' and len(shapes) >= 3 and dtypes
            and len(shapes[0]) == 1 and shapes[0][0] > 0 and int32(dtypes[0])
            and matrix(shapes[1]) and activation(dtypes[1])
            and matrix(shapes[2]) and int32(dtypes[2])):
        return resolved('leading_int32_context', 1, 2)
    return {**unknown, 'reason': 'unsupported Dispatch activation/route-ID input layout'}


class ATimeIndex:
    """All-stream clipped queries including tasks already active at the boundary."""
    def __init__(self, tasks):
        self.tasks = tasks
        self.starts = [task.start_ns for task in tasks]
        self.prefix_ends = []
        latest = -(1 << 100)
        for task in tasks:
            latest = max(latest, task.end_ns)
            self.prefix_ends.append(latest)

    def overlapping(self, start, end):
        left = bisect.bisect_right(self.prefix_ends, start)
        right = bisect.bisect_left(self.starts, end)
        return [task for task in self.tasks[left:right] if task.end_ns > start]


def a_source_shape_error(task, model, reason, capture=None):
    """Preserve the evidence behind a shape rejection; never infer a new K."""
    location = ''
    if capture is not None:
        location = str(capture.get('rank', 'unknown_rank')) + ' ' + str(capture.get('path', '')) + ': '
    return ValueError(location + reason + ' in CSV data record ' + str(task.row_index)
        + '; configured hidden_size=' + str(model.get('hidden_size'))
        + ', num_experts_per_tok=' + str(model.get('num_experts_per_tok'))
        + '; Name=' + repr(task.name) + '; Type=' + repr(task.op_type)
        + '; Input Shapes=' + repr(task.input_shapes)
        + '; Input Data Types=' + repr(task.input_dtypes)
        + '; Output Shapes=' + repr(task.output_shapes))


def a_validate_source_shapes(tasks, model, capture=None):
    """Validate resolved Dispatch inputs; retain opaque layouts as diagnostics."""
    hidden, topk = model.get("hidden_size"), model.get("num_experts_per_tok")
    warnings, unknown_layouts = [], set()
    for task in tasks:
        if not A_DISPATCH.search(task.label):
            continue
        inputs = a_dispatch_inputs(task)
        if inputs['layout'] == 'unknown':
            key = (task.op_type, task.input_shapes, task.input_dtypes, inputs['reason'])
            if key not in unknown_layouts:
                unknown_layouts.add(key)
                warnings.append('DISPATCH_INPUT_LAYOUT_UNVERIFIED: data record '
                    + str(task.row_index) + '; ' + str(inputs['reason'])
                    + '; Name=' + repr(task.name) + '; Type=' + repr(task.op_type)
                    + '; Input Shapes=' + repr(task.input_shapes)
                    + '; Input Data Types=' + repr(task.input_dtypes))
            continue
        x_shape, ids_shape = inputs['x_shape'], inputs['expert_ids_shape']
        if hidden is not None and x_shape[1] != hidden:
            raise a_source_shape_error(task, model,
                'Dispatch input hidden size contradicts sample_model'
                + f' (x_input_index={inputs["x_index"]}, observed_H={x_shape[1]}, configured_H={hidden})', capture)
        if topk is not None and ids_shape[1] != topk:
            raise a_source_shape_error(task, model,
                'Dispatch routing-ID TopK contradicts sample_model'
                + f' (expert_ids_input_index={inputs["expert_ids_index"]}, observed_K={ids_shape[1]}, configured_K={topk})', capture)
        if x_shape[0] != ids_shape[0]:
            raise a_source_shape_error(task, model,
                'Dispatch activation/routing row counts contradict each other'
                + f' (x_rows={x_shape[0]}, expert_ids_rows={ids_shape[0]})', capture)
    return warnings


def measure_capture(capture, model, case, base=None):
    """Keep exact HC bounds and coverage totals, without per-task ownership ledgers."""
    tasks = capture['tasks']
    warnings = list(capture.get('parse_warnings', []))
    warnings.extend(a_validate_source_shapes(tasks, model, capture))
    cycles = a_hc_cycles(tasks, model, case)
    trim = positive_int(case.get('trim_rounds', 2), 'trim_rounds', zero=True)
    bs = positive_int(case.get('bs'), 'bs')
    effective = finite_number(case.get('effective_tokens_per_round'),
                              'effective_tokens_per_round', minimum=1,
                              maximum=1 + positive_int(case.get('draft_tokens'), 'draft_tokens', zero=True))
    if len(cycles) <= 2 * trim:
        raise ValueError(f'only {len(cycles)} complete source cycles; cannot trim {trim} from each end')
    selected = cycles[trim:len(cycles) - trim] if trim else cycles
    index, rounds = ATimeIndex(tasks), []
    for cycle in selected:
        start, end = cycle['start'], cycle['end']
        duration = (end - start) / 1e6
        layers = []
        for bounds, (role, number, attention, router) in cycle['hc_blocks']:
            first, last = bounds['start_ns'], bounds['end_ns']
            inside = tasks[bisect.bisect_left(index.starts, first):bisect.bisect_left(index.starts, last)]
            stats = a_stats(index.overlapping(first, last), first, last)
            components = {component + '_ms': math.fsum(task.end_ns - task.start_ns for task in inside
                          if pattern.search(task.label)) / 1e6
                          for component, pattern in (('dispatch', A_DISPATCH), ('combine', A_COMBINE))}
            layers.append({'role': role, 'layer': number, 'attention': attention, 'router': router,
                           'class_key': role + '_' + attention + '_' + router,
                           'start_ns': str(first), 'end_ns': str(last), 'wall_ms': (last - first) / 1e6,
                           'busy_union_ms': stats['busy_union_ms'], 'kernel_sum_ms': stats['kernel_sum_ms'],
                           **components, 'scope': 'HC_marker_interval'})
        busy = a_stats(index.overlapping(start, end), start, end)['busy_union_ms']
        totals = {role: math.fsum(layer['wall_ms'] for layer in layers if layer['role'] == role)
                  for role in ('main', 'draft')}
        outside = duration - math.fsum(totals.values())
        if outside < -1e-8 or busy > duration + 1e-8:
            raise ValueError('source HC intervals or recorded task union exceed the cycle')
        ledger_rows = [{'key': role + '_HC', 'label': role + ' HC标记区间', 'duration_ms': value}
                       for role, value in totals.items()]
        ledger_rows.append({'key': 'outside_HC', 'label': 'HC区间之外（含层间衔接、切换及尾部）',
                            'duration_ms': max(0., outside)})
        ledger = {'rows': ledger_rows, 'duration_ms': duration,
                  'category_total_ms': math.fsum(row['duration_ms'] for row in ledger_rows),
                  'recorded_busy_ms': busy, 'no_recorded_ms': max(0., duration - busy),
                  'closed': True, 'scope': 'HC_marker_partition; coverage totals are not extra costs'}
        rounds.append({'round_id': cycle['round_id'], 'start_ns': str(start), 'end_ns': str(end),
                       'duration_ms': duration, 'scope': 'HC_cycle_not_verified_request_iteration',
                       'active_bs': bs, 'effective_tokens_per_round': effective,
                       'output_tokens': bs * effective,
                       'token_basis': 'CONDITIONAL_configured_BS_times_Neff_not_measured_accepted_tokens',
                       'layers': layers, 'ledger': ledger})
    return {'rank': capture['rank'], 'path': capture['path'], 'sha256': capture['sha256'],
            'device_id': capture['device_id'], 'duplicate_rows': capture['duplicate_rows'],
            'rounds': rounds, 'warnings': sorted(set(warnings)),
            'capture_reasons': ['HC_CYCLE_ONLY: device marker timing, configured BS and Neff']}


def b_number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def b_positive_int(value):
    return type(value) is int and value > 0


def b_topology(case):
    """Keep physical cards, logical NPUs, DP request groups and EP distinct.

    chips_per_card declares the uniformly participating logical NPUs per card,
    not the silicon's maximum chip capacity. Using both chips contributes two
    capture ranks while remaining one card in the throughput denominator.
    Omitted chips_per_card preserves the
    historical one-logical-NPU-per-card contract; no topology is inferred from EP.
    """
    topology, errors = {}, []
    for prefix, ep_field in (('source', 'base_ep'), ('target', 'target_ep')):
        cards, chips = case.get(prefix + '_devices'), case.get(prefix + '_chips_per_card', 1)
        dp, ep = case.get(prefix + '_dp'), case.get(ep_field)
        if not b_positive_int(chips):
            errors.append(prefix + '_chips_per_card必须为正整数')
        budget = cards * chips if b_positive_int(cards) and b_positive_int(chips) else None
        topology[prefix] = {'physical_cards': cards, 'chips_per_card': chips,
                            'logical_devices': budget, 'dp_request_groups': dp, 'expert_parallel': ep}
        if budget is not None:
            if b_positive_int(dp) and dp > budget:
                errors.append(prefix + ' DP不能超过logical NPU预算（physical cards×chips_per_card）')
            if b_positive_int(ep) and ep > budget:
                errors.append(ep_field + '不能大于' + prefix + ' logical NPU预算（physical cards×chips_per_card）')
    source_budget = topology['source']['logical_devices']
    if source_budget is not None and case.get('expected_ranks') != source_budget:
        errors.append('expected_ranks必须等于源logical NPU数（physical cards×source_chips_per_card），不能遗漏芯片rank')
    return topology, errors


def b_unique(values):
    return list(dict.fromkeys(str(value) for value in values if value))


def b_schedule(model, case, target_model):
    errors, source, target = [], [], []
    kinds = {0: 'SWA', 4: 'CSA', 128: 'HCA'}
    count, hashes = model.get('num_hidden_layers'), model.get('num_hash_layers')
    drafts = case.get('draft_layers')
    if count != 8 or drafts != 3 or case.get('draft_passes') != 1:
        errors.append('V2仅支持源8主层＋3草稿层、草稿单趟前向')
    if type(hashes) is not int or hashes < 0 or not b_positive_int(count) or hashes > count:
        errors.append('源num_hash_layers/num_hidden_layers缺失或无效')
    ratios = model.get('compress_ratios')
    if (not isinstance(ratios, list) or not b_positive_int(count) or not b_positive_int(drafts)
            or len(ratios) < count + drafts):
        errors.append('源compress_ratios必须覆盖8主＋3草稿层')
    elif not errors:
        for role, n, offset in (('main', count, 0), ('draft', drafts, count)):
            for i, ratio in enumerate(ratios[offset:offset+n]):
                if type(ratio) is not int or ratio not in kinds:
                    errors.append(f'源{role}.{i}不支持的attention ratio={ratio}')
                    continue
                router = 'hash' if role == 'main' and i < hashes else 'normal'
                source.append((role, i, kinds[ratio], router))
    if not isinstance(target_model, dict):
        errors.append('缺少显式target_model')
        target_model = {}
    for role in ('main', 'draft'):
        entry = target_model.get(role)
        if not isinstance(entry, dict):
            errors.append(f'缺少目标{role}配置')
            continue
        n, dest_ratios = entry.get('num_hidden_layers'), entry.get('compress_ratios')
        dest_hashes = entry.get('num_hash_layers', hashes) if role == 'main' else 0
        if (not b_positive_int(n) or not isinstance(dest_ratios, list) or len(dest_ratios) < n
                or type(dest_hashes) is not int or dest_hashes < 0 or dest_hashes > n):
            errors.append(f'目标{role}层数/hash/compress_ratios无效')
            continue
        for i, ratio in enumerate(dest_ratios[:n]):
            if type(ratio) is not int or ratio not in kinds:
                errors.append(f'目标{role}.{i}不支持的attention ratio={ratio}')
                continue
            target.append((role, i, kinds[ratio], 'hash' if i < dest_hashes else 'normal'))
    for role in ('main', 'draft'):
        old = [x for x in source if x[0] == role]
        new = [x for x in target if x[0] == role]
        if old and (len(new) < len(old) or new[:len(old)] != old):
            errors.append(f'目标{role}必须保留源层分类前缀，不能替换或减少源层')
        if role == 'draft' and len(new) != len(old):
            errors.append('V2不支持增加或减少草稿层')
        if role == 'main' and any(x[3] != 'normal' for x in new[len(old):]):
            errors.append('仅支持在主模型尾部追加normal路由层')
    return source, target, b_unique(errors)


def b_shapes(model, target_model, case):
    errors, shapes = [], {}
    ep0, ep1 = case.get('base_ep'), case.get('target_ep')
    if not b_positive_int(ep0) or not b_positive_int(ep1) or ep1 < ep0:
        errors.append('base_ep/target_ep必须为有效且非递减的正整数')
    keys = ('hidden_size', 'moe_intermediate_size', 'n_routed_experts', 'num_experts_per_tok')
    src = {k: model.get(k) for k in keys}
    if not all(b_positive_int(v) for v in src.values()):
        errors.append('源H/M/E/K必须为已知正整数')
    if not errors and (src['n_routed_experts'] % ep0 or src['num_experts_per_tok'] > src['n_routed_experts']):
        errors.append('源专家数不能整除EP，或源TopK大于专家数')
    source_valid = not errors
    for role in ('main', 'draft'):
        entry = target_model.get(role) if isinstance(target_model, dict) else None
        dst = {k: entry.get(k) for k in keys} if isinstance(entry, dict) else {k: None for k in keys}
        local0 = src['n_routed_experts'] // ep0 if source_valid else None
        local1 = (dst['n_routed_experts'] // ep1 if b_positive_int(ep1)
                  and b_positive_int(dst['n_routed_experts']) and dst['n_routed_experts'] % ep1 == 0 else None)
        if not all(b_positive_int(v) for v in dst.values()) or local1 is None:
            errors.append(f'目标{role} H/M/E/K或本地专家数未知/无效')
        else:
            if dst['num_experts_per_tok'] > dst['n_routed_experts']:
                errors.append(f'目标{role} TopK超过专家数')
            if any(dst[k] != src[k] for k in ('hidden_size', 'moe_intermediate_size')) or local0 != local1:
                errors.append(f'目标{role}改变H/M或本地专家数，V2不支持')
            for k in ('quantization', 'quantization_config', 'expert_dtype', 'torch_dtype'):
                if k in entry and entry[k] != model.get(k):
                    errors.append(f'目标{role}改变{k}，完整层source形状不能直接沿用')
        shapes[role] = {'source': src.copy(), 'target': dst, 'local0': local0, 'local1': local1}
    return shapes, b_unique(errors)


def b_comm(method_id, model, shapes, case, projection, reference_rows):
    """Historical reference ratios for method2; method1 is constructed directly."""
    if method_id != 'method2':
        raise ValueError('b_comm only fits the historical method2 reference')
    errors, assumptions = [], []
    info = {'id': method_id, 'multipliers': {}, 'extra_ms_per_call': 0.}
    ep0, ep1 = case.get('base_ep'), case.get('target_ep')
    config = {'fit': 'log2_ols_ep16_extrapolation', 'reference_bs': case.get('bs')}
    info['model'] = 'log2_ols_ep16_extrapolation_with_measured_ep128_endpoint'
    fit_name = config.get('fit')
    if fit_name not in ('log2_ols_ep16_extrapolation', 'linear_ep16_to_ep128'):
        errors.append('方法2需要显式log2_ols_ep16_extrapolation模型')
    if (ep0, ep1) != (16, 128):
        errors.append('方法2参考转移仅支持EP16→EP128')
    requested = config.get('reference_bs')
    if requested is None:
        requested = case.get('bs')
        info['selection_basis'] = 'configured_case_bs_for_reference_diagnostic_only'
    else:
        info['selection_basis'] = 'explicit_reference_bs_declaration'
    info['fit_selection_basis'] = ('explicit_log2_OLS_declaration' if fit_name in
        ('log2_ols_ep16_extrapolation', 'linear_ep16_to_ep128') else
        'fixed_log2_OLS_reference_diagnostic_only_not_authorized_transfer')
    if requested != case.get('bs'):
        errors.append('方法2 reference_bs必须匹配每DP rank请求数')
    rows = [r for r in (reference_rows or []) if isinstance(r, dict) and b_number(r.get('bs')) == b_number(requested)]
    if len(rows) != 1:
        errors.append('方法2缺少唯一匹配BS的原始通信表记录')
    fits = {}
    for component, suffix in (('dispatch', 'send'), ('combine', 'return')):
        values = [b_number(rows[0].get(f'ep{ep}_{suffix}')) for ep in (32, 64, 128)] if len(rows) == 1 else [None]*3
        if any(v is None or v <= 0 for v in values):
            errors.append(f'方法2{component}参考值缺失或非正')
            fits[component] = None
            continue
        slope = (values[2]-values[0])/2
        intercept = statistics.fmean(values)-slope
        fitted16 = intercept-slope
        in_domain = [intercept+slope*x for x in (0, 1, 2)]
        if (b_number(fitted16) is None or fitted16 <= 0
                or any(b_number(v) is None or v <= 0 for v in in_domain)):
            errors.append(f'方法2{component} EP16外推或EP32/64/128域内拟合非正/非有限')
            fits[component] = None
            continue
        fits[component] = {'observed_ep32': values[0], 'observed_ep64': values[1],
                           'observed_ep128': values[2], 'intercept': intercept, 'slope': slope,
                           'fitted_ep16': fitted16, 'ep128_over_fitted_ep16': b_number(values[2]/fitted16),
                           'fitted_ep32': in_domain[0], 'fitted_ep64': in_domain[1],
                           'fitted_ep128': in_domain[2],
                           'residuals_observed_minus_fitted': [v-f for v, f in zip(values, in_domain)],
                           'fit_axis': 'log2(EP/32)',
                           'units': 'original_reference_units_unknown_cancel_in_ratio',
                           'formula': 'x=log2(EP/32); b=(t128-t32)/2; a=mean(t32,t64,t128)-b; t16=a-b; ratio=t128/t16'}
    for op, fit in fits.items():
        if fit is not None and fit['ep128_over_fitted_ep16'] is None:
            errors.append(f'方法2{op}外推比值非有限数')
            fits[op] = None
    info['reference_bs'], info['fits'] = requested, fits
    for role, shape in shapes.items():
        src, dst = shape['source'], shape['target']
        kh = (dst['num_experts_per_tok']*dst['hidden_size']/(src['num_experts_per_tok']*src['hidden_size'])
              if all(b_positive_int(x.get(k)) for x in (src, dst)
                     for k in ('num_experts_per_tok', 'hidden_size')) else None)
        info['multipliers'][role] = {op: b_number(fits[op]['ep128_over_fitted_ep16']*kh)
                                    if fits.get(op) is not None and kh is not None else None
                                    for op in ('dispatch', 'combine')}
        info['multipliers'][role]['payload_shape_ratio'] = kh
    assumptions.append('方法2仅用未知共同单位相消后的参考比值；EP16是三点log2 OLS外推，EP128端取参考实测值；不另加方法1的14us')
    info['reasons'] = b_unique(errors)
    return info, info['reasons'], assumptions


def positive_int(value, name, *, optional=False, zero=False):
    if value is None and optional:
        return None
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f'{name} must be an integer >= {0 if zero else 1}')
    return value


def finite_number(value, name, *, minimum=None, maximum=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number (not bool)')
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError(f'{name} is outside [{minimum}, {maximum}]')
    return value


def referenced_object(value, base, name):
    if isinstance(value, str):
        path = Path(value).expanduser()
        value = json.loads(_io_path(path if path.is_absolute() else base / path).read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError(f'{name} must be an object or a JSON file path')
    return value


def normalize_case(defaults, item, base, *, capture_purpose='timing'):
    """Normalize real capture declarations for the explicitly selected use.

    Stack-enabled captures remain excluded from the default timing pipeline.
    The separate Host-stack diagnostic keeps the declaration unchanged while
    reusing the source-model and HC segmentation contract.
    """
    if capture_purpose not in ('timing', 'host_stack_diagnostic'):
        raise ValueError('Unsupported capture_purpose: ' + str(capture_purpose))

    def token_layer(values, label):
        if not isinstance(values, dict):
            raise ValueError(label + ' must be an object')
        result = dict(values)
        for field in ('draft_tokens', 'num_speculative_tokens'):
            if field in result:
                positive_int(result[field], label + '.' + field, zero=True)
        if 'num_speculative_tokens' in result:
            if 'draft_tokens' in result and result['draft_tokens'] != result['num_speculative_tokens']:
                raise ValueError(label + ': draft_tokens conflicts with num_speculative_tokens')
            result['draft_tokens'] = result.pop('num_speculative_tokens')
        for field in ('synthetic_acceptance_length', 'synthetic_acception_length'):
            if field in result:
                finite_number(result[field], label + '.' + field, minimum=1)
        if 'synthetic_acception_length' in result:
            if ('synthetic_acceptance_length' in result and not math.isclose(
                    result['synthetic_acceptance_length'], result['synthetic_acception_length'], abs_tol=1e-9)):
                raise ValueError(label + ': synthetic_acceptance_length conflicts with synthetic_acception_length')
            result['synthetic_acceptance_length'] = result.pop('synthetic_acception_length')
        return result

    # Normalize aliases separately so an explicit case S can override the
    # other spelling in defaults without silently inheriting the old length.
    defaults, item = token_layer(defaults, 'defaults'), token_layer(item, 'case')
    if any(field in item for field in ('effective_tokens_per_round', 'synthetic_acceptance_length',
                                       'acceptance', 'acceptance_semantics')):
        # A case's explicit output policy replaces inherited fixed lengths.
        # Keep a declared default rate as a consistency constraint unless the
        # case overrides it; explicit Neff may still inherit its explanation.
        defaults.pop('effective_tokens_per_round', None)
        defaults.pop('synthetic_acceptance_length', None)
    if 'synthetic_acceptance_length' in item and not any(
            field in item for field in ('acceptance', 'acceptance_semantics')):
        # A case's explicit synthetic length is its complete output policy;
        # an older default acceptance-rate policy must not constrain it.
        defaults.pop('acceptance', None)
        defaults.pop('acceptance_semantics', None)
    if 'acceptance' in item and 'acceptance_semantics' not in item:
        # A new per-case rate uses the current definition even when it
        # replaces a default rate declared under an older convention.
        defaults.pop('acceptance_semantics', None)
    if ('draft_tokens' in item and 'acceptance' in defaults
            and not any(field in item for field in ('effective_tokens_per_round',
                                                    'synthetic_acceptance_length'))):
        # S changes the denominator of the inherited rate. Inherited SAL/Neff
        # may have been normalized for a different S and must be recomputed.
        defaults.pop('effective_tokens_per_round', None)
        defaults.pop('synthetic_acceptance_length', None)
    case = {**defaults, **item}
    if not isinstance(case.get('name'), str) or not case['name'].strip():
        raise ValueError('Each case needs a nonempty name')
    for key in ('bs', 'draft_tokens'):
        positive_int(case.get(key), key, zero=key == 'draft_tokens')
    if capture_purpose == 'timing' and case.get('with_stack') is not False:
        raise ValueError('Declare with_stack=false for the timing capture; do not mix enabled-stack captures')
    if capture_purpose == 'host_stack_diagnostic' and type(case.get('with_stack')) is not bool:
        raise ValueError('Declare the actual boolean with_stack setting for the Host-stack diagnostic')
    excluded = case.get('exclude_target_layers', [0])
    if excluded != [0] or any(type(value) is not int for value in excluded):
        raise ValueError('层均值外推固定使用exclude_target_layers=[0]；只排除参考样本，不减少目标层数')
    case['exclude_target_layers'] = [0]
    if case.get('spec_method', 'dspark') != 'dspark':
        raise ValueError('V2 currently supports the reviewed DSpark 8-main + 3-draft scheme only')
    case['draft_layers'] = positive_int(case.get('draft_layers', 3), 'draft_layers')
    case['draft_passes'] = positive_int(case.get('draft_passes', 1), 'draft_passes')
    if (case['draft_layers'], case['draft_passes']) != (3, 1):
        raise ValueError('The reviewed capture contract is three draft layers, one draft pass')
    case['trim_rounds'] = positive_int(case.get('trim_rounds', 2), 'trim_rounds', zero=True)
    rate_effective = None
    semantics = case.get('acceptance_semantics')
    if semantics == 'mean_accepted_draft_fraction':
        raise ValueError('acceptance_semantics=mean_accepted_draft_fraction uses the historical '
                         '1 + S*r formula and is no longer accepted for new analysis. '
                         'Keep the intended SAL and migrate to acceptance=SAL/(1+S), '
                         'acceptance_semantics=' + ACCEPTANCE_SEMANTICS
                         + '; for example S=7, SAL=5.2 requires acceptance=0.65. '
                         'Existing report JSON can still be rendered without changing its historical values.')
    if semantics is not None and semantics != ACCEPTANCE_SEMANTICS:
        raise ValueError('Unsupported acceptance_semantics; use ' + ACCEPTANCE_SEMANTICS
                         + ' for SAL=(1+S)*acceptance, or omit rate fields and declare SAL/Neff directly')
    if 'acceptance' in case:
        rate = finite_number(case.get('acceptance'), 'acceptance', minimum=0, maximum=1)
        minimum_rate = 1 / (1 + case['draft_tokens'])
        if rate < minimum_rate:
            raise ValueError('SAL=(1+S)*acceptance must be >= 1; '
                             'acceptance must be >= 1/(1+S) = '
                             + str(minimum_rate)
                             + ' for S=' + str(case['draft_tokens'])
                             + ', observed acceptance=' + str(rate))
        # A representable boundary such as r=1/3 must mean SAL=1. Check r
        # strictly first, so its next lower float never slips in via rounding.
        rate_effective = (1. if rate == minimum_rate else
                          float(Decimal(1 + case['draft_tokens']) * Decimal(str(rate))))
        case['acceptance_semantics'] = ACCEPTANCE_SEMANTICS
    elif semantics is not None:
        raise ValueError('acceptance_semantics requires acceptance; omit both fields to use explicit SAL/Neff')
    if 'effective_tokens_per_round' in case:
        effective = finite_number(case['effective_tokens_per_round'], 'effective_tokens_per_round', minimum=1, maximum=1 + case['draft_tokens'])
        if not isinstance(case.get('token_basis'), str) or not case['token_basis'].strip():
            raise ValueError('effective_tokens_per_round requires token_basis explaining configured/observed and whether bonus is included')
    elif 'synthetic_acceptance_length' in case:
        effective = finite_number(case['synthetic_acceptance_length'], 'synthetic_acceptance_length', minimum=1, maximum=1 + case['draft_tokens'])
        case['token_basis'] = 'Configured synthetic mean new tokens per request per round, including the bonus token; not measured output'
    elif rate_effective is not None:
        effective = rate_effective
        case['token_basis'] = ('Configured SAL=(1+S)*r, r=mean output count including bonus/(1+S); '
                               'the bonus is already included; not measured output')
    else:
        raise ValueError('Set acceptance for SAL=(1+S)*acceptance, synthetic_acceptance_length, '
                         'or effective_tokens_per_round plus token_basis')
    if 'synthetic_acceptance_length' in case and not math.isclose(effective, finite_number(
            case['synthetic_acceptance_length'], 'synthetic_acceptance_length',
            minimum=1, maximum=1 + case['draft_tokens']), abs_tol=1e-9):
        raise ValueError('effective_tokens_per_round conflicts with synthetic_acceptance_length')
    if rate_effective is not None and not math.isclose(effective, rate_effective, abs_tol=1e-9):
        raise ValueError('effective output length conflicts with acceptance: ' + ACCEPTANCE_SEMANTICS
                         + ' requires (1 + draft_tokens) * acceptance = ' + str(rate_effective)
                         + ' (bonus already included), observed ' + str(effective))
    case['effective_tokens_per_round'] = effective
    for key in ('base_ep', 'expected_ranks'):
        positive_int(case.get(key), key)
    case['target_ep'] = positive_int(case.get('target_ep'), 'target_ep')
    for key in ('source_dp', 'source_devices', 'target_dp', 'target_devices'):
        case[key] = positive_int(case.get(key), key, optional=True)
    for prefix in ('source', 'target'):
        chip_key = prefix + '_chips_per_card'
        case[chip_key] = positive_int(case.get(chip_key, 1), chip_key)
        cards = case[prefix + '_devices']
        logical = cards * case[chip_key] if cards is not None else None
        case[prefix + '_logical_devices'] = logical
        if case[prefix + '_dp'] is not None and logical is not None and case[prefix + '_dp'] > logical:
            raise ValueError(prefix + '_dp cannot exceed physical cards * chips_per_card (logical NPUs)')
    case['ranks_per_node'] = positive_int(case.get('ranks_per_node', 8), 'ranks_per_node')
    case['traffic_scope'] = case.get('traffic_scope', 'interhost')
    if case['traffic_scope'] not in ('interhost', 'remote', 'all_remote', 'intranode'):
        raise ValueError('traffic_scope must be interhost, all_remote or intranode')
    for obsolete in ('data_fraction', 'extra_us', 'measurement_only', 'ownership_file', 'projection', 'layer_mean_exclude_main_layers'):
        case.pop(obsolete, None)

    return case


def validate_models(model, target):
    main = positive_int(model.get('num_hidden_layers'), 'sample_model.num_hidden_layers')
    if main != 8:
        raise ValueError('Keep sample_model.num_hidden_layers=8: only the captured eight main layers are parsed')
    for key in ('hidden_size', 'moe_intermediate_size', 'n_routed_experts', 'num_experts_per_tok'):
        positive_int(model.get(key), 'sample_model.' + key)
    hash_layers = positive_int(model.get('num_hash_layers'), 'sample_model.num_hash_layers', zero=True)
    if hash_layers > main:
        raise ValueError('sample_model.num_hash_layers exceeds main depth')
    ratios = model.get('compress_ratios')
    if not isinstance(ratios, list) or len(ratios) < main+3 or any(type(x) is not int or x not in (0, 4, 128) for x in ratios[:main+3]):
        raise ValueError('sample_model.compress_ratios must cover captured 8 main + 3 draft slots using 0/4/128')
    if model['num_experts_per_tok'] > model['n_routed_experts']:
        raise ValueError('sample TopK exceeds routed expert count')
    if target is not None:
        for role in ('main', 'draft'):
            entry = target.get(role)
            if not isinstance(entry, dict):
                raise ValueError('target_model.' + role + ' must be an explicit object')
            for key in ('num_hidden_layers', 'hidden_size', 'moe_intermediate_size', 'n_routed_experts', 'num_experts_per_tok'):
                positive_int(entry.get(key), 'target_model.' + role + '.' + key)
            ratios = entry.get('compress_ratios')
            if not isinstance(ratios, list) or len(ratios) != entry['num_hidden_layers'] or any(type(x) is not int or x not in (0, 4, 128) for x in ratios):
                raise ValueError('Destination role needs its exact compress_ratios sequence')
            positive_int(entry.get('num_hash_layers'), 'target_model.' + role + '.num_hash_layers', zero=True)
            if role == 'draft' and entry['num_hash_layers'] != 0:
                raise ValueError('Reviewed DSpark draft routing is normal, not a main-model hash layer')
            if entry['num_experts_per_tok'] > entry['n_routed_experts'] or entry['num_hash_layers'] > entry['num_hidden_layers']:
                raise ValueError('Invalid destination TopK/hash depth')


def rank_name(path, index):
    for part in reversed(str(path).replace('\\', '/').split('/')[:-1]):
        match = re.search(r'(?:^|[_-])(?:dp|rank)[_-]?(\d+)(?=$|[_-])', part, re.I)
        if match:
            return 'dp' + str(int(match[1]))
    return 'trace' + str(index)


def find_files(source, base, progress=None):
    path = Path(source).expanduser()
    if not path.is_absolute():
        path = base / path
    if progress is not None:
        progress('  查找 kernel_details.csv：' + str(path))
    access = _io_path(path)
    if access.is_file():
        return [_source_path(access)]
    if not access.is_dir():
        raise ValueError('Profile path not found: ' + str(path))
    files = sorted({_source_path(p) for p in access.rglob('kernel_details.csv')})
    if not files:
        raise ValueError('No parsed kernel_details.csv in ' + str(path))
    return files


def case_inputs(case, base, progress=None):
    if case.get('inputs') is not None:
        inputs = case['inputs']
        if not isinstance(inputs, list) or not inputs:
            raise ValueError('inputs must be a nonempty [{path,rank}] list')
        selected = []
        for item in inputs:
            if not isinstance(item, dict) or not isinstance(item.get('rank'), str) or not item['rank']:
                raise ValueError('Each explicit input needs path and a unique global rank name')
            files = find_files(item.get('path', ''), base, progress=progress)
            if len(files) != 1:
                raise ValueError('Explicit input path must resolve to exactly one CSV')
            selected.append((files[0], item['rank']))
    else:
        paths = case.get('paths', [case['path']] if case.get('path') else [])
        if not isinstance(paths, list) or not paths or any(not isinstance(p, str) or not p for p in paths):
            raise ValueError('Provide path, paths, or explicit inputs')
        files = sorted({p for source in paths for p in find_files(source, base, progress=progress)})
        selected = [(p, rank_name(p, i)) for i, p in enumerate(files)]
    paths = [p for p, _ in selected]
    names = [r for _, r in selected]
    duplicates = [name for name, count in collections.Counter(names).items() if count > 1]
    if duplicates or len(set(paths)) != len(paths):
        raise ValueError('Duplicate global rank/capture. Select one capture per global rank: ' + ', '.join(duplicates))
    return paths, names


def list_inputs(config, base):
    failed, total, incomplete = 0, 0, 0
    for index, item in enumerate(config['cases'], 1):
        name = item.get('name', 'unnamed') if isinstance(item, dict) else 'invalid'
        print(f'case [{index}/{len(config["cases"])}]: {name}；开始扫描输入路径', flush=True)
        try:
            if not isinstance(item, dict):
                raise ValueError('Each case must be an object')
            case = {**config.get('defaults', {}), **item}
            files, names = case_inputs(case, base, progress=lambda message: print(message, flush=True))
            total += len(files)
            print('kernel_details.csv:', len(files), flush=True)
            for path, rank in zip(files, names):
                print(rank + '\t' + str(path), flush=True)
            coverage = rank_coverage_details(names, case)
            print(f'配置期望rank：{len(coverage["expected"])}；实际发现CSV：{len(files)}；'
                  f'已识别全局rank：{len(coverage["expected"]) - len(coverage["missing"])}', flush=True)
            print('Expected global-rank coverage:', coverage['complete'], flush=True)
            if coverage['missing']:
                print('缺少全局rank：' + ', '.join(coverage['missing']), flush=True)
            if coverage['unexpected']:
                print('非预期/未识别全局rank：' + ', '.join(coverage['unexpected']), flush=True)
            if not coverage['complete']:
                incomplete += 1
                print('覆盖不完整：仅找到当前配置所选路径中的CSV；请核对另一机同次采样的目录和解析输出。', flush=True)
        except (ValueError, OSError, KeyError, TypeError) as error:
            failed += 1
            print('ERROR: ' + str(error), flush=True)
    print(f'输入清单完成：{len(config["cases"])} 个case，已列出 {total} 份CSV，'
          f'失败 {failed} 个case；覆盖不完整 {incomplete} 个case。', flush=True)
    return int(failed > 0)


def rank_coverage_details(names, case):
    count = positive_int(case.get('expected_ranks'), 'expected_ranks')
    expected = case.get('expected_rank_names', ['dp' + str(i) for i in range(count)])
    if not isinstance(expected, list) or len(expected) != count or any(not isinstance(x, str) or not x for x in expected) or len(set(expected)) != len(expected):
        raise ValueError('expected_rank_names must list every expected global rank exactly once')
    observed = list(dict.fromkeys(names))
    present, wanted = set(observed), set(expected)
    missing = [name for name in expected if name not in present]
    unexpected = [name for name in observed if name not in wanted]
    return {'expected': expected, 'observed': observed, 'missing': missing,
            'unexpected': unexpected, 'complete': not missing and not unexpected and len(names) == len(expected)}


def rank_coverage(names, case):
    return rank_coverage_details(names, case)['complete']


def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    p = (len(values) - 1) * q
    i, j = math.floor(p), math.ceil(p)
    return values[i] + (values[j] - values[i]) * (p - i)


def _ledger_value(ledger, key):
    value = ledger.get(key) if isinstance(ledger, dict) else None
    return value if type(value) in (int, float) and math.isfinite(value) else None


def summarize_source(measurements, case):
    per_rank, classes = [], collections.defaultdict(list)
    for capture in measurements:
        rounds = capture['rounds']
        if not rounds:
            raise ValueError('No retained rounds for ' + capture['rank'])
        durations = [r['duration_ms'] for r in rounds]
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in durations):
            raise ValueError('Every retained source cycle must have a positive finite duration')
        total_ms = sum(durations)
        outputs = [r['output_tokens'] for r in rounds]
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in outputs):
            raise ValueError('Source output counts must be nonnegative finite numbers')
        conditional_rate = 1000 * sum(outputs) / total_ms
        busy = [_ledger_value(r.get('ledger', {}), 'recorded_busy_ms') for r in rounds]
        uncovered = [_ledger_value(r.get('ledger', {}), 'no_recorded_ms') for r in rounds]
        for row in rounds:
            for layer in row.get('layers', []):
                classes[(layer['class_key'], layer['scope'])].append(layer)
        # This is a local DP-request-group output rate. System per-device rates
        # below additionally account for the declared topology.
        dp, devices = case.get('source_dp'), case.get('source_devices')
        device_rate = conditional_rate * dp / devices if dp is not None and devices is not None else None
        per_rank.append({'rank': capture['rank'], 'rounds': len(rounds),
                         'cycle_ms_mean': statistics.fmean(durations),
                         'cycle_ms_p50': quantile(durations, .5), 'cycle_ms_p95': quantile(durations, .95),
                         'total_cycle_ms': total_ms, 'total_output_tokens': sum(outputs),
                         'recorded_busy_ms_mean': statistics.fmean(busy) if all(v is not None for v in busy) else None,
                         'no_recorded_ms_mean': statistics.fmean(uncovered) if all(v is not None for v in uncovered) else None,
                         'conditional_per_rank_tokens_s': conditional_rate,
                         'conditional_per_device_tokens_s': device_rate,
                         'token_basis': sorted({r['token_basis'] for r in rounds}),
                         'scope': sorted({r['scope'] for r in rounds}),
                         'consecutive_decode_verified': all(r.get('consecutive_decode') is True for r in rounds)})
    selected = max(per_rank, key=lambda r: r['cycle_ms_mean'])
    dp, devices = case.get('source_dp'), case.get('source_devices')
    global_rate = selected['conditional_per_rank_tokens_s'] * dp if dp is not None else None
    per_device = global_rate / devices if global_rate is not None and devices is not None else None
    class_stats = []
    for (key, scope), layers in sorted(classes.items()):
        row = {'class_key': key, 'scope': scope, 'samples': len(layers)}
        for metric in ('wall_ms', 'busy_union_ms', 'dispatch_ms', 'combine_ms', 'router_ms', 'routed_mlp_ms'):
            values = [l.get(metric) for l in layers]
            row[metric + '_mean'] = statistics.fmean(values) if all(type(v) in (int, float) and math.isfinite(v) for v in values) else None
        class_stats.append(row)
    topology, topology_errors = b_topology(case)
    source_topology_errors = [reason for reason in topology_errors
                              if reason.startswith(('source', 'base_ep', 'expected_ranks'))]
    source_budget = topology['source']['logical_devices']
    complete = (case['_rank_coverage_complete'] is True and not source_topology_errors
                and source_budget is not None and len(measurements) == source_budget)
    return {'status': 'SOURCE_CONDITIONAL_RATE', 'per_rank': per_rank, 'class_stats': class_stats,
            'topology': topology['source'],
            'topology_reasons': source_topology_errors,
            'aggregate': {'selected_rank': selected['rank'], 'cycle_ms': selected['cycle_ms_mean'],
                          'per_device_tokens_s': per_device, 'global_tokens_s': global_rate,
                          'source_physical_cards': devices,
                          'source_chips_per_card': topology['source']['chips_per_card'],
                          'source_logical_devices': topology['source']['logical_devices'],
                          'scope': '按源设备周期和有效输出数换算的条件系统单卡均摊吞吐；非客户端实测吞吐',
                          'aggregation': 'max_of_rank_mean_proxy',
                          'captured_ranks': len(measurements), 'expected_ranks': case['expected_ranks'],
                          'rank_coverage_complete': complete,
                          'declared_rank_names_complete': case['_rank_coverage_complete'],
                          'formula': 'Q_device=(1000*sum(output_tokens)/sum(cycle_ms))*source_dp/source_devices; selected rank=max(mean cycle)'}}


def source_sweep_summary(case):
    """Derive source-only sweep display values from an existing report case.

    Preserve the source aggregate's chosen rank and headline values. The five
    measured parts include every source layer (including main0), never target
    reference means. ITL here is explicitly a whole-round interval proxy, not
    observed per-token delivery latency. No report objects are changed.
    """
    part_keys = ("main_layer_envelopes", "main_internal_gaps", "draft_layer_envelopes",
                 "draft_internal_gaps", "residual_once")
    result = {"selected_rank": None, "per_device_tokens_s": None, "cycle_ms": None,
              "tpot_ms": None, "itl_proxy_ms": None,
              "breakdown": [{"key": key, "value_ms": None} for key in part_keys],
              "status": "UNAVAILABLE", "reason": None, "breakdown_reason": None}
    case = case if isinstance(case, dict) else {}
    source = case.get("source")
    aggregate = source.get("aggregate") if isinstance(source, dict) else None
    aggregate = aggregate if isinstance(aggregate, dict) else {}
    problems = []

    def number(value, minimum=0):
        try:
            return value if type(value) in (int, float) and math.isfinite(value) and value >= minimum else None
        except OverflowError:
            return None

    rank = aggregate.get("selected_rank")
    if isinstance(rank, str) and rank.strip():
        result["selected_rank"] = rank
    else:
        problems.append("source aggregate has no selected rank")
    result["per_device_tokens_s"] = number(aggregate.get("per_device_tokens_s"))
    if result["per_device_tokens_s"] is None:
        problems.append("source per-device throughput is unavailable")
    cycle = number(aggregate.get("cycle_ms"))
    if cycle is not None and cycle > 0:
        result["cycle_ms"] = result["itl_proxy_ms"] = cycle
    else:
        problems.append("source cycle must be positive and finite")
    config = case.get("config")
    config = config if isinstance(config, dict) else {}
    neff = number(config.get("effective_tokens_per_round"), minimum=1)
    declared_s = [config[field] for field in ("draft_tokens", "num_speculative_tokens") if field in config]
    # Truly old JSON may omit S. Either known alias constrains legal Neff;
    # conflicting or invalid aliases must not silently validate a TPOT value.
    if declared_s:
        valid_s = all(type(value) is int and value >= 0 and value == declared_s[0] for value in declared_s)
        if not valid_s or neff is not None and neff > declared_s[0] + 1:
            neff = None
    if neff is None:
        problems.append("configured effective output length Neff is unavailable or invalid")
    elif result["cycle_ms"] is not None:
        result["tpot_ms"] = result["cycle_ms"] / neff
    result["reason"] = "; ".join(problems) or None

    try:
        if result["selected_rank"] is None or result["cycle_ms"] is None:
            raise ValueError("source rank and cycle are required for the five measured parts")
        measurements = case.get("measurements")
        if not isinstance(measurements, list):
            raise ValueError("source measurements are unavailable")
        matched = [item for item in measurements if isinstance(item, dict)
                   and item.get("rank") == result["selected_rank"]]
        if len(matched) != 1:
            raise ValueError("selected source rank must have exactly one measurement")
        measured, = matched
        rounds = measured.get("rounds")
        if not isinstance(rounds, list) or not rounds:
            raise ValueError("selected source rank has no retained rounds")
        for row in rounds:
            if not isinstance(row, dict) or not isinstance(row.get("layers"), list) or not row["layers"]:
                raise ValueError("source round layer boundaries are unavailable")
            if any(not isinstance(layer, dict) for layer in row["layers"]):
                raise ValueError("source layer boundary must be an object")
            if "duration_ms" in row and (number(row["duration_ms"]) is None or row["duration_ms"] <= 0):
                raise ValueError("source round duration must be positive and finite")
        # Reuse exact-ns HC validation: ordered nonoverlapping rounds/layers,
        # contiguous main then draft chains, and first main HCPre at cycle start.
        residual_windows(measured)
        parts, cycles = [], []
        for row in rounds:
            start, end = a_exact_ns(row["start_ns"], "source cycle start"), a_exact_ns(row["end_ns"], "source cycle end")
            duration = end - start
            role_bounds = {role: [] for role in ("main", "draft")}
            for layer in row["layers"]:
                left = a_exact_ns(layer["start_ns"], "source layer start")
                right = a_exact_ns(layer["end_ns"], "source layer end")
                if "wall_ms" in layer and (number(layer["wall_ms"]) is None or not math.isclose(
                        layer["wall_ms"], (right - left) / 1e6, rel_tol=1e-12, abs_tol=1e-8)):
                    raise ValueError("source layer wall disagrees with its exact boundaries")
                role_bounds[layer["role"]].append((left, right))
            values, chains = [], []
            for role in ("main", "draft"):
                bounds = sorted(role_bounds[role])
                wall = sum(right - left for left, right in bounds)
                chain = bounds[-1][1] - bounds[0][0]
                values.extend((wall, chain - wall))
                chains.append(chain)
            values.append(duration - sum(chains))
            if any(value < 0 for value in values) or sum(values) != duration:
                raise ValueError("source five-part partition does not close to its exact cycle")
            parts.append(values)
            cycles.append(duration / 1e6)
        means = [statistics.fmean(row[index] for row in parts) / 1e6 for index in range(len(part_keys))]
        if (not math.isclose(statistics.fmean(cycles), result["cycle_ms"], rel_tol=1e-12, abs_tol=1e-8)
                or not math.isclose(math.fsum(means), result["cycle_ms"], rel_tol=1e-12, abs_tol=1e-8)):
            raise ValueError("source measured parts disagree with the aggregate selected-rank cycle")
        result["breakdown"] = [{"key": key, "value_ms": value} for key, value in zip(part_keys, means)]
    except (ValueError, KeyError, TypeError, ArithmeticError) as error:
        result["breakdown_reason"] = str(error)
    present = any(result[field] is not None for field in ("per_device_tokens_s", "cycle_ms", "tpot_ms"))
    result["status"] = ("AVAILABLE" if not result["reason"] and not result["breakdown_reason"]
                        else "PARTIAL" if present else "UNAVAILABLE")
    return result


def _aligned_source_rank_hotspots(method, selected, rank):
    """Reuse only saved whole-layer hotspots from this method and source rank."""
    groups = (method if method.get("selected_rank") == rank else selected).get("operator_hotspots") or []
    classes = {(row.get("role"), row.get("attention")): row for row in selected.get("class_means") or []}
    for group in groups:
        parent = classes.get((group.get("role"), group.get("attention"))) or {}
        references = parent.get("reference_layers")
        if not references or group.get("reference_layers") != references:
            return []
        for kernel in group.get("kernels") or []:
            example = kernel.get("example") or {}
            if (example.get("rank") != rank or example.get("layer") not in references
                    or any(record.get("rank") != rank for record in example.get("records") or [])):
                return []
    return groups


def _aligned_source_rank_stages(method, selected, rank):
    """Keep method-specific parents; reuse only this method's same-rank evidence."""
    groups = selected.get("target_stage_breakdowns") or []
    stored = method.get("target_stage_breakdowns") or []
    if method.get("selected_rank") != rank:
        return groups
    if not groups:
        return stored
    group_fields = ("role", "attention", "status", "reference_layers", "target_layers", "rounds",
                    "source_wall_ms", "target_wall_ms", "target_total_ms")
    stage_fields = ("stage_key", "stage_order", "source_ms", "delta_ms", "target_ms",
                    "target_total_ms", "cycle_share")
    output = []
    for group in groups:
        matches = [item for item in stored if all(item.get(key) == group.get(key) for key in group_fields)]
        if len(matches) != 1:
            output.append(group)
            continue
        stages = []
        for stage in group.get("stage_rows") or []:
            previous = [item for item in matches[0].get("stage_rows") or []
                        if all(item.get(key) == stage.get(key) for key in stage_fields)]
            if ("operator_breakdown" not in stage and len(previous) == 1
                    and isinstance(previous[0].get("operator_breakdown"), dict)):
                stage = dict(stage, operator_breakdown=previous[0]["operator_breakdown"])
            stages.append(stage)
        output.append(dict(group, stage_rows=stages))
    return output


def _lm_stored_prepare_groups(method, selected, rank):
    """Reuse source preparation observations only with the same rank/references."""
    groups = (method if method.get("selected_rank") == rank else selected).get("attention_prepare_breakdowns") or []
    parents = {(row.get("role"), row.get("attention")): row for row in selected.get("class_means") or []}
    stage_parents = {(row.get("role"), row.get("attention")): row
                     for row in selected.get("target_stage_breakdowns") or []}
    for group in groups:
        key = group.get("role"), group.get("attention")
        references = (parents.get(key) or {}).get("reference_layers")
        rounds = group.get("rounds")
        stage = stage_parents.get(key) or {}
        if (group.get("rank") != rank or not references or group.get("reference_layers") != references
                or type(rounds) is not int or rounds <= 0
                or group.get("layer_round_samples") != rounds * len(references)
                or stage.get("rounds", rounds) != rounds):
            return []
    return groups


def align_report_source_rank(report):
    """Pure offline reselection from stored per-rank estimates, without CSV I/O.

    Copy only changed containers, sharing untouched evidence as read-only data.
    Every available method uses the source full-round mean rank chosen before
    extrapolation. Missing operator/PMU data for that rank stays unavailable;
    another method's modeled stage/operator rows are never borrowed.
    """
    if not isinstance(report, dict) or not isinstance(report.get("cases"), list):
        raise ValueError("source-rank alignment requires a report with a cases list")
    cases = []
    for original in report["cases"]:
        try:
            selection = _lm_source_rank_selection(original)
            rank = selection["selected_rank"]
            projection = original.get("projection") or {}
            methods = []
            for method in projection.get("layer_mean_methods") or []:
                aligned = dict(method, source_rank=rank, rank_selection=selection)
                aligned.pop("focus_selected_rank", None)
                if method.get("status") == LAYER_MEAN_STATUS and not method.get("reasons"):
                    matches = [item for item in method.get("per_rank") or [] if item.get("rank") == rank]
                    if len(matches) != 1:
                        raise ValueError(str(method.get("id")) + " has no unique stored per_rank result for " + rank)
                    selected, = matches
                    for field in ("cycle_ms", "per_device_tokens_s", "global_tokens_s", "tpot_ms"):
                        _lm_number(selected.get(field), "stored " + str(method.get("id")) + " " + field, True)
                    if selected.get("source_cycle_ms") is not None and not math.isclose(
                            _lm_number(selected["source_cycle_ms"], "stored source cycle", True),
                            selection["selected_source_cycle_ms"], rel_tol=1e-12, abs_tol=1e-8):
                        raise ValueError("stored method source cycle disagrees with the common source rank")
                    for field in ("cycle_ms", "per_device_tokens_s", "global_tokens_s", "tpot_ms"):
                        aligned[field] = selected.get(field)
                    aligned.update(selected_rank=rank,
                        source_cycle_ms=selected.get("source_cycle_ms", selection["selected_source_cycle_ms"]),
                        aggregation="per_round_layer_type_means_on_shared_source_cycle_rank",
                        class_means=selected.get("class_means") or [], role_details=selected.get("role_details") or [],
                        source_partition=selected.get("source_partition") or {}, breakdown=selected.get("breakdown") or [],
                        operator_hotspots=_aligned_source_rank_hotspots(method, selected, rank),
                        target_stage_breakdowns=_aligned_source_rank_stages(method, selected, rank),
                        attention_prepare_breakdowns=_lm_stored_prepare_groups(method, selected, rank))
                else:
                    # An unavailable estimate must not expose an old selected
                    # rank or stale target diagnostics after the policy changes.
                    matches = [item for item in method.get("per_rank") or [] if item.get("rank") == rank]
                    selected = matches[0] if len(matches) == 1 else {}
                    aligned.update(selected_rank=None, source_cycle_ms=selection["selected_source_cycle_ms"],
                        cycle_ms=None, per_device_tokens_s=None,
                        global_tokens_s=None, tpot_ms=None, class_means=selected.get("class_means") or [],
                        role_details=selected.get("role_details") or [], source_partition=selected.get("source_partition") or {},
                        breakdown=[], operator_hotspots=[], target_stage_breakdowns=[], attention_prepare_breakdowns=[])
                if "target_stage_breakdowns" in method:
                    # Preserve the original scope of same-rank legacy kernels.
                    # An empty new field would hide the renderer's legacy path.
                    legacy = [dict(group, kernels=[kernel for stage in group.get("stage_rows") or []
                        for kernel in (stage.get("operator_breakdown") or {}).get("kernels") or []])
                        for group in method.get("target_stage_breakdowns") or []]
                    if ("operator_hotspots" not in method and aligned.get("selected_rank") == method.get("selected_rank")
                            and _aligned_source_rank_hotspots(dict(method, operator_hotspots=legacy), selected, rank)):
                        aligned.pop("operator_hotspots", None)
                previous = method.get("source_rank_alignment")
                previous = previous if isinstance(previous, dict) else {}
                aligned["source_rank_alignment"] = {
                    "mode": "offline_reselection_from_stored_per_rank",
                    "stored_selected_rank": previous.get("stored_selected_rank", method.get("selected_rank")),
                    "selected_source_rank": rank, "source_csv_read": False,
                    "operator_scope": "same_method_same_rank_only; absent evidence is not reconstructed"}
                methods.append(aligned)
            source = original.get("source") or {}
            aggregate = dict(source.get("aggregate") or {}, selected_rank=rank,
                             cycle_ms=selection["selected_source_cycle_ms"])
            cases.append(dict(original, source=dict(source, aggregate=aggregate),
                projection=dict(projection, layer_mean_methods=methods, rank_selection=selection)))
        except (ValueError, KeyError, TypeError, ArithmeticError) as error:
            name = original.get("name", "unknown") if isinstance(original, dict) else "unknown"
            raise ValueError("case=" + str(name) + ": cannot align stored source rank: " + str(error)) from error
    contract = dict(report.get("contract") or {})
    contract["source_rank_alignment"] = "offline stored per_rank reselection; no CSV reread or new device evidence"
    if "projection" in contract:
        contract.setdefault("source_rank_alignment_previous_projection", contract["projection"])
        contract["projection"] = ("select shared rank by retained source full-cycle mean before extrapolation; "
                                  "offline reselection from stored per_rank method results")
    return dict(report, cases=cases, contract=contract)


BOUND_ENGINE_VERSION = "20261110.1.evidence_roofline"
_BOUND_HARDWARE_KEYS = {"name", "architecture", "scope", "peak_tflops_by_dtype",
                        "memory_bandwidth_gbps", "memory_level", "provenance"}
_BOUND_WORK_KEYS = {"description", "compute_dtype", "flops_per_call", "memory_bytes_per_call",
                   "memory_bytes_basis", "memory_level", "workload_basis", "provenance"}


def validate_bound_profile(profile):
    """Validate explicit source-device ceilings, never infer peaks or FP8 scaling."""
    if not isinstance(profile, dict) or type(profile.get("schema_version")) is not int or profile["schema_version"] != 1:
        raise ValueError("bound profile requires schema_version=1")
    if set(profile) - {"schema_version", "cases"} or not isinstance(profile.get("cases"), dict):
        raise ValueError("bound profile accepts only schema_version and cases object")

    def positive(value, name):
        try:
            valid = type(value) in (int, float) and math.isfinite(value) and value > 0
        except (OverflowError, ValueError):
            valid = False
        if value is not None and not valid:
            raise ValueError(name + " must be a finite positive number or null")

    for name, case in profile["cases"].items():
        if not isinstance(name, str) or not name or not isinstance(case, dict):
            raise ValueError("bound profile case name and object are required")
        if set(case) - {"source_rank", "hardware", "operators"}:
            raise ValueError("unknown bound profile case fields: " + name)
        if not isinstance(case.get("source_rank"), str) or not case["source_rank"]:
            raise ValueError("bound profile requires explicit source_rank: " + name)
        hw, operators = case.get("hardware"), case.get("operators")
        if not isinstance(hw, dict) or set(hw) - _BOUND_HARDWARE_KEYS or not isinstance(operators, dict):
            raise ValueError("bound profile hardware/operators schema mismatch: " + name)
        for key in ("name", "architecture", "memory_level", "provenance"):
            if hw.get(key) is not None and not isinstance(hw[key], str):
                raise ValueError("hardware." + key + " must be text or null")
        if hw.get("scope") != "logical_npu":
            raise ValueError("hardware.scope must be logical_npu; physical-card/system peaks cannot be mixed with rank time")
        peaks = hw.get("peak_tflops_by_dtype", {})
        if not isinstance(peaks, dict) or any(not isinstance(key, str) or not key.strip() for key in peaks):
            raise ValueError("peak_tflops_by_dtype must be an object with explicit dtype names")
        if len({key.upper().strip() for key in peaks}) != len(peaks):
            raise ValueError("duplicate compute dtype in hardware peak map")
        for key, value in peaks.items():
            positive(value, "peak_tflops_by_dtype." + key)
        positive(hw.get("memory_bandwidth_gbps"), "memory_bandwidth_gbps")
        for key, op in operators.items():
            if not isinstance(key, str) or not key or not isinstance(op, dict) or set(op) - _BOUND_WORK_KEYS:
                raise ValueError("bound operator must use an exact fingerprint and known fields")
            for field in ("description", "compute_dtype", "memory_level", "provenance"):
                if op.get(field) is not None and not isinstance(op[field], str):
                    raise ValueError("operator." + field + " must be text or null")
            for field in ("flops_per_call", "memory_bytes_per_call"):
                positive(op.get(field), "operator." + field)
            if op.get("memory_bytes_basis") not in (None, "measured", "model"):
                raise ValueError("memory_bytes_basis must be measured, model or null")
            if op.get("workload_basis") not in (None, "constant_per_call"):
                raise ValueError("workload_basis must be constant_per_call or null; variable active rows need per-call evidence")
    return profile


def _bound_method_kernels(method):
    if "operator_hotspots" in method:
        for group in method.get("operator_hotspots") or []:
            yield from group.get("kernels") or []
        return
    # Read-only compatibility for saved reports; no stage analysis is rerun.
    for group in method.get("target_stage_breakdowns") or []:
        for stage in group.get("stage_rows") or []:
            yield from (stage.get("operator_breakdown") or {}).get("kernels") or []


def operator_bound_profile_template(report):
    """An editable evidence template, not guessed hardware/workload parameters."""
    cases = {}
    for case in report.get("cases") or []:
        methods = (case.get("projection") or {}).get("layer_mean_methods") or []
        ranks = {method.get("selected_rank") for method in methods if method.get("selected_rank") is not None}
        if len(ranks) > 1:
            raise ValueError("bound template needs one shared source rank; use --align-source-rank first")
        if not ranks:
            continue
        rank, = ranks
        operators = {}
        for method in methods:
            for kernel in _bound_method_kernels(method):
                operators[kernel["key"]] = {"description": str(kernel.get("op_type") or kernel.get("name") or "")
                    + " | " + str(kernel.get("input_shapes") or ""),
                    "compute_dtype": None, "flops_per_call": None, "memory_bytes_per_call": None,
                    "memory_bytes_basis": None, "memory_level": None, "workload_basis": None, "provenance": None}
        cases[case["name"]] = {"source_rank": rank, "hardware": {"name": None, "architecture": None,
            "scope": "logical_npu", "peak_tflops_by_dtype": {}, "memory_bandwidth_gbps": None,
            "memory_level": None, "provenance": None}, "operators": operators}
    return {"schema_version": 1, "cases": cases}


def _lm_operator_roofline(member, pmu, operator_profile=None, hardware=None):
    """Analytic model on the SAME native call, separate from pipeline screening.

    No tensor-footprint/HBM equivalence, grouped active-row assumption, generic
    low-precision multiplier, or per-core-counter/device-total conversion.
    """
    result = {"status": "unavailable", "label": "定量模型未建立", "confidence": "未判断",
        "bound_verified": False, "scope": "source_unique_native_whole_call_mean; logical_npu",
        "missing": [], "caveats": ["Roofline是给定工作量和硬件上限下的模型，不证明关键路径或可节省时间。",
        "流水活动比不是MFU；GM通路数据量不自动等于HBM流量；未把KB或每核fops猜成全设备bytes/FLOPs。"]}
    name = str(member.get("name") or "") + " " + str(member.get("op_type") or "")
    if member.get("record_kind") == "synchronization_control" or re.search(
            r"hccl|hcom|dispatch|combine|alltoall|allgather|allreduce|reducescatter|sendrecv", name, re.I):
        result.update(status="not_applicable", label="通信/同步记录不套计算Roofline")
        return result
    if "aicpu" in (" ".join(pmu.get("core_types") or []) + " " + str(member.get("task_type") or "")).lower().replace("_", ""):
        result.update(status="not_applicable", label="AICPU不套AI Core算力Roofline")
        return result
    op, hw = operator_profile or {}, hardware or {}
    coverage = pmu.get("coverage") or {}
    duration, calls = coverage.get("total_duration_ms"), coverage.get("total_calls")
    if (type(duration) not in (float, int) or not math.isfinite(duration) or duration <= 0
            or type(calls) is not int or calls <= 0):
        result["missing"].append("原生整次调用时长与调用数（不能用段内裁剪时长替代）")
    else:
        actual_us = duration / calls * 1000
        if not math.isfinite(actual_us) or actual_us <= 0:
            result.update(status="inconsistent", label="整次调用时长超出有效数值范围")
            return result
        result["duration_mean_us"] = actual_us
    for field, description in (("name", "源逻辑NPU型号"), ("architecture", "硬件架构"),
                               ("provenance", "同精度硬件峰值来源"), ("memory_level", "带宽对应的存储层级")):
        if not str(hw.get(field) or "").strip():
            result["missing"].append(description)
    dtype = str(op.get("compute_dtype") or "").upper().strip()
    peak = {key.upper().strip(): value for key, value in (hw.get("peak_tflops_by_dtype") or {}).items()}.get(dtype)
    if peak is None:
        result["missing"].append("匹配实际计算dtype的TFLOP/s峰值（不从输入dtype推定）")
    for field, description in (("flops_per_call", "每调用有效FLOPs"),
                               ("memory_bytes_per_call", "同层级每调用流量bytes"),
                               ("memory_bytes_basis", "流量为实测还是模型"),
                               ("provenance", "工作量/流量依据")):
        if op.get(field) is None or isinstance(op.get(field), str) and not op[field].strip():
            result["missing"].append(description)
    if not str(op.get("memory_level") or "").strip():
        result["missing"].append("每调用bytes的存储层级")
    elif hw.get("memory_level") and op["memory_level"].upper().strip() != hw["memory_level"].upper().strip():
        result.update(status="inconsistent", label="流量层级与带宽峰值层级不匹配")
        return result
    if op.get("workload_basis") != "constant_per_call":
        result["missing"].append("同指纹各调用有效工作量固定的证据（GMM容量/填充行不等于有效行）")
    if hw.get("memory_bandwidth_gbps") is None:
        result["missing"].append("同存储层级GB/s带宽峰值")
    if result["missing"]:
        return result
    flops, traffic, bw = op["flops_per_call"], op["memory_bytes_per_call"], hw["memory_bandwidth_gbps"]
    duration = result["duration_mean_us"]
    compute_us, memory_us = flops / peak / 1e6, traffic / bw / 1000
    theoretical_us = max(compute_us, memory_us)
    derived = [compute_us, memory_us, theoretical_us, flops / traffic, peak * 1000 / bw,
               flops / duration / 1e6, traffic / duration / 1000,
               compute_us / duration, memory_us / duration, theoretical_us / duration]
    if not all(math.isfinite(value) and value > 0 for value in derived):
        result.update(status="inconsistent", label="模型数值超出有效范围，核对单位和数量级")
        return result
    direction = "compute" if compute_us > 1.25 * memory_us else "memory" if memory_us > 1.25 * compute_us else "balanced"
    result.update(status="modeled", label={"compute": "模型偏计算侧", "memory": "模型偏存储侧", "balanced": "模型计算/存储接近"}[direction],
        direction=direction, confidence="中" if op["memory_bytes_basis"] == "measured" else "低",
        compute_dtype=dtype, hardware_name=hw["name"], architecture=hw["architecture"], memory_level=hw["memory_level"],
        flops_per_call=flops, memory_bytes_per_call=traffic, memory_bytes_basis=op["memory_bytes_basis"],
        peak_tflops=peak, peak_bandwidth_gbps=bw, compute_lower_bound_us=compute_us,
        memory_lower_bound_us=memory_us, ideal_lower_bound_us=theoretical_us,
        arithmetic_intensity=flops / traffic, ridge_point_flops_per_byte=peak * 1000 / bw,
        achieved_tflops=flops / duration / 1e6, achieved_bandwidth_gbps=traffic / duration / 1000,
        compute_peak_fraction=compute_us / duration, bandwidth_peak_fraction=memory_us / duration,
        model_efficiency=theoretical_us / duration,
        provenance={"hardware": hw["provenance"], "workload": op["provenance"]})
    if op["memory_bytes_basis"] == "model":
        result["caveats"].append("bytes是流量模型：带宽/算术强度及存储侧方向均不是实测HBM结果。")
    if theoretical_us > duration * 1.05:
        result.update(status="inconsistent", confidence="未判断", label="模型与实测不一致，先核对工作量/峰值/单位/范围")
    result["caveats"].append("比较均值不能代替逐调用或逐核诊断；没有把1−VEC或1−MAC当作C/V空泡。")
    return result


def refresh_report_operator_bounds(report, profile=None):
    """Copy changed PMU containers only; no CSV reads, re-estimation or rank changes."""
    if not isinstance(report, dict) or not isinstance(report.get("cases"), list):
        raise ValueError("bound refresh requires a report with cases")
    if profile is None:
        profile = (report.get("operator_bound_analysis") or {}).get("profile")
    if profile is not None:
        validate_bound_profile(profile)
    configured = (profile or {}).get("cases") or {}
    unknown_cases = set(configured) - {case.get("name") for case in report["cases"]}
    if unknown_cases:
        raise ValueError("bound profile case not present: " + ", ".join(sorted(unknown_cases)))
    cases, updated = [], 0
    for case in report["cases"]:
        case_profile = configured.get(case.get("name")) or {}
        operators = case_profile.get("operators") or {}
        projection, methods, seen = case.get("projection") or {}, [], set()
        if case_profile:
            ranks = {method.get("selected_rank") for method in projection.get("layer_mean_methods") or []
                     if method.get("selected_rank") is not None}
            if ranks != {case_profile["source_rank"]}:
                raise ValueError("bound profile source_rank differs from method selected rank: " + str(case.get("name")))
        def refresh_kernel(kernel, method):
            nonlocal updated
            key, pmu = kernel.get("key"), dict(kernel.get("pmu") or {})
            seen.add(key)
            op = operators.get(key)
            if op is not None and method.get("selected_rank") != case_profile.get("source_rank"):
                raise ValueError("bound profile source_rank differs from method selected rank: " + str(case.get("name")))
            metrics = {field: (dict(item, field_info=dict(_A_PMU_FIELD_INFO[field]))
                if isinstance(item, dict) and field in _A_PMU_FIELD_INFO and not item.get("field_info") else item)
                for field, item in (pmu.get("metrics") or {}).items()}
            pmu["metrics"] = metrics
            coverage = pmu.get("coverage") or {}
            samples = [{"core_type": core, "metrics": {field: item["value"] for field, item in metrics.items()
                if isinstance(item, dict) and type(item.get("value")) in (float, int)}}
                for core in pmu.get("core_types") or []]
            pmu["bound"] = _lm_operator_pmu_bound(kernel, metrics, coverage, samples,
                sample_diagnostics=pmu.get("sample_diagnostics"))
            pmu["roofline"] = _lm_operator_roofline(kernel, pmu, op, case_profile.get("hardware"))
            pmu["scope_note"] = _LM_PMU_NOTE
            pmu["bound_engine_version"] = BOUND_ENGINE_VERSION
            updated += 1
            return dict(kernel, pmu=pmu)

        for method in projection.get("layer_mean_methods") or []:
            if "operator_hotspots" in method:
                groups = [dict(group, kernels=[refresh_kernel(kernel, method)
                    for kernel in group.get("kernels") or []]) for group in method.get("operator_hotspots") or []]
                methods.append(dict(method, operator_hotspots=groups))
            else:
                # Old JSON keeps saved evidence only. This path performs no
                # stage boundaries, operator coverage sweeps or target deltas.
                groups = []
                for group in method.get("target_stage_breakdowns") or []:
                    stages = []
                    for stage in group.get("stage_rows") or []:
                        breakdown = stage.get("operator_breakdown")
                        stages.append(dict(stage, operator_breakdown=dict(breakdown,
                            kernels=[refresh_kernel(kernel, method) for kernel in breakdown.get("kernels") or []]))
                            if isinstance(breakdown, dict) else stage)
                    groups.append(dict(group, stage_rows=stages))
                methods.append(dict(method, target_stage_breakdowns=groups))
        if set(operators) - seen:
            raise ValueError("bound profile operator fingerprint not present: " + str(case.get("name")))
        cases.append(dict(case, projection=dict(projection, layer_mean_methods=methods)))
    return dict(report, cases=cases, operator_bound_analysis={"schema_version": 1,
        "engine_version": BOUND_ENGINE_VERSION, "source_csv_read": False, "updated_kernel_references": updated,
        "profile": profile, "scope": "pipeline screening and explicit analytic model; no certified causal bound"})


def read_reference(path):
    if path is None:
        return []
    with _io_path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError('Communication reference has empty or duplicate headers')
        if 'bs' not in reader.fieldnames:
            raise ValueError('Communication reference needs bs column')
        return list(reader)


def _case_analysis_plan(case, model, target, base):
    files, names = case_inputs(case, base)
    case = {**case, '_rank_coverage_complete': rank_coverage(names, case)}
    residual_dir = case.pop('_step_residual_dir', None)
    schedule, _, errors = b_schedule(model, case, target)
    shapes, shape_errors = b_shapes(model, target, case)
    source_errors = errors + shape_errors
    required = {role: shape['target']['num_experts_per_tok'] != shape['source']['num_experts_per_tok']
                for role, shape in shapes.items()} if not source_errors else {}
    excluded = set(case.get('exclude_target_layers', [0]))
    return {'case': case, 'model': model, 'target': target, 'base': base,
            'files': files, 'names': names, 'residual_dir': residual_dir,
            'schedule': schedule, 'required': required, 'excluded': excluded,
            'source_errors': source_errors}


def _case_trace_path(case, rank, base):
    value = next((item.get('trace_path') for item in case.get('inputs', []) if item.get('rank') == rank), None)
    if value is None:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(base) / path


def _analyze_case_rank(plan, rank_index, *, capture_hashes=None, prepare_source=True, context=None):
    """Analyze a rank using the complete case context, without changing rank coverage."""
    case, model, base = plan['case'], plan['model'], plan['base']
    path, rank = plan['files'][rank_index], plan['names'][rank_index]
    rank_number, names = rank_index + 1, plan['names']
    residual_dir, schedule = plan['residual_dir'], plan['schedule']
    excluded, required = plan['excluded'], plan['required']
    prepared, source_errors = None, []
    rank_started = stage_started = time.perf_counter()
    for info in _io_path(path.parent.parent).glob('profiler_info*.json'):
        common = json.loads(info.read_text(encoding='utf-8-sig')).get('config', {}).get('common_config', {})
        if common.get('with_stack') is True or common.get('with_modules') is True:
            raise ValueError(f'{info}: enabled stack/modules capture conflicts with timing baseline')
    print(f'  读取 {rank}（{rank_number}/{len(names)}）: {path}', flush=True)
    capture = read_capture(path, rank)
    capture_meta = {key: capture.get(key) for key in ('rank', 'path', 'sha256', 'device_id', 'duplicate_rows')}
    if context is not None:
        context['capture'] = capture_meta
    print(f'  {rank} CSV/PMU读取完成：{len(capture["tasks"])}条任务，'
          f'{time.perf_counter() - stage_started:.2f}s；开始HC周期识别', flush=True)
    stage_started = time.perf_counter()
    if capture_hashes is not None:
        if capture['sha256'] in capture_hashes:
            raise ValueError('Identical CSV content was selected as different global ranks: '
                             + capture_hashes[capture['sha256']] + ' and ' + rank)
        capture_hashes[capture['sha256']] = rank
    measured = measure_capture(capture, model, case, base)
    print(f'  {rank} HC周期识别完成：{len(measured["rounds"])}轮，'
          f'{time.perf_counter() - stage_started:.2f}s；开始整层统计', flush=True)
    trace_path = _case_trace_path(case, rank, base)
    try:
        # The CLI always supplies its output directory. Direct API callers
        # still receive base measurements without writing beside inputs or
        # returning references to deleted temporary detail files.
        with (nullcontext(residual_dir) if residual_dir is not None else
              tempfile.TemporaryDirectory(prefix='ep128-residual-')) as detail_dir:
            stage_started = time.perf_counter()
            try:
                measured['layer_diagnostics'], measured['swa_diagnostics'] = layer_analyze_capture(
                    capture, measured, detail_dir, with_swa_compat=True)
            except (OSError, ValueError, TypeError, ArithmeticError) as error:
                for field in ('layer_diagnostics', 'swa_diagnostics'):
                    measured[field] = {'status': 'ERROR', 'reason': str(error),
                                       'layer_summary': [], 'stage_summary': [], 'stages_csv': None}
            print(f'  {rank} 整层统计结束：{time.perf_counter() - stage_started:.2f}s；'
                  '开始HC剩余区间/Host来源统计', flush=True)
            stage_started = time.perf_counter()
            measured['step_residuals'] = residual_analyze_capture(
                capture, measured, detail_dir, trace_path=trace_path, case=case,
                progress=lambda message: print('    ' + message, flush=True))
            print(f'  {rank} HC剩余区间/Host来源统计结束：'
                  f'{time.perf_counter() - stage_started:.2f}s', flush=True)
    except (OSError, ValueError, TypeError, ArithmeticError) as error:
        measured['step_residuals'] = {'status': 'ERROR', 'windows': [], 'summary': [],
                                      'trace': {'status': 'ERROR', 'reason': str(error)}}
        measured['warnings'].append('HC_RESIDUAL_DIAGNOSTIC_FAILED: ' + str(error))
    finally:
        if residual_dir is None:
            for field in ('device_tasks_csv', 'host_events_csv', 'stages_csv', 'source_links_csv'):
                measured['step_residuals'][field] = None
            focus = measured['step_residuals'].get('focus_diagnostics')
            if isinstance(focus, dict):
                for field in ('segments_csv', 'steps_csv'):
                    focus[field] = None
            for field in ('layer_diagnostics', 'swa_diagnostics'):
                if isinstance(measured.get(field), dict):
                    measured[field]['stages_csv'] = None
    if prepare_source and not plan['source_errors']:
        print(f'  {rank} 开始逐轮算子/PMU汇总', flush=True)
        stage_started = time.perf_counter()
        try:
            starts = [task.start_ns for task in capture['tasks']]
            time_index = ATimeIndex(capture['tasks'])
            prepared = [_lm_source_round(cycle, capture['tasks'], starts, model, case,
                                         schedule, excluded, required, time_index=time_index,
                                         rank=rank) for cycle in measured['rounds']]
        except (ValueError, KeyError, TypeError, ArithmeticError) as error:
            source_errors.append(str(error))
        print(f'  {rank} 逐轮算子/PMU汇总结束：{time.perf_counter() - stage_started:.2f}s', flush=True)
    print(f'  {rank} 分析结束：共{time.perf_counter() - rank_started:.2f}s', flush=True)
    return {'capture': capture_meta, 'measurement': measured,
            'prepared': prepared, 'source_errors': source_errors}


def _assemble_case_analysis(plan, rank_results):
    """Replay original rank ordering, duplicate checks and first prepare-error semantics."""
    case, model, target = plan['case'], plan['model'], plan['target']
    names = plan['names']
    captures, measurements, capture_hashes, prepared = [], [], {}, {}
    source_errors = list(plan['source_errors'])
    for result in rank_results:
        capture = result.get('capture')
        if capture is not None:
            if capture['sha256'] in capture_hashes:
                raise ValueError('Identical CSV content was selected as different global ranks: '
                                 + capture_hashes[capture['sha256']] + ' and ' + capture['rank'])
            capture_hashes[capture['sha256']] = capture['rank']
        if 'failure' in result:
            raise ValueError(result['failure'])
        captures.append(capture)
        measurements.append(result['measurement'])
        if not source_errors:
            source_errors.extend(result['source_errors'])
            if result['prepared'] is not None:
                prepared[capture['rank']] = result['prepared']
    reasons = [message for item in measurements for message in item.get('warnings', [])]
    if not case['_rank_coverage_complete']:
        reasons.append(f'RANK_COVERAGE: captured {len(names)}/{case["expected_ranks"]}; only captured ranks are estimated')
    return {'name': case['name'], 'config': case, 'source_model': model, 'target_model': target,
            'captures': captures, 'measurements': measurements, 'source': summarize_source(measurements, case),
            'projection': {}, 'review': {'reasons': sorted(set(reasons)), 'findings': [
                'All source layers are measured; main0 is excluded only from reference means.',
                'Source HC walls include existing communication and compute; add only modeled deltas.',
                'Recorded task union excludes duplicate overlap and does not add Wait to wall time.',
                'Same-role boundaries and the cross-role/tail residual are retained once.',
                'Per-card throughput divides configured system output by physical cards.']},
            '_prepared_layer_means': prepared, '_layer_mean_source_errors': source_errors}


def analyze_case(case, model, target, base, reference_rows=None):
    """Serial API; CLI rank parallelism uses the same rank analysis and assembly."""
    plan = _case_analysis_plan(case, model, target, base)
    results, capture_hashes = [], {}
    source_errors = list(plan['source_errors'])
    for rank_index in range(len(plan['names'])):
        result = _analyze_case_rank(plan, rank_index, capture_hashes=capture_hashes,
                                    prepare_source=not source_errors)
        results.append(result)
        source_errors.extend(result['source_errors'])
    return _assemble_case_analysis(plan, results)


@contextmanager
def atomic_writer(path, encoding='utf-8'):
    """Close temporary handles before replace/cleanup, including on Windows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding=encoding, newline='', dir=path.parent,
                                         prefix='.' + path.name + '.', delete=False) as stream:
            temporary = Path(stream.name)
            yield stream
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


# HC-residual base measurements; all times are observations, never extra costs.
def residual_ns(value):
    return a_exact_ns(value, "residual boundary")


@contextmanager
def residual_csv(path, fields):
    with atomic_writer(path, encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        yield writer


RESIDUAL_VERSION = PROFILE_VERSION


RESIDUAL_CHUNK_BYTES = 256 * 1024


RESIDUAL_MAX_EVENT_CHARS = 16 * 1024 * 1024


RESIDUAL_ANCHOR_LIMIT = 512


RESIDUAL_MIN_ANCHORS = 3


RESIDUAL_CLOCK_TOLERANCE_NS = 1000


RESIDUAL_SCOPE = "HC_cycle_residual_not_ProfilerStep_or_verified_request_iteration"


RESIDUAL_COMM = re.compile(r"MoeDistribute(Dispatch|Combine)(?:V\d+)?", re.I)


def residual_complement(left, right, intervals):
    result, cursor = [], left
    for start, end in intervals:
        if start > cursor:
            result.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < right:
        result.append((cursor, right))
    return result


def residual_windows(measured):
    windows, previous = [], None
    for cycle in measured.get("rounds", []):
        start, end = residual_ns(cycle["start_ns"]), residual_ns(cycle["end_ns"])
        if end <= start or previous is not None and start < previous:
            raise ValueError("residual HC cycles overlap or have nonpositive duration")
        previous = end
        layers = sorted(cycle["layers"], key=lambda layer: residual_ns(layer["start_ns"]))
        roles = [layer.get("role") for layer in layers]
        main = [layer for layer in layers if layer.get("role") == "main"]
        draft = [layer for layer in layers if layer.get("role") == "draft"]
        if not main or not draft or roles != ["main"] * len(main) + ["draft"] * len(draft):
            raise ValueError("residual windows require contiguous main then draft HC chains")
        cursor = start
        for layer in layers:
            a, b = residual_ns(layer["start_ns"]), residual_ns(layer["end_ns"])
            if not cursor <= a < b <= end:
                raise ValueError("residual HC layers overlap or cross the cycle")
            cursor = b
        first = residual_ns(main[0]["start_ns"])
        if first != start:
            raise ValueError("HC cycle must begin at the first main HCPre; prefix cannot be silently omitted")
        main_end, draft_start = residual_ns(main[-1]["end_ns"]), residual_ns(draft[0]["start_ns"])
        draft_end = residual_ns(draft[-1]["end_ns"])
        residual = end - start - (main_end - first) - (draft_end - draft_start)
        pairs = (("main_to_draft", "主模型结束至草稿开始", main_end, draft_start),
                 ("draft_to_nextmain", "草稿结束至下一轮主模型开始", draft_end, end))
        if sum(b - a for _, _, a, b in pairs) != residual:
            raise ValueError("residual window durations do not close to the measured HC cycle")
        if "duration_ms" in cycle and abs(float(cycle["duration_ms"]) - (end - start) / 1e6) > 1e-8:
            raise ValueError("HC cycle duration contradicts residual window timestamps")
        for key, label, left, right in pairs:
            windows.append({"round_id": cycle.get("round_id"), "window_key": key, "label": label,
                            "start_ns": str(left), "end_ns": str(right), "duration_ms": (right - left) / 1e6,
                            "cycle_residual_ms": residual / 1e6, "closed": True, "scope": RESIDUAL_SCOPE})
    if not windows:
        raise ValueError("no retained HC cycles for residual analysis")
    return windows


RESIDUAL_DEVICE_FIELDS = ("rank", "round_id", "window_key", "row_index", "row_indices", "name", "op_type",
                  "device_id", "model_id", "stream_id", "task_id", "context_id", "batch_id", "subtask_id",
                  "task_type", "op_state", "input_shapes", "output_shapes", "input_dtypes", "output_dtypes",
                  "start_ns", "end_ns", "duration_ms", "clip_start_ns", "clip_end_ns",
                  "clip_duration_ms", "wait_ms_diagnostic")


RESIDUAL_HOST_FIELDS = ("rank", "round_id", "window_key", "trace_event_index", "name", "category", "process_name",
                "pid", "tid", "trace_start_ns", "aligned_start_ns", "aligned_end_ns", "duration_ms",
                "clip_start_ns", "clip_end_ns", "clip_duration_ms", "sync_visible", "copy_visible",
                "graph_replay_visible", "args_json")


RESIDUAL_HOST_NUMBERS = ("host_span_union_ms", "host_in_device_no_recorded_ms", "host_event_count",
                 "host_sync_events", "host_copy_events", "host_graph_replay_events")

RESIDUAL_DMA_NUMBERS = ("trace_dma_union_ms", "trace_dma_in_csv_uncovered_ms", "uncovered_after_trace_dma_ms")

RESIDUAL_SOURCE_COUNTS = ("source_device_tasks", "source_cpu_tasks", "source_api_tasks", "source_queue_tasks",
                          "source_graph_tasks", "source_ambiguous_tasks")
RESIDUAL_SOURCE_NUMBERS = ("source_cpu_union_ms", "source_cpu_span_ms", "source_api_union_ms",
                           "source_queue_wait_union_ms", "source_submit_to_device_ms")
RESIDUAL_SOURCE_SCOPE = ("按同次trace显式flow、connection_id和correlation_id回查设备任务的Host来源，允许提交早于U；"
    "CPU优先取唯一嵌套cpu_op链的外层；无cpu_op时无Python祖先保留annotation外层口径，"
    "有Python祖先仅取具体且唯一的annotation。Python帧只保留为祖先，不作为来源ID或整轮Host耗时；"
    "CPU为可见提交调用区间union，非CPU忙时；队列等待和提交至执行是延迟，"
    "各列及跨阶段不可相加到U。共享图且无来源的任务不分摊Host时间。")
RESIDUAL_SOURCE_FIELDS = ("row_index", "name", "device_start_ns", "device_end_ns", "connection_id", "status",
    "cpu_event_index", "cpu_name", "cpu_category", "cpu_start_ns", "cpu_end_ns", "cpu_leaf_event_index", "cpu_leaf_name",
    "cpu_ancestors_json", "enqueue_event_index", "enqueue_start_ns", "enqueue_end_ns", "dequeue_event_index",
    "dequeue_start_ns", "dequeue_end_ns", "correlation_id", "node_event_index", "node_start_ns", "node_end_ns",
    "queue_wait_ns", "submit_to_device_ns", "source_before_window_ns", "reason", "flow_ids_json")


def residual_device_rows(capture, windows, index, path):
    uncovered = []
    with residual_csv(path, RESIDUAL_DEVICE_FIELDS) as writer:
        for window in windows:
            left, right = residual_ns(window["start_ns"]), residual_ns(window["end_ns"])
            tasks = index.overlapping(left, right)
            clips = []
            for task in tasks:
                a, b = max(left, task.start_ns), min(right, task.end_ns)
                if b <= a:
                    continue
                clips.append((a, b))
                record = {key: getattr(task, key, None) for key in RESIDUAL_DEVICE_FIELDS
                          if key not in ("row_indices", "start_ns", "end_ns")}
                record.update(rank=capture.get("rank"), round_id=window["round_id"], window_key=window["window_key"],
                              row_indices=json.dumps(getattr(task, "row_indices", [getattr(task, "row_index", None)])),
                              start_ns=str(task.start_ns), end_ns=str(task.end_ns),
                              duration_ms=(task.end_ns - task.start_ns) / 1e6,
                              clip_start_ns=str(a), clip_end_ns=str(b), clip_duration_ms=(b - a) / 1e6,
                              wait_ms_diagnostic=getattr(task, "wait_ns", 0) / 1e6)
                writer.writerow(record)
            busy = a_union(clips)
            busy_ns = sum(b - a for a, b in busy)
            window.update(recorded_busy_ms=busy_ns / 1e6, no_recorded_ms=(right - left - busy_ns) / 1e6,
                          kernel_sum_ms=sum(b - a for a, b in clips) / 1e6, task_count=len(clips))
            window.update(dict.fromkeys(RESIDUAL_HOST_NUMBERS))
            uncovered.append(residual_complement(left, right, busy))
    return uncovered


class residual_JSONStream:
    """Decode one trace event at a time; bound each individual JSON value."""
    def __init__(self, path, chunk_size):
        self.stream = _io_path(path).open("rb")
        self.chunk_size = chunk_size
        self.buffer, self.position, self.eof = "", 0, False
        self.utf8 = codecs.getincrementaldecoder("utf-8-sig")()
        self.decoder = json.JSONDecoder(parse_float=Decimal,
                                        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
        self.digest, self.byte_count, self.max_buffer = hashlib.sha256(), 0, 0

    def close(self):
        self.stream.close()

    def fill(self):
        if self.eof:
            return False
        chunk = self.stream.read(self.chunk_size)
        self.byte_count += len(chunk)
        self.digest.update(chunk)
        self.eof = not chunk
        self.buffer = self.buffer[self.position:] + self.utf8.decode(chunk, final=self.eof)
        self.position = 0
        self.max_buffer = max(self.max_buffer, len(self.buffer))
        return bool(chunk)

    def char(self):
        while self.position >= len(self.buffer):
            if not self.fill():
                return ""
        return self.buffer[self.position]

    def whitespace(self):
        while self.char() and self.char().isspace():
            self.position += 1

    def expect(self, value):
        self.whitespace()
        if self.char() != value:
            raise ValueError("invalid or truncated trace JSON; expected " + repr(value))
        self.position += 1

    def value(self):
        self.whitespace()
        while True:
            try:
                value, stop = self.decoder.raw_decode(self.buffer, self.position)
                if stop - self.position > RESIDUAL_MAX_EVENT_CHARS:
                    raise ValueError("individual trace JSON value exceeds bounded parser limit")
                self.position = stop
                return value
            except json.JSONDecodeError as error:
                if len(self.buffer) - self.position > RESIDUAL_MAX_EVENT_CHARS:
                    raise ValueError("individual trace JSON value exceeds bounded parser limit") from error
                if not self.fill():
                    raise ValueError("invalid or truncated trace JSON event") from error

    def skip_value(self):
        # Outer wrapper fields such as stackFrames can be large. Skip them
        # lexically rather than materializing another giant JSON object.
        self.whitespace()
        first = self.char()
        if not first:
            raise ValueError("truncated trace JSON wrapper")
        if first not in "[{\"":
            while self.char() and self.char() not in ",]} \r\n\t":
                self.position += 1
            return
        stack, quoted, escaped = [], first == '"', False
        if first in "[{":
            stack.append(first)
        self.position += 1
        while True:
            char = self.char()
            if not char:
                raise ValueError("truncated trace JSON wrapper")
            self.position += 1
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
                    if not stack:
                        return
            elif char == '"':
                quoted = True
            elif char in "[{":
                stack.append(char)
            elif char in "]}":
                if not stack or (stack.pop(), char) not in (("[", "]"), ("{", "}")):
                    raise ValueError("mismatched trace JSON wrapper")
                if not stack:
                    return


def residual_iter_trace_events(path, *, chunk_size=RESIDUAL_CHUNK_BYTES, stats=None):
    """Yield dict events from Chrome list/traceEvents JSON without json.load."""
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("trace chunk_size must be a positive integer")
    reader = residual_JSONStream(path, chunk_size)

    def array():
        reader.expect("[")
        reader.whitespace()
        if reader.char() == "]":
            reader.position += 1
            return
        while True:
            event = reader.value()
            if not isinstance(event, dict):
                raise ValueError("trace array must contain JSON event objects")
            yield event
            reader.whitespace()
            separator = reader.char()
            if separator == "]":
                reader.position += 1
                return
            reader.expect(",")

    try:
        reader.whitespace()
        if reader.char() == "[":
            yield from array()
        else:
            reader.expect("{")
            found = False
            while True:
                reader.whitespace()
                if reader.char() == "}":
                    reader.position += 1
                    break
                key = reader.value()
                if not isinstance(key, str):
                    raise ValueError("trace wrapper key is not a string")
                reader.expect(":")
                if key == "traceEvents":
                    if found:
                        raise ValueError("duplicate traceEvents array")
                    found = True
                    yield from array()
                else:
                    reader.skip_value()
                reader.whitespace()
                if reader.char() == "}":
                    reader.position += 1
                    break
                reader.expect(",")
            if not found:
                raise ValueError("trace JSON has no traceEvents array")
        reader.whitespace()
        if reader.char():
            raise ValueError("trailing data after trace JSON")
        if stats is not None:
            stats.update(sha256=reader.digest.hexdigest(), bytes_read=reader.byte_count,
                         parser_max_buffer_chars=reader.max_buffer)
    finally:
        reader.close()


def residual_id(value):
    return None if value is None else str(value).strip()


@lru_cache(maxsize=512)
def residual_arg_key(key):
    return re.sub(r"[^a-z0-9]", "", key.lower())


def residual_args(event):
    raw = event.get("args")
    return {residual_arg_key(str(key)): value for key, value in raw.items()} if isinstance(raw, dict) else {}


def residual_kind(name):
    match = RESIDUAL_COMM.search(str(name))
    return match.group(0).lower() if match else None


@lru_cache(maxsize=256)
def residual_device_category(category):
    return bool(re.search(r"kernel|device|aicore|aicpu|npu", category))


def residual_device_hint(event, args=None):
    cat = str(event.get("cat", "")).lower()
    if args is None:
        args = residual_args(event)
    return bool(residual_device_category(cat) or
                "tasktype" in args and ("physicstreamid" in args or "streamid" in args))


@lru_cache(maxsize=256)
def residual_device_process(name):
    return bool(re.search(r"ascend.hardware|device|kernel|gpu|npu", name, re.I))


@lru_cache(maxsize=512)
def residual_host_category(category, process):
    return bool(set(re.split(r"[,; ]+", category)).intersection(("cpu_op", "python_function", "user_annotation"))
                or re.search(r"cann|runtime|^python$", process, re.I)
                or category in ("cann", "runtime", "cann_api"))


def residual_host(event, processes, args=None, device_hint=None):
    process = processes.get(residual_id(event.get("pid")), "")
    if device_hint is None:
        device_hint = residual_device_hint(event, args)
    if device_hint or residual_device_process(process):
        return False
    cat = str(event.get("cat", "")).lower()
    return residual_host_category(cat, process)


def residual_anchor_candidates(tasks):
    full, base = {}, {}
    for task in tasks:
        kind = residual_kind(getattr(task, "op_type", "") + " " + task.name)
        duration = task.end_ns - task.start_ns
        if not kind or duration <= 0:
            continue
        key = kind, duration
        base.setdefault(key, []).append(task)
        ids = residual_clock_task_ids(task)
        if all(value is not None for value in ids):
            full.setdefault(key + ids, []).append(task)
    starts = sorted({matches[0].start_ns for groups in (full, base) for matches in groups.values() if len(matches) == 1})
    if len(starts) > RESIDUAL_ANCHOR_LIMIT:
        starts = [starts[i * (len(starts) - 1) // (RESIDUAL_ANCHOR_LIMIT - 1)] for i in range(RESIDUAL_ANCHOR_LIMIT)]
    allowed = set(starts)
    lookup = {}
    for label, groups in (("full", full), ("base", base)):
        for key, matches in groups.items():
            if len(matches) == 1 and matches[0].start_ns in allowed:
                lookup[label, key] = matches[0]
    return lookup


def residual_clock_task_ids(task):
    return tuple(a_id(getattr(task, field, None)) for field in ("stream_id", "task_id", "model_id"))


def residual_find_clock_anchor(lookup, kind, duration, args):
    """Use a duration-only key when the available native IDs agree."""
    ids = (a_id(args.get("physicstreamid", args.get("streamid"))), a_id(args.get("taskid")), a_id(args.get("modelid")))
    key = kind, duration
    task = lookup.get(("full", key + ids))
    if task is not None:
        return task, "full", ids
    task = lookup.get(("base", key))
    if task is not None and any(csv_id is not None and trace_id is not None and csv_id != trace_id
                                for csv_id, trace_id in zip(residual_clock_task_ids(task), ids)):
        return task, "id_conflict", ids
    return task, "base", ids


def residual_progress(progress, stage, count=None):
    if progress is not None:
        progress(stage if count is None else stage + f"：已扫描 {count:,} 个事件")


def residual_trace_scan(path, tasks, progress):
    lookup = residual_anchor_candidates(tasks)
    matches, processes, scan = {}, {}, {}
    counts = {"events": 0, "x_events": 0, "be_events_unsupported": 0, "invalid_timed_events": 0,
              "rejected_id_conflicts": 0}
    last = time.monotonic()
    for event in residual_iter_trace_events(path, stats=scan):
        counts["events"] += 1
        phase = event.get("ph")
        if phase == "M" and event.get("name") == "process_name" and event.get("pid") is not None:
            processes[residual_id(event.get("pid"))] = str(residual_args(event).get("name", ""))
        if phase in ("B", "E"):
            counts["be_events_unsupported"] += 1
        if phase == "X":
            counts["x_events"] += 1
            kind = residual_kind(event.get("name", ""))
            if kind:
                try:
                    duration, start = a_ns(event["dur"]), a_ns(event["ts"])
                except (ValueError, KeyError, ArithmeticError):
                    counts["invalid_timed_events"] += 1
                    continue
                args = residual_args(event)
                task, match_key, _ = residual_find_clock_anchor(lookup, kind, duration, args)
                if match_key == "id_conflict":
                    counts["rejected_id_conflicts"] += 1
                elif task is not None:
                    hits = matches.setdefault(task.start_ns, [])
                    if len(hits) < 9:
                        hits.append((task, start, residual_id(event.get("pid")), residual_device_hint(event, args)))
        now = time.monotonic()
        if counts["events"] % 50000 == 0 or now - last >= 5:
            residual_progress(progress, "trace元数据与设备时钟锚点", counts["events"])
            last = now
    offsets, anchors = [], []
    for source, hits in matches.items():
        selected = [hit for hit in hits if hit[3] or residual_device_process(processes.get(hit[2], ""))]
        if len(selected) != 1 or len(hits) >= 9:
            continue
        task, start, pid, _ = selected[0]
        offsets.append(source - start)
        anchors.append({"csv_row_index": getattr(task, "row_index", None),
                        "csv_start_ns": str(source), "trace_start_ns": str(start), "trace_pid": pid})
    result = {**scan, **counts, "process_names": processes, "anchor_count": len(offsets),
              "required_anchor_count": RESIDUAL_MIN_ANCHORS, "clock_tolerance_ns": RESIDUAL_CLOCK_TOLERANCE_NS,
              "supported_host_phase": "X; B/E durations are not reconstructed"}
    if len(offsets) < RESIDUAL_MIN_ANCHORS:
        return {**result, "status": "CLOCK_UNCONFIRMED", "reason": "fewer than three unique matching device-kernel anchors"}, None
    ordered = sorted(offsets)
    offset = (ordered[len(ordered) // 2] + ordered[(len(ordered) - 1) // 2]) // 2
    residual = max(abs(value - offset) for value in offsets)
    result.update(clock_offset_ns=str(offset), max_clock_residual_ns=residual, anchors=anchors[:8])
    if residual > RESIDUAL_CLOCK_TOLERANCE_NS:
        return {**result, "status": "CLOCK_MISMATCH", "reason": "device anchors do not support one constant trace-to-CSV offset"}, None
    return {**result, "status": "ALIGNED_X_EVENTS"}, offset


@lru_cache(maxsize=4096)
def residual_flags(name):
    return (bool(re.search(r"synchroni[sz]e|(?:stream|event).*wait|wait.*(?:stream|event)", name, re.I)),
            bool(re.search(r"memcpy|memset|copy_|aten::copy|HostToDevice|DeviceToHost", name, re.I)),
            bool(re.search(r"graph.*(?:execute|launch|replay)|(?:execute|launch|replay).*graph|aclmdl(?:RI)?Execute|rtModelExecute", name, re.I)))


def residual_cpu_origin(chain, point, end=None):
    """Choose a recorded submission scope, never an enclosing Python lifetime.

    Torch operator chains retain their historical outer-operator accounting.
    Explicit annotations without Python tracing retain the old outer scope too;
    with Python ancestors, only a unique specific annotation can be selected.
    Python call ranges remain diagnostic ancestors, not causal submission IDs.
    """
    def categories(row):
        return set(re.split(r"[,; ]+", str(row.get("category", "")).lower()))

    operators = [row for row in chain if "cpu_op" in categories(row)]
    annotations = [row for row in chain if "user_annotation" in categories(row)]
    python = any("python_function" in categories(row) for row in chain)
    candidates = operators or annotations
    if not candidates or any(a["end"] < b["end"] for a, b in zip(candidates, candidates[1:])):
        return None
    if not operators and python:
        candidates = [row for row in candidates
                      if not re.match(r"^ProfilerStep(?:#|$)", row["name"], re.I)
                      and not re.search(r"^U_HOST/.*\.(?:execute_model|capture_model|_dummy_run|profile_run)$", row["name"])]
        if not candidates:
            return None
        origin = candidates[-1]
    else:
        origin = candidates[0]
    if origin["start"] > point or origin["end"] <= point or end is not None and origin["end"] < end:
        return None
    return origin


def residual_source_rows(connection, tasks, stages, destination, progress):
    """Join explicit trace links on disk; interval indexes keep exact int64 ns.

    A device connection identifies a Node, its worker interval identifies the
    dequeue, and correlation identifies the enqueue. CPU nesting supplies only
    the recorded call chain. An async flow corroborates it, never overrides a
    conflicting queue chain. Duplicate IDs and missing graph starts stay visible.
    """
    connection.executescript("""
        CREATE INDEX source_conn ON source_events(kind,connection_id);
        CREATE INDEX source_corr ON source_events(kind,correlation_id);
        CREATE INDEX flow_end ON source_flows(ph,pid,tid,stamp);
        CREATE INDEX flow_key ON source_flows(flow_key,ph);
        CREATE INDEX device_row ON source_devices(row_index);
        CREATE TABLE resolved(row_index INTEGER PRIMARY KEY,cpu INTEGER,node INTEGER,enq INTEGER,deq INTEGER,
                              wait INTEGER,latency INTEGER,status TEXT);
    """)
    # Exact max-end queries keep broad Python scopes without rescanning all
    # earlier children for every task. Dequeue uses worker tid because CANN has
    # a synthetic process ID. Input ordering and containment predicates stay the
    # same as the original scan; this index never chooses a causal owner.
    intervals = {}
    for identity, kind, pid, tid, start, end in connection.execute(
            "SELECT event_index,kind,pid,tid,start,end FROM source_events WHERE kind IN ('cpu','dequeue') "
            "ORDER BY kind,pid,tid,start,end"):
        key = (kind, pid if kind == "cpu" else None, tid)
        vectors = intervals.setdefault(key, ([], [], [], []))
        vectors[0].append(start); vectors[1].append(end); vectors[3].append(identity)
    for key, vectors in intervals.items():
        ordered = sorted(zip(vectors[0], vectors[1], vectors[3]))
        compact = tuple(array('q') for _ in range(3))
        for start, end, identity in ordered:
            for vector, value in zip(compact, (start, end, identity)):
                vector.append(value)
        intervals[key] = (*compact, MaxEndIntervalIndex(compact[0], compact[1]))

    @lru_cache(maxsize=4096)
    def event(identity):
        row = connection.execute("SELECT event_index,kind,pid,tid,name,start,end,connection_id,correlation_id,category "
                                 "FROM source_events WHERE event_index=?", (identity,)).fetchone()
        return dict(zip(("id", "kind", "pid", "tid", "name", "start", "end", "conn", "corr", "category"), row))

    def containing(kind, pid, tid, start, end=None):
        vectors = intervals.get((kind, pid if kind == "cpu" else None, tid))
        if vectors is None:
            return []
        _, _, identities, index = vectors
        return [event(identities[i]) for i in index.containing(start, end)]

    def cpu_chain(pid, tid, point):
        return sorted(containing("cpu", pid, tid, point), key=lambda row: (row["start"], -row["end"], row["id"]))

    @lru_cache(maxsize=8192)
    def flow_starts(key):
        return connection.execute("SELECT pid,tid,stamp FROM source_flows WHERE flow_key=? AND ph='s'", (key,)).fetchall()

    @lru_cache(maxsize=8192)
    def flow_finishes(key):
        return connection.execute("SELECT count(*) FROM source_flows WHERE flow_key=? AND ph='f'", (key,)).fetchone()[0]

    wanted = {task.row_index: task for task in tasks}
    owners = collections.defaultdict(list)
    boundaries = {}
    for stage_id, stage in enumerate(stages):
        key = stage["round_id"], stage["window_key"]
        boundaries[key] = min(boundaries.get(key, residual_ns(stage["start_ns"])), residual_ns(stage["start_ns"]))
        for row_index in stage["_task_rows"]:
            owners[row_index].append(stage_id)
    status_counts = collections.Counter()
    with residual_csv(destination, RESIDUAL_SOURCE_FIELDS) as writer:
        for number, (row_index, task) in enumerate(sorted(wanted.items()), 1):
            record = dict.fromkeys(RESIDUAL_SOURCE_FIELDS)
            record.update(row_index=row_index, name=task.name, device_start_ns=str(task.start_ns),
                          device_end_ns=str(task.end_ns), status="UNLINKED")
            devices = connection.execute("SELECT pid,tid,start,end,connection_id FROM source_devices WHERE row_index=?",
                                         (row_index,)).fetchall()
            cpu, node, enq, deq, chain = None, None, None, None, []
            flows, reasons = [], []
            if len(devices) != 1:
                record.update(status="AMBIGUOUS" if devices else "NO_TRACE_DEVICE",
                              reason="multiple exact trace device matches" if devices else "no exact trace device match")
            else:
                pid, tid, start, end, conn = devices[0]
                record["connection_id"] = conn
                finishes = connection.execute("SELECT cat,flow_key FROM source_flows WHERE ph='f' AND pid=? AND tid=? AND stamp=?",
                                               (pid, tid, start)).fetchall()
                flows = list(dict.fromkeys(key for _, key in finishes))
                nodes = [event(row[0]) for row in connection.execute(
                    "SELECT event_index FROM source_events WHERE kind='node' AND connection_id=?", (conn,))] if conn is not None else []
                # Multiple candidates are accepted only if the explicit flow
                # source uniquely identifies one of their intervals.
                duplicate_nodes = len(nodes) > 1
                if duplicate_nodes:
                    starts = [point for cat, key in finishes if cat == "HostToDevice" for point in flow_starts(key)]
                    nodes = [candidate for candidate in nodes if any(candidate["pid"] == p and candidate["tid"] == t
                              and candidate["start"] <= stamp < candidate["end"] for p, t, stamp in starts)]
                ambiguous = duplicate_nodes and len(nodes) != 1
                if len(nodes) == 1:
                    node = nodes[0]
                    dequeues = containing("dequeue", None, node["tid"], node["start"], node["end"])
                    if len(dequeues) == 1:
                        deq = dequeues[0]
                        enqueues = [event(row[0]) for row in connection.execute(
                            "SELECT event_index FROM source_events WHERE kind='enqueue' AND correlation_id=?", (deq["corr"],))]
                        if len(enqueues) == 1:
                            enq = enqueues[0]
                        elif enqueues:
                            ambiguous = True
                            reasons.append("duplicate enqueue correlation_id")
                    elif dequeues:
                        ambiguous = True
                        reasons.append("multiple dequeue intervals contain Node")
                queue_chain = cpu_chain(enq["pid"], enq["tid"], enq["start"]) if enq else []
                chain = queue_chain
                queue_cpu = residual_cpu_origin(queue_chain, enq["start"], enq["end"]) if enq else None
                semantic_queue = any(set(re.split(r"[,; ]+", row["category"].lower())).intersection(
                                     ("cpu_op", "user_annotation")) for row in queue_chain)
                if semantic_queue and queue_cpu is None:
                    ambiguous = True
                    reasons.append("CPU submission scopes are not uniquely nested or do not contain the enqueue interval")
                if enq and deq:
                    queue_flows = connection.execute("SELECT flow_key FROM source_flows WHERE ph='f' AND cat='async_task_queue' "
                        "AND pid=? AND tid=? AND stamp>=? AND stamp<?", (deq["pid"], deq["tid"], deq["start"], deq["end"])).fetchall()
                    if queue_flows and not any(enq["pid"] == p and enq["tid"] == t and enq["start"] <= stamp < enq["end"]
                                               for (key,) in queue_flows for p, t, stamp in flow_starts(key)):
                        ambiguous = True
                        reasons.append("queue flow disagrees with correlation_id pair")
                candidates = []
                for cat, key in finishes:
                    if cat == "async_npu":
                        for p, t, stamp in flow_starts(key):
                            candidate = cpu_chain(p, t, stamp)
                            origin = residual_cpu_origin(candidate, stamp)
                            if origin:
                                candidates.append((candidate, origin))
                if queue_cpu:
                    matching = [candidate for candidate in candidates if candidate[1]["id"] == queue_cpu["id"]]
                    if candidates and not matching:
                        ambiguous = True
                        reasons.append("CPU flow disagrees with explicit queue source")
                    else:
                        chain, cpu = queue_chain, queue_cpu
                        if len({candidate[1]["id"] for candidate in candidates}) > 1:
                            reasons.append("reused async flow resolved by queue correlation")
                elif len({candidate[1]["id"] for candidate in candidates}) == 1:
                    chain, cpu = candidates[0]
                elif candidates:
                    ambiguous = True
                    reasons.append("multiple CPU flow origins without queue corroboration")
                if (node and node["start"] > start or cpu and cpu["start"] > start
                        or enq and deq and enq["start"] > deq["start"]):
                    ambiguous = True
                    reasons.append("source starts after its linked execution; causal order is inconsistent")
                if ambiguous:
                    record["status"] = "AMBIGUOUS"
                    reasons.append("source chain is not unique")
                    cpu, node, enq, deq, chain = None, None, None, None, []
                else:
                    graph = not node and any(cat == "HostToDevice" and not flow_starts(key) and flow_finishes(key) > 1
                                             for cat, key in finishes)
                    record["status"] = ("LINKED" if cpu and node else "CPU_ONLY" if cpu else "API_ONLY" if node else
                                        "GRAPH_SHARED_NO_ORIGIN" if graph else "UNLINKED")
                    if graph:
                        reasons.append("shared HostToDevice flow has no recorded start; graph Host time is not apportioned")
                    if not cpu:
                        reasons.append("no unique recorded CPU source")
                for prefix, value in (("cpu", cpu), ("node", node), ("enqueue", enq), ("dequeue", deq)):
                    if value:
                        record.update({prefix + "_event_index": value["id"], prefix + "_start_ns": str(value["start"]),
                                       prefix + "_end_ns": str(value["end"])})
                if cpu:
                    record.update(cpu_name=cpu["name"], cpu_category=cpu["category"],
                        cpu_leaf_event_index=chain[-1]["id"], cpu_leaf_name=chain[-1]["name"])
                if chain:
                    record["cpu_ancestors_json"] = json.dumps(
                        [{key: value[key] for key in ("id", "name", "start", "end", "category")} for value in chain],
                        ensure_ascii=False, separators=(",", ":"))
                if enq and deq:
                    record["correlation_id"] = enq["corr"]
                    if deq["start"] >= enq["end"]:
                        record["queue_wait_ns"] = deq["start"] - enq["end"]
                    else:
                        reasons.append("dequeue starts before enqueue interval ends; wait is unknown")
                if node and start >= node["start"]:
                    record["submit_to_device_ns"] = start - node["start"]
                origin = cpu or node
                if origin and owners[row_index]:
                    boundary = min(boundaries[(stages[i]["round_id"], stages[i]["window_key"])] for i in owners[row_index])
                    record["source_before_window_ns"] = max(0, boundary - origin["start"])
                record["reason"] = "; ".join(reasons) or None
            record["flow_ids_json"] = json.dumps(flows, ensure_ascii=False, separators=(",", ":"))
            writer.writerow(record)
            status_counts[record["status"]] += 1
            connection.execute("INSERT INTO resolved VALUES (?,?,?,?,?,?,?,?)", (row_index,
                cpu["id"] if cpu else None, node["id"] if node else None, enq["id"] if enq else None,
                deq["id"] if deq else None, record["queue_wait_ns"], record["submit_to_device_ns"], record["status"]))
            if number % 4000 == 0:
                residual_progress(progress, "回查设备任务的CPU、队列和CANN来源", number)

    def union_ms(identities):
        spans = [(event(identity)["start"], event(identity)["end"]) for identity in identities]
        return sum(b - a for a, b in a_union(spans)) / 1e6 if spans else None

    for stage in stages:
        rows = [connection.execute("SELECT cpu,node,enq,deq,wait,latency,status FROM resolved WHERE row_index=?", (identity,)).fetchone()
                for identity in stage["_task_rows"]]
        cpus, nodes = {row[0] for row in rows if row[0]}, {row[1] for row in rows if row[1]}
        queues = {(row[2], row[3]) for row in rows if row[2] and row[3] and row[4] is not None}
        latencies = [row[5] for row in rows if row[5] is not None]
        stage.update(source_device_tasks=len(rows), source_cpu_tasks=sum(row[0] is not None for row in rows),
            source_api_tasks=sum(row[1] is not None for row in rows), source_queue_tasks=sum(row[2] is not None and row[3] is not None for row in rows),
            source_graph_tasks=sum(row[6] == "GRAPH_SHARED_NO_ORIGIN" for row in rows),
            source_ambiguous_tasks=sum(row[6] == "AMBIGUOUS" for row in rows),
            source_status="COMPLETE" if rows and all(row[6] == "LINKED" for row in rows) else "PARTIAL" if cpus or nodes else "UNAVAILABLE",
            source_cpu_union_ms=union_ms(cpus), source_api_union_ms=union_ms(nodes),
            source_cpu_span_ms=(max(event(i)["end"] for i in cpus) - min(event(i)["start"] for i in cpus)) / 1e6 if cpus else None,
            source_queue_wait_union_ms=sum(b - a for a, b in a_union([(event(a)["end"], event(b)["start"]) for a, b in queues])) / 1e6 if queues else None,
            source_submit_to_device_ms=statistics.fmean(latencies) / 1e6 if latencies else None)
    return {"source_links_csv": str(destination), "source_status": "COMPLETE" if status_counts["LINKED"] == len(wanted) else
            "PARTIAL" if status_counts["LINKED"] or status_counts["CPU_ONLY"] or status_counts["API_ONLY"] else "UNAVAILABLE",
            "source_scope": RESIDUAL_SOURCE_SCOPE, "source_task_status_counts": dict(status_counts)}


def residual_host_rows(path, capture, windows, uncovered, trace, offset, destination, directory, progress, stages=()):
    starts, ends = [residual_ns(row["start_ns"]) for row in windows], [residual_ns(row["end_ns"]) for row in windows]
    counts = [{key: 0 for key in RESIDUAL_HOST_NUMBERS} for _ in windows]
    by_window = collections.defaultdict(list)
    device_pids = {row["trace_pid"] for row in trace.get("anchors", [])}
    dma_available = len(device_pids) == 1
    for row in list(windows) + list(stages):
        row.update(dict.fromkeys(RESIDUAL_DMA_NUMBERS, 0. if dma_available else None),
                   trace_dma_status="ALIGNED_SINGLE_DEVICE" if dma_available else "DEVICE_AMBIGUOUS")
    for row in stages:
        row.update(dict.fromkeys(RESIDUAL_HOST_NUMBERS, 0))
        by_window[(row["round_id"], row["window_key"])].append(
            (row, residual_ns(row["start_ns"]), residual_ns(row["end_ns"])))

    # Every gap list is already sorted and disjoint. Search only gaps touched
    # by this Host span instead of rescanning the entire window for each span.
    def gap_index(gaps):
        return gaps, [end for _, end in gaps]

    window_gaps = [gap_index(gaps) for gaps in uncovered]
    stage_gaps = {id(row): gap_index(row["_uncovered"]) for row in stages}

    def gap_overlap(left, right, indexed):
        gaps, ends = indexed
        first = bisect.bisect_right(ends, left)
        total = 0
        for index in range(first, len(gaps)):
            start, end = gaps[index]
            if start >= right:
                break
            total += min(right, end) - max(left, start)
        return total
    temporary = tempfile.NamedTemporaryFile(dir=directory, suffix=".sqlite", delete=False)
    database = Path(temporary.name)
    temporary.close()
    connection = sqlite3.connect(database)
    scan, last = {}, time.monotonic()
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("PRAGMA cache_size=-2048")
        connection.execute("CREATE TABLE clips (window INTEGER, start INTEGER, end INTEGER)")
        connection.execute("CREATE TABLE dma_clips (window INTEGER, start INTEGER, end INTEGER)")
        connection.execute("CREATE TABLE source_events(event_index INTEGER PRIMARY KEY,kind TEXT,pid TEXT,tid TEXT,name TEXT,"
                           "start INTEGER,end INTEGER,connection_id TEXT,correlation_id TEXT,category TEXT)")
        connection.execute("CREATE TABLE source_flows(cat TEXT,flow_key TEXT,ph TEXT,pid TEXT,tid TEXT,stamp INTEGER)")
        connection.execute("CREATE TABLE source_devices(row_index INTEGER,pid TEXT,tid TEXT,start INTEGER,end INTEGER,connection_id TEXT)")
        wanted_ids = {identity for row in stages for identity in row["_task_rows"]}
        wanted = collections.defaultdict(list)
        wanted_tasks = [task for task in capture["tasks"] if task.row_index in wanted_ids]
        for task in wanted_tasks:
            wanted[(task.name, task.start_ns, task.end_ns)].append(task)
        pending, source_events, source_flows, source_devices = [], [], [], []

        def persist_sources():
            for table, values, placeholders in (("source_events", source_events, "?,?,?,?,?,?,?,?,?,?"),
                    ("source_flows", source_flows, "?,?,?,?,?,?"), ("source_devices", source_devices, "?,?,?,?,?,?")):
                connection.executemany("INSERT INTO " + table + " VALUES (" + placeholders + ")", values)
                values.clear()

        with residual_csv(destination, RESIDUAL_HOST_FIELDS) as writer:
            for number, event in enumerate(residual_iter_trace_events(path, stats=scan), 1):
                now = time.monotonic()
                if number % 50000 == 0 or now - last >= 5:
                    residual_progress(progress, "trace主机事件与U窗口重叠", number)
                    last = now
                phase = event.get("ph")
                pid, tid = residual_id(event.get("pid")), residual_id(event.get("tid"))
                if phase in ("s", "f"):
                    try:
                        stamp = a_ns(event["ts"]) + offset
                    except (ValueError, KeyError, ArithmeticError):
                        continue
                    identity = event.get("id", event.get("id2"))
                    if identity is not None:
                        cat = str(event.get("cat", ""))
                        flow_key = json.dumps([cat, event.get("name"), event.get("scope"), identity],
                                              ensure_ascii=False, default=str, separators=(",", ":"))
                        source_flows.append((cat, flow_key, phase, pid, tid, stamp))
                    if len(source_flows) >= 1000:
                        persist_sources()
                    continue
                if phase != "X":
                    continue
                try:
                    raw, duration = a_ns(event["ts"]), a_ns(event["dur"])
                    if duration <= 0:
                        continue
                except (ValueError, KeyError, ArithmeticError):
                    continue
                left, right = raw + offset, raw + offset + duration
                args, name = residual_args(event), str(event.get("name", ""))
                device_hint = residual_device_hint(event, args)
                if device_hint or residual_device_process(trace["process_names"].get(pid, "")):
                    dma_type = re.sub(r"[^A-Z0-9]", "", str(args.get("tasktype", "")).upper())
                    if dma_available and pid in device_pids and ("DMA" in dma_type or name.upper().startswith("MEMCPY_ASYNC")):
                        first, final = bisect.bisect_right(ends, left), bisect.bisect_left(starts, right)
                        connection.executemany("INSERT INTO dma_clips VALUES (?,?,?)",
                            [(index, max(starts[index], left), min(ends[index], right)) for index in range(first, final)])
                    for task in wanted.get((name, left, right), []):
                        identifiers = ((getattr(task, "stream_id", None), args.get("physicstreamid", args.get("streamid"))),
                                       (getattr(task, "task_id", None), args.get("taskid")), (getattr(task, "model_id", None), args.get("modelid")))
                        if all(a is None or b is None or residual_id(a) == residual_id(b) for a, b in identifiers):
                            source_devices.append((task.row_index, pid, tid, left, right, residual_id(args.get("connectionid"))))
                    if len(source_devices) >= 1000:
                        persist_sources()
                    continue
                if not residual_host(event, trace["process_names"], args, device_hint):
                    continue
                category = str(event.get("cat", ""))
                kind = ("enqueue" if name.startswith("Enqueue@") else "dequeue" if name.startswith("Dequeue@") else
                        "node" if name.startswith("Node@") else "cpu" if set(re.split(r"[,; ]+", category.lower())).intersection(
                            ("cpu_op", "python_function", "user_annotation")) else None)
                if kind:
                    source_events.append((number, kind, pid, tid, name, left, right,
                                          residual_id(args.get("connectionid")), residual_id(args.get("correlationid")), category))
                if len(source_events) >= 1000:
                    persist_sources()
                first, final = bisect.bisect_right(ends, left), bisect.bisect_left(starts, right)
                for index in range(first, final):
                    a, b = max(starts[index], left), min(ends[index], right)
                    if b <= a:
                        continue
                    window, name = windows[index], str(event.get("name", ""))
                    sync, copy, graph = residual_flags(name)
                    targets = [counts[index]] + [row for row, start, end in by_window[(window["round_id"], window["window_key"])]
                        if start < b and end > a]
                    for target in targets:
                        target["host_event_count"] += 1
                        for key, value in (("host_sync_events", sync), ("host_copy_events", copy), ("host_graph_replay_events", graph)):
                            target[key] += int(value)
                    pending.append((index, a, b))
                    if len(pending) >= 1000:
                        connection.executemany("INSERT INTO clips VALUES (?,?,?)", pending)
                        pending.clear()
                    writer.writerow({"rank": capture.get("rank"), "round_id": window["round_id"], "window_key": window["window_key"],
                                     "trace_event_index": number, "name": name, "category": str(event.get("cat", "")),
                                     "process_name": trace["process_names"].get(residual_id(event.get("pid")), ""),
                                     "pid": event.get("pid"), "tid": event.get("tid"), "trace_start_ns": str(raw),
                                     "aligned_start_ns": str(left), "aligned_end_ns": str(right), "duration_ms": duration / 1e6,
                                     "clip_start_ns": str(a), "clip_end_ns": str(b), "clip_duration_ms": (b - a) / 1e6,
                                     "sync_visible": sync, "copy_visible": copy, "graph_replay_visible": graph,
                                     "args_json": json.dumps(event.get("args", {}), ensure_ascii=False, default=str, separators=(",", ":"))})
            if scan["sha256"] != trace["sha256"]:
                raise ValueError("trace changed between clock scan and host scan")
            persist_sources()
            connection.executemany("INSERT INTO clips VALUES (?,?,?)", pending)
            connection.commit()
            current, left, right = None, None, None

            def flush():
                if current is not None:
                    counts[current]["host_span_union_ms"] += (right - left) / 1e6
                    counts[current]["host_in_device_no_recorded_ms"] += gap_overlap(left, right, window_gaps[current]) / 1e6
                    window = windows[current]
                    for stage, start, end in by_window[(window["round_id"], window["window_key"])]:
                        a, b = max(left, start), min(right, end)
                        if b > a:
                            stage["host_span_union_ms"] += (b - a) / 1e6
                            stage["host_in_device_no_recorded_ms"] += gap_overlap(a, b, stage_gaps[id(stage)]) / 1e6

            for window, a, b in connection.execute("SELECT window,start,end FROM clips ORDER BY window,start,end"):
                if current != window or a > right:
                    flush()
                    current, left, right = window, a, b
                else:
                    right = max(right, b)
            flush()
            if dma_available:
                current, intervals = None, []

                def flush_dma():
                    if current is None:
                        return
                    union = a_union(intervals)
                    window = windows[current]
                    window["trace_dma_union_ms"] = sum(b - a for a, b in union) / 1e6
                    window["trace_dma_in_csv_uncovered_ms"] = sum(gap_overlap(a, b, window_gaps[current]) for a, b in union) / 1e6
                    for stage, start, end in by_window[(window["round_id"], window["window_key"])]:
                        clipped = [(max(start, a), min(end, b)) for a, b in union if a < end and b > start]
                        stage["trace_dma_union_ms"] = sum(b - a for a, b in clipped) / 1e6
                        stage["trace_dma_in_csv_uncovered_ms"] = sum(gap_overlap(a, b, stage_gaps[id(stage)]) for a, b in clipped) / 1e6

                for window_index, a, b in connection.execute("SELECT window,start,end FROM dma_clips ORDER BY window,start,end"):
                    if current != window_index:
                        flush_dma()
                        current, intervals = window_index, []
                    intervals.append((a, b))
                flush_dma()
                for row in list(windows) + list(stages):
                    row["uncovered_after_trace_dma_ms"] = max(0., row["no_recorded_ms"] - row["trace_dma_in_csv_uncovered_ms"])
        for window, values in zip(windows, counts):
            window.update(values)
        trace["host_window_event_records"] = sum(row["host_event_count"] for row in counts)
        trace["host_overlap_scope"] = "nonadditive host X-event wall spans; synchronization is not CPU busy time; overlap does not prove causality"
        try:
            return residual_source_rows(connection, wanted_tasks, stages, destination.with_name(
                destination.name.replace("-host-events.csv", "-source-links.csv")), progress)
        except (ValueError, ArithmeticError, sqlite3.Error) as error:
            # Causal source diagnostics must not erase independently valid
            # simultaneous Host coverage or the original device stage spans.
            for row in stages:
                row.update(dict.fromkeys(RESIDUAL_SOURCE_COUNTS[1:] + RESIDUAL_SOURCE_NUMBERS), source_status="UNAVAILABLE")
            return {"source_status": "UNAVAILABLE", "source_reason": str(error), "source_links_csv": None,
                    "source_scope": RESIDUAL_SOURCE_SCOPE}
    finally:
        connection.close()
        database.unlink(missing_ok=True)


RESIDUAL_STAGE_BASIS = ("同次设备锚点之间的连续时间跨度，包含段内任务间隔；"
    "按下一阶段首锚点划界，不以算子Duration求和，不等同Python模块调用耗时。"
    "缺失或歧义锚点保留整段未识别；子阶段已包含于父阶段。")


def diagnostic_metrics(tasks, left, right):
    """Clipped wall/busy clocks and locateable evidence; waits are not wall costs."""
    tasks = sorted((task for task in tasks if left < right and task.start_ns < right and task.end_ns > left),
                   key=lambda task: (task.start_ns, task.end_ns, task.row_index))
    clips = [(max(left, task.start_ns), min(right, task.end_ns)) for task in tasks]
    union = a_union(clips)
    busy = sum(b - a for a, b in union)
    gaps = residual_complement(left, right, union)
    groups = collections.defaultdict(list)
    for task, (a, b) in zip(tasks, clips):
        groups[(task.name, getattr(task, "op_type", ""), getattr(task, "stream_id", None))].append((task, b - a))

    def evidence(task):
        return {key: getattr(task, key, None) for key in
                ("row_index", "name", "task_type", "stream_id", "input_shapes", "output_shapes")} | {
                    "start_ns": str(task.start_ns), "end_ns": str(task.end_ns),
                    "duration_ms": (task.end_ns - task.start_ns) / 1e6}

    top = []
    for (name, op_type, stream), values in groups.items():
        top.append({"name": name, "op_type": op_type, "stream_id": stream, "calls": len(values),
                    "kernel_sum_ms": sum(duration for _, duration in values) / 1e6,
                    "wait_sum_ms": sum(task.wait_ns for task, _ in values) / 1e6
                        if all(getattr(task, "wait_available", True) for task, _ in values) else None,
                    "example": evidence(values[0][0])})
    top.sort(key=lambda row: (-row["kernel_sum_ms"], row["name"]))
    gap_rows = []
    for a, b in sorted(gaps, key=lambda pair: (-(pair[1] - pair[0]), pair[0]))[:5]:
        previous = max((task for task in tasks if task.end_ns <= a),
                       key=lambda task: task.end_ns, default=None)
        following = min((task for task in tasks if task.start_ns >= b),
                        key=lambda task: task.start_ns, default=None)
        gap_rows.append({"start_ns": str(a), "end_ns": str(b), "duration_ms": (b - a) / 1e6,
                         "previous": evidence(previous) if previous else None,
                         "following": evidence(following) if following else None})
    kernel_sum = sum(b - a for a, b in clips) / 1e6
    wait_sum = sum(task.wait_ns for task in tasks) / 1e6 if all(getattr(task, "wait_available", True) for task in tasks) else None
    return {"recorded_busy_ms": busy / 1e6, "no_recorded_ms": (right - left - busy) / 1e6,
            "kernel_sum_ms": kernel_sum, "task_count": len(tasks), "task_wait_sum_ms": wait_sum,
            "total_cost_ms": kernel_sum + wait_sum if wait_sum is not None else None,
            "wait_scope": "source Wait values of overlapping tasks; nonadditive, may precede this interval; not idle or CPU time",
            "small_task_count": sum(task.end_ns - task.start_ns <= 10000 for task in tasks),
            "small_kernel_sum_ms": sum(b - a for task, (a, b) in zip(tasks, clips)
                                       if task.end_ns - task.start_ns <= 10000) / 1e6,
            "largest_gap_ms": max((b - a for a, b in gaps), default=0) / 1e6,
            "top_kernels": top[:5], "top_gaps": gap_rows}


RESIDUAL_FOCUS_SCOPE = (
    "源采样同rank逐保留step的父段内设备时间覆盖；所有单算子、具名并发组合和无设备记录间隙互斥闭合父段。"
    "step_index为保留样本顺序，round_id保留原HC周期标识；未获得调度器业务step编号。"
    "均值以全部保留step为分母：某组件在已识别step未出现计0；父段缺失保持未知，不按0补齐。"
    "source_function_mapping仅为固定版本源码入口的静态对应，不是实测Python函数耗时；"
    "同名metadata可来自不同KV组/层/窗口，不由出现顺序猜测具体builder。"
    "无设备记录不等于CPU忙时或设备空闲；原15父阶段、level1及周期/TPOT/吞吐保持原口径。")


def residual_focus_source_mapping(task):
    """Auditable static kernel-to-entry references, never inferred CPU timings."""
    ascend = "vllm-ascend@66b5a5eaca3dbf97aa4022e0d6170ba7ba53dc9f"
    upstream = "vllm@6e448d0ea9bf3d88d898b65449ca6dc2aec170ac (peer source reference)"

    def entry(path, function, line, basis, evidence, **extra):
        return {"path": path, "function": function, "line": line,
                "version_basis": basis, "evidence": evidence,
                "measurement_scope": "static source_function_mapping; runtime entry and Python duration unverified", **extra}

    input_path = "vllm/v1/worker/gpu/input_batch.py"
    known = {
        "_expand_idx_mapping_kernel": ("展开请求与token映射", [entry(input_path, "expand_idx_mapping", 634, upstream,
            "exact Triton kernel launch in wrapper; Ascend GPUModelRunner.prepare_inputs calls wrapper")]),
        "_prepare_pos_seq_lens_kernel": ("准备位置与序列长度", [entry(input_path, "prepare_pos_seq_lens", 304, upstream,
            "exact Triton kernel launch in wrapper; Ascend GPUModelRunner.prepare_inputs calls wrapper")]),
        "_combine_sampled_and_draft_tokens_kernel": ("拼接采样与草稿token", [entry(input_path,
            "combine_sampled_and_draft_tokens", 386, upstream,
            "exact Triton kernel launch; writes input_ids and logits_indices")]),
        "_apply_write_kernel": ("应用暂存的状态/块表写入", [
            entry("vllm/v1/worker/gpu/buffer_utils.py", "StagedWriteTensor.apply_write", 174, upstream,
                  "same kernel used for staged tensor writes; tensor ownership cannot be inferred from kernel name"),
            entry("vllm/v1/worker/gpu/buffer_utils.py", "FusedStagedWriter.apply", 225, upstream,
                  "multi-group staged writes also launch this kernel; not necessarily KV payload copying")]),
        "_gather_block_tables_kernel": ("聚合本批请求KV块表", [entry("vllm/v1/worker/gpu/block_table.py",
            "BlockTables.gather_block_tables", 134, upstream, "exact kernel launch with per-group and padded request grid")]),
        "_compute_slot_mappings_kernel": ("计算token到KV槽位映射", [entry("vllm_ascend/worker/v2/block_table.py",
            "AscendBlockTables.compute_slot_mappings", 82, ascend, "Ascend override launches same-named Triton slot kernel")]),
        "_zero_kv_blocks_kernel": ("KV块清零", [
            entry("vllm_ascend/worker/utils.py", "AscendKVBlockZeroer.zero_block_ids", 350, ascend,
                  "Ascend zeroer launches same-named kernel; v2 AscendV2KVBlockZeroer delegates by cache kind"),
            entry("vllm/v1/worker/utils.py", "KVBlockZeroer.zero_block_ids", 192, upstream,
                  "upstream zeroer can also launch this name; exact implementation needs runtime trace/source check")]),
    }
    if task.name in known:
        label, entries = known[task.name]
        return label, "STATIC_KERNEL_NAME_MATCH", entries
    name = str(getattr(task, "op_type", "")) + " " + task.name
    if re.search(r"QuantLightningIndexer(?:V\d+)?Metadata", name, re.I):
        return "Indexer执行计划metadata", "STATIC_KERNEL_FAMILY_MATCH", [entry(
            "vllm_ascend/attention/dsa_v1.py", "AscendDSAMetadataBuilder._build_qli_metadata", 1012, ascend,
            "native metadata op is called by this helper; layer/cache-group identity is not present in kernel name",
            call_chain=["worker/v2/attn_utils.py:build_attn_metadata", "AscendDSAMetadataBuilder.build",
                        "AscendDSAMetadataBuilder.build_req_metadata", "AscendDSAMetadataBuilder._build_qli_metadata"])]
    if re.search(r"SparseAttnSharedkvMetadata|MixedQuantSparseFlashMlaMetadata", name, re.I):
        return "Attention执行计划metadata", "STATIC_KERNEL_FAMILY_MATCH", [entry(
            "vllm_ascend/attention/dsa_v1.py", "AscendDSAMetadataBuilder._build_sas_metadata", 944, ascend,
            "KV plan supplies sparse-attention metadata op; same family serves different ratios, cache groups and windows",
            call_chain=["worker/v2/attn_utils.py:build_attn_metadata", "AscendDSAMetadataBuilder.build",
                        "AscendDSAMetadataBuilder.build_req_metadata", "AscendDSAMetadataBuilder._build_sas_metadata"])]
    # Generic Cast/Copy/Gather/Mul/Div names occur in many functions.  Their
    # position between metadata calls is not a unique Python attribution.
    return str(getattr(task, "op_type", "") or task.name), "UNMAPPED", []


def residual_focus_partition(parent, tasks, operators=None):
    """Sweep half-open device intervals into an exact, all-stream wall partition.

    Returns compact components plus locateable per-segment CSV evidence. A
    kernel crossing the parent boundary is clipped; same-name concurrent calls
    retain multiplicity. No anchor or optional kernel is required.
    """
    operators = operators if operators is not None else {}
    left, right = int(parent["start_ns"]), int(parent["end_ns"])
    if right <= left:
        raise ValueError("focus parent must have a positive interval")
    events, task_ids = collections.defaultdict(list), {}
    for number, task in enumerate(sorted((task for task in tasks if task.start_ns < right
            and task.end_ns > left and task.end_ns > task.start_ns),
            key=lambda task: (task.start_ns, task.end_ns, task.row_index))):
        signature = tuple(str(getattr(task, field, "") or "") for field in
                          ("name", "op_type", "stream_id", "input_shapes", "output_shapes", "task_type"))
        operator_id = "op_" + hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode()).hexdigest()[:16]
        if operator_id not in operators:
            label, mapping_status, mapping = residual_focus_source_mapping(task)
            operators[operator_id] = dict(zip(("name", "op_type", "stream_id", "input_shapes", "output_shapes", "task_type"), signature))
            operators[operator_id].update(label=label, mapping_status=mapping_status,
                source_function_mapping=mapping, example_row_indices=[])
        examples = operators[operator_id]["example_row_indices"]
        if task.row_index not in examples and len(examples) < 3:
            examples.append(task.row_index)
        task_ids[number] = (task, operator_id)
        events[max(left, task.start_ns)].append((1, number))
        events[min(right, task.end_ns)].append((-1, number))
    events[left]
    events[right]
    active, components, segments, cursor = {}, {}, [], left
    for point in sorted(events):
        if point > cursor:
            counts = collections.Counter(operator_id for _, operator_id in active.values())
            signature = tuple(sorted(counts.items()))
            previous = [task_ids[number] for direction, number in events[cursor] if direction < 0] if not active else []
            following = [task_ids[number] for direction, number in events[point] if direction > 0] if not active else []
            previous_ids = sorted({operator_id for _, operator_id in previous})
            following_ids = sorted({operator_id for _, operator_id in following})
            # Distinguish where each unrecorded gap sits. Combining every gap
            # into a single bucket hides the actionable handoff that grew.
            identity = ("active", signature) if active else ("gap", previous_ids, following_ids)
            component_key = "coverage_" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]
            if component_key not in components:
                kind = "no_device_record" if not active else "single_operator" if len(active) == 1 else "concurrent_operators"
                labels = [operators[key]["label"] + (" ×" + str(count) if count > 1 else "") for key, count in signature]
                gap_label = ((" + ".join(operators[key]["label"] for key in previous_ids) or "父段开始")
                             + " → " + (" + ".join(operators[key]["label"] for key in following_ids) or "父段结束")
                             + "之间无设备记录（来源未知）")
                mappings = []
                for key, _ in signature:
                    for mapping in operators[key]["source_function_mapping"]:
                        if mapping not in mappings:
                            mappings.append(mapping)
                components[component_key] = {"component_key": component_key,
                    "label": gap_label if not active else " + ".join(labels)
                        + ("（并发）" if len(active) > 1 else ""),
                    "kind": kind, "operator_ids": [key for key, _ in signature],
                    "operator_multiplicity": dict(signature), "source_function_mapping": mappings,
                    "previous_operator_ids": previous_ids, "following_operator_ids": following_ids,
                    "mapping_status": "UNMAPPED" if not active or any(operators[key]["mapping_status"] == "UNMAPPED"
                        for key in counts) else "STATIC_SOURCE_MAPPING", "duration_ns": 0, "segment_count": 0}
            component = components[component_key]
            component["duration_ns"] += point - cursor
            component["segment_count"] += 1
            segments.append({"component_key": component_key, "kind": component["kind"], "label": component["label"],
                "start_ns": str(cursor), "end_ns": str(point), "duration_ns": point - cursor,
                "duration_ms": (point - cursor) / 1e6,
                "row_indices": sorted({row for task, _ in active.values()
                    for row in (getattr(task, "row_indices", None) or [task.row_index])}),
                "previous_row_indices": sorted({row for task, _ in previous
                    for row in (getattr(task, "row_indices", None) or [task.row_index])}),
                "following_row_indices": sorted({row for task, _ in following
                    for row in (getattr(task, "row_indices", None) or [task.row_index])}),
                "operator_ids": component["operator_ids"]})
        # End events precede start events at the same timestamp. All events are
        # applied before measuring the next nonempty interval.
        for direction, number in sorted(events[point]):
            if direction < 0:
                active.pop(number, None)
            else:
                active[number] = task_ids[number]
        cursor = point
    if sum(row["duration_ns"] for row in segments) != right - left:
        raise ValueError("focus coverage does not close to parent")
    return {"components": list(components.values()), "segments": segments,
            "closure_error_ns": sum(row["duration_ns"] for row in segments) - (right - left)}


def residual_focus_diagnostics(stages, windows, index, rank, directory, prefix):
    """Preserve source-rank per-step changes and an additive fine breakdown."""
    tail_windows = [window for window in windows if window["window_key"] == "draft_to_nextmain"]
    operators, stage_reports, step_export = {}, [], []
    segment_path = Path(directory) / (prefix + "-focus-segments.csv")
    step_path = Path(directory) / (prefix + "-focus-steps.csv")
    segment_fields = ("rank", "step_index", "round_id", "stage_key", "component_key", "kind", "label",
                      "start_ns", "end_ns", "duration_ns", "duration_ms", "row_indices", "operator_ids",
                      "previous_row_indices", "following_row_indices")
    with residual_csv(segment_path, segment_fields) as writer:
        for stage_key, label in (("main_inputs", "下一主模型KV与输入准备"),
                                 ("main_metadata", "下一主metadata及输入映射准备")):
            parents = [row for row in stages if row.get("level") == 0 and row["stage_key"] == stage_key]
            by_round = collections.defaultdict(list)
            for parent in parents:
                by_round[parent.get("round_id")].append(parent)
            samples, component_catalog, component_values = [], {}, collections.defaultdict(dict)
            for step_number, window in enumerate(tail_windows, 1):
                # Timestamp containment disambiguates repeated or missing IDs.
                candidates = [row for row in by_round[window.get("round_id")] if
                    int(window["start_ns"]) <= int(row["start_ns"]) < int(row["end_ns"]) <= int(window["end_ns"])]
                parent = candidates[0] if len(candidates) == 1 and candidates[0]["status"] == "MATCHED" else None
                reason = None
                if not candidates:
                    reason = "missing " + stage_key + " parent interval in retained step"
                    if window.get("stage_reason"):
                        reason += "; window: " + str(window["stage_reason"])
                elif len(candidates) > 1:
                    reason = "ambiguous " + stage_key + " parent intervals: observed " + str(len(candidates))
                elif parent is None:
                    reason = "parent status=" + str(candidates[0].get("status")) + "; " + str(
                        candidates[0].get("reason") or "no parser reason provided")
                sample = {"step_index": step_number, "round_id": window.get("round_id"),
                          "status": "MATCHED" if parent else "UNAVAILABLE", "reason": reason,
                          "start_ns": None, "end_ns": None,
                          "duration_ms": None, "recorded_busy_ms": None, "no_recorded_ms": None,
                          "kernel_sum_ms": None, "task_count": None, "component_durations_ms": {}}
                if parent is not None:
                    left, right = int(parent["start_ns"]), int(parent["end_ns"])
                    tasks = index.overlapping(left, right)
                    partition = residual_focus_partition(parent, tasks, operators)
                    sample.update({field: parent.get(field) for field in
                        ("start_ns", "end_ns", "duration_ms", "recorded_busy_ms", "no_recorded_ms", "kernel_sum_ms", "task_count")})
                    sample["closure_error_ns"] = partition["closure_error_ns"]
                    for component in partition["components"]:
                        key = component["component_key"]
                        component_catalog[key] = component
                        component_values[key][step_number] = component["duration_ns"] / 1e6
                        sample["component_durations_ms"][key] = component["duration_ns"] / 1e6
                    for segment in partition["segments"]:
                        writer.writerow({"rank": rank, "step_index": step_number, "round_id": window.get("round_id"),
                            "stage_key": stage_key, **{key: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                                if isinstance(value, (dict, list)) else value for key, value in segment.items()}})
                samples.append(sample)
                step_export.append({"rank": rank, "stage_key": stage_key, **sample})
            complete = bool(samples) and all(sample["status"] == "MATCHED" for sample in samples)
            summary = []
            parent_total = sum(sample["duration_ms"] for sample in samples if sample["duration_ms"] is not None)
            for key, component in component_catalog.items():
                values = [component_values[key].get(sample["step_index"], 0.) for sample in samples
                          if sample["status"] == "MATCHED"]
                summary.append({field: value for field, value in component.items() if field not in ("duration_ns", "segment_count")} | {
                    "rounds": len(samples), "observed_steps": len(component_values[key]),
                    "duration_ms_mean": statistics.fmean(values) if complete else None,
                    "duration_ms_p50": statistics.median(values) if complete else None,
                    "duration_ms_p90": quantile(values, .9) if complete else None,
                    "duration_ms_max": max(values) if complete else None,
                    "share_of_parent": sum(values) / parent_total if complete and parent_total else None})
            summary.sort(key=lambda row: (-(row["duration_ms_mean"] or 0.), row["label"], row["component_key"]))
            stage_report = {"stage_key": stage_key, "label": label, "rounds": len(samples),
                "observed_steps": sum(sample["status"] == "MATCHED" for sample in samples),
                "status": "MATCHED" if complete else "PARTIAL" if any(sample["status"] == "MATCHED" for sample in samples) else "UNAVAILABLE",
                "per_step": samples, "summary": summary,
                "duration_ms_p50": statistics.median(sample["duration_ms"] for sample in samples) if complete else None,
                "duration_ms_p90": quantile([sample["duration_ms"] for sample in samples], .9) if complete else None,
                "duration_ms_max": max(sample["duration_ms"] for sample in samples) if complete else None}
            for field in ("duration_ms", "recorded_busy_ms", "no_recorded_ms"):
                values = [sample[field] for sample in samples]
                stage_report[field + "_mean"] = statistics.fmean(values) if complete and all(value is not None for value in values) else None
            stage_reports.append(stage_report)
    write_csv(step_path, step_export)
    return {"version": "1", "rank": rank, "scope": RESIDUAL_FOCUS_SCOPE,
            "status": "MATCHED" if stage_reports and all(stage["status"] == "MATCHED" for stage in stage_reports) else "PARTIAL",
            "stages": stage_reports, "operators": operators, "segments_csv": str(segment_path), "steps_csv": str(step_path)}


def residual_focus_substages(parents, tasks):
    """Refine observed input and metadata paths; never invent missing anchors."""
    result = []
    input_names = (("zero_kv", "KV块清零", "_zero_kv_blocks_kernel"),
                   ("apply_write", "应用待写入KV", "_apply_write_kernel"),
                   ("expand_mapping", "展开请求与token映射", "_expand_idx_mapping_kernel"),
                   ("positions", "准备位置与序列长度", "_prepare_pos_seq_lens_kernel"),
                   ("tokens", "拼接采样与草稿token", "_combine_sampled_and_draft_tokens_kernel"),
                   ("block_tables", "聚合KV块表", "_gather_block_tables_kernel"),
                   ("slot_mapping", "计算KV slot映射", "_compute_slot_mappings_kernel"))
    metadata_pattern = re.compile(r"SparseAttnSharedkvMetadata|MixedQuantSparseFlashMlaMetadata|QuantLightningIndexer(?:V\d+)?Metadata", re.I)
    for parent in parents:
        key = parent["stage_key"]
        if key not in ("main_inputs", "main_metadata", "draft_metadata"):
            continue
        left, right = int(parent["start_ns"]), int(parent["end_ns"])
        inside = sorted((task for task in tasks if left <= task.start_ns < right and task.end_ns > task.start_ns),
                        key=lambda task: (task.start_ns, task.end_ns, task.row_index))

        def child(suffix, label, order, a, b, first=None, following=None, status="MATCHED", reason=None):
            return {**parent, "stage_key": key + "_" + suffix, "label": label, "level": 1,
                    "parent_stage_key": key, "stage_order": parent["stage_order"] * 1000 + order,
                    "start_ns": str(a), "end_ns": str(b), "duration_ns": b - a, "duration_ms": (b - a) / 1e6,
                    "status": status, "reason": reason,
                    "start_anchor": {"name": first.name, "row_index": first.row_index, "timestamp_ns": str(a)} if first else parent["start_anchor"],
                    "end_anchor": {"name": following.name, "row_index": following.row_index, "timestamp_ns": str(b)} if following else parent["end_anchor"],
                    "boundary_basis": (first.name + (".end" if a == first.end_ns else ".start") if first else "父阶段.start")
                        + " → " + (following.name + (".end" if b == following.end_ns else ".start") if following else "父阶段.end")
                        + "；子区间已含在父阶段中"}

        try:
            rows = []
            if key == "main_inputs":
                anchors = []
                for number, (suffix, label, name) in enumerate(input_names):
                    found = [task for task in inside if task.name == name]
                    if (number >= 2 and len(found) != 1) or (number == 1 and len(found) > 1):
                        raise ValueError("missing or ambiguous next-main input anchor " + name)
                    if found:
                        if any(task.end_ns > right for task in found):
                            raise ValueError("input anchor exceeds its parent interval: " + name)
                        anchors.append((suffix, label, found))
                if not anchors or anchors[0][2][0].start_ns != left or any(
                        max(task.end_ns for task in a[2]) > b[2][0].start_ns for a, b in zip(anchors, anchors[1:])):
                    raise ValueError("input substage anchors are overlapping or reversed")
                for number, (suffix, label, found) in enumerate(anchors):
                    following = anchors[number + 1][2][0] if number + 1 < len(anchors) else None
                    rows.append(child(suffix, label, number, found[0].start_ns,
                                      following.start_ns if following else right, found[0], following))
            else:
                anchors = [task for task in inside if metadata_pattern.search(str(getattr(task, "op_type", "")) + " " + task.name)]
                if not anchors or any(task.end_ns > right for task in anchors) or any(
                        a.end_ns > b.start_ns for a, b in zip(anchors, anchors[1:])):
                    raise ValueError("missing, overlapping or out-of-bounds metadata execution anchors")
                rows.append(child("mapping_0", "首个metadata前的映射与准备", 0, left, anchors[0].start_ns,
                                  following=anchors[0]))
                for number, task in enumerate(anchors, 1):
                    label = "Indexer metadata本体" if "indexer" in (str(getattr(task, "op_type", "")) + " " + task.name).lower() else "Attention metadata本体"
                    rows.append(child("op_" + str(number), label + " #" + str(number), number * 2 - 1,
                                      task.start_ns, task.end_ns, task, task))
                    following = anchors[number] if number < len(anchors) else None
                    rows.append(child("mapping_" + str(number), "metadata后的映射与准备 #" + str(number), number * 2,
                                      task.end_ns, following.start_ns if following else right, task, following))
            if sum(row["duration_ns"] for row in rows) != right - left or any(
                    row["duration_ns"] < 0 for row in rows):
                raise ValueError("substage partition does not close to its parent")
            result.extend(row for row in rows if row["duration_ns"] > 0)
        except ValueError as error:
            result.append(child("unresolved", parent["label"] + "（细分未识别）", 0, left, right,
                                status="UNRESOLVED", reason=str(error)))
    return result


def residual_stage_plan(window, tasks, case=None):
    """Resolve ordered execution phases from names, shapes and dependency order.

    Supported anchors describe the observed MRV2 DFlash/DSpark path. A different
    path stays explicitly unresolved rather than inheriting labels by position.
    """
    case = case or {}
    left, right = residual_ns(window["start_ns"]), residual_ns(window["end_ns"])
    tasks = sorted((task for task in tasks if task.start_ns < right and task.end_ns > left
                    and task.end_ns > task.start_ns), key=lambda task: (task.start_ns, task.end_ns, task.row_index))

    def named(pattern):
        matcher = re.compile(pattern, re.I)
        return [task for task in tasks if matcher.search(task.name)]

    def one(values, label):
        if len(values) != 1:
            raise ValueError(label + ": expected one anchor, observed " + str(len(values)))
        return values[0]

    def dims(task, field="input_shapes"):
        return [shape for shape in a_dims(str(getattr(task, field, ""))) if shape]

    def dtypes(task, field="input_dtypes"):
        return [re.sub(r"[^A-Z0-9]", "", value.upper())
                for value in str(getattr(task, field, "")).split(";")]

    def integer64(value):
        return value in ("INT64", "DTINT64", "TORCHINT64")

    def norm_tasks():
        # Both native CANN names and explicit exported operator types occur.
        # FusedRmsNorm/MhcRmsNorm already contain RmsNorm; underscore spelling
        # is an additional known RMSNorm name, not a generic "norm" fallback.
        pattern = re.compile(r"Rms_?Norm", re.I)
        return [task for task in tasks if pattern.search(task.name) or pattern.search(task.op_type)]

    def norm_links(matrix):
        """Exact direct shape, or one explicit row-selection shape chain.

        Main forward can normalize all/padded tokens before the runner selects
        logits_indices and calls LMHead.  A shared hidden width alone cannot
        identify that path: require the selector's actual input AND output.
        """
        activation = dims(matrix)[0]
        candidates = norm_tasks()
        direct = [task for task in candidates if task.end_ns <= matrix.start_ns
                  and dims(task) and dims(task)[0] == activation]
        if direct:
            return direct, []
        links = []
        for norm in candidates:
            inputs, outputs = dims(norm), dims(norm, "output_shapes")
            if not (left <= norm.start_ns < norm.end_ns <= matrix.start_ns
                    and inputs and outputs and len(inputs[0]) == len(activation) == 2
                    and outputs[0] == inputs[0] and inputs[0][1] == activation[1]
                    and inputs[0][0] > activation[0] > 0 and activation[1] > 0):
                continue
            for select in tasks:
                family = re.sub(r"[^a-z0-9]", "", select.op_type.lower())
                # IndexCheck only checks indices and has no selected payload.
                # Embedding/Gather is a separate semantic anchor, never a
                # fallback for an unidentified hidden-state selection.
                if (family not in ("index", "gather", "gatherv2")
                        or "embedding" in select.name.lower()
                        or "indexcheck" in select.name.lower()
                        or not norm.end_ns <= select.start_ns < select.end_ns <= matrix.start_ns):
                    continue
                raw_inputs = a_dims(str(getattr(select, "input_shapes", "")))
                indexed = [(number, shape) for number, shape in enumerate(raw_inputs) if shape]
                outputs = dims(select, "output_shapes")
                if not indexed or indexed[0][0] != 0 or indexed[0][1] != inputs[0] or outputs != [activation]:
                    continue
                extra = [shape for _, shape in indexed[1:]]
                rows = [activation[0]]
                if family == "index":
                    # Native Index can expose two small integer metadata
                    # inputs before the index vector (observed 1;rank;M).
                    # Their values are not available in CSV; do not interpret
                    # them as an axis or invent arbitrary multi-input chains.
                    signature = extra == [rows] or extra == [[1], [2], rows]
                else:
                    signature = extra == [rows] or extra == [rows, [1]]
                if not signature:
                    continue
                types = dtypes(select)
                if any(number < len(types) and types[number]
                       and not (integer64(types[number]) or types[number] in ("INT32", "DTINT32", "TORCHINT32"))
                       for number, _ in indexed[1:]):
                    continue
                links.append((norm, select))
        return [], links

    def norm_failure(matrix, links):
        def brief(shapes):
            return "[" + ";".join(",".join(map(str, shape[:4])) + (",..." if len(shape) > 4 else "")
                                   for shape in shapes[:2]) + (";..." if len(shapes) > 2 else "") + "]"
        visible = norm_tasks()
        sample = "; ".join(task.name[:80] + " in=" + brief(dims(task))
                           + " out=" + brief(dims(task, "output_shapes")) for task in visible[-4:]) or "none"
        return ("ambiguous final Norm row-selection chain" if len(links) > 1 else
                "missing final hidden-width Norm before vocabulary projection") + (
                    "; projection activation=" + brief(dims(matrix)[:1])
                    + "; visible Norm candidates=" + str(len(visible)) + " {" + sample + "}"
                    + "; proven row-selection chains=" + str(len(links)))

    def after(task):
        number = tasks.index(task) + 1
        if number == len(tasks):
            raise ValueError("missing task after anchor " + task.name)
        return tasks[number]

    def anchor(task, stamp, boundary):
        return ({"row_index": task.row_index, "name": task.name, "timestamp_ns": str(stamp)} if task else
                {"name": boundary, "timestamp_ns": str(stamp)})

    def record(key, label, order, start, end, first, following, *, level=0, parent=None, status="MATCHED", reason=None):
        return {"round_id": window["round_id"], "window_key": window["window_key"],
                "stage_key": key, "stage_order": order, "label": label, "level": level,
                "parent_stage_key": parent, "start_ns": str(start), "end_ns": str(end),
                "duration_ns": end - start, "duration_ms": (end - start) / 1e6, "status": status,
                "reason": reason, "start_anchor": anchor(first, start, "previous HCPost.end"),
                "end_anchor": anchor(following, end, "next HCPre.start"),
                "boundary_basis": (first.name + ".start" if first else "上一层链末HCPost.end") + " → "
                    + (following.name + ".start" if following else "下一层链首HCPre.start")
                    + "；连续跨度，含段内间隔"}

    try:
        embedding_gather = re.compile(r"aclnnEmbedding.*Gather", re.I)
        embeds = [task for task in tasks if embedding_gather.search(task.name)
                  or task.op_type.casefold() == "embedding"]
        if not embeds:
            raise ValueError("missing model Embedding/Gather anchor")
        embed = embeds[-1]
        table = dims(embed)[0]
        if len(table) != 2:
            raise ValueError("model Embedding table must identify vocabulary and hidden dimensions")
        vocab, hidden = table
        # A draft head can use a smaller vocabulary than the next main model's
        # embedding. Limit the head search to before sampling, then verify the
        # activation/weight/output relation instead of equating those vocabularies.
        if window["window_key"] == "main_to_draft":
            head_limit = one(named(r"^_compute_local_logits_stats_kernel$"), "logits statistics").start_ns
        else:
            earlier_embeds = [task for task in embeds if task is not embed]
            if not earlier_embeds:
                raise ValueError("missing Markov embedding anchors before next-main embedding")
            head_limit = earlier_embeds[0].start_ns
        if window["window_key"] == "main_to_draft":
            projections = [task for task in tasks if task.end_ns <= head_limit
                           and "matmul" in (task.op_type + task.name).lower()
                           and len(dims(task)) >= 2 and dims(task)[1] == [vocab, hidden]
                           and len(dims(task)[0]) == 2 and dims(task)[0][-1] == hidden
                           and dims(task, "output_shapes") == [[dims(task)[0][0], vocab]]]
        else:
            projections = [task for task in tasks if task.end_ns <= head_limit
                           and "matmul" in (task.op_type + task.name).lower()
                           and len(dims(task)) >= 2
                           and len(dims(task)[0]) == len(dims(task)[1]) == 2
                           and all(value > 0 for shape in dims(task)[:2] for value in shape)
                           and dims(task)[0][1] == dims(task)[1][1]
                           and dims(task, "output_shapes") == [[dims(task)[0][0], dims(task)[1][0]]]
                           and any(norm_links(task))]
        projection = one(projections, "vocabulary projection H->V")
        head_vocab = dims(projection, "output_shapes")[0][1]
        norms, links = norm_links(projection)
        if norms:
            norm = norms[-1]  # Preserve the established exact full-shape path.
        elif len(links) == 1:
            norm, _ = links[0]
        else:
            raise ValueError(norm_failure(projection, links))
        children = []
        if window["window_key"] == "main_to_draft":
            sample = one(named(r"^_compute_local_logits_stats_kernel$"), "logits statistics")
            post = one(named(r"^_post_update_kernel$"), "sample-state update")
            sampler = [sample] + [one(named(pattern), pattern) for pattern in
                (r"^_probabilistic_rejection_kernel$", r"^_resample_kernel$", r"^_categorical_finalize_kernel$")] + [post]
            if any(a.end_ns > b.start_ns for a, b in zip(sampler, sampler[1:])):
                raise ValueError("rejection/resample/finalize order conflicts with state update")
            prepares = named(r"^_prepare_dflash_inputs_kernel(?:_ascend)?$")
            scatter_write = re.compile(r"ScatterNdUpdateSk", re.I)
            writes = [task for task in tasks if scatter_write.search(task.name)
                      or task.op_type.casefold() == "kvcompressepilog"]
            if not prepares or not writes or len(writes) != case.get("draft_layers", len(writes)):
                raise ValueError("missing/inconsistent DFlash input or context-KV write anchors")
            # Context-KV preparation has its own Concat calls. Only the
            # post-verification, pre-input-preparation concat->projection chain
            # identifies auxiliary-feature fusion; a second valid chain is ambiguous.
            concats = [task for task in tasks if post.end_ns <= task.start_ns < prepares[0].start_ns
                       and re.fullmatch(r"Concat(?:D|V2)?", task.op_type, re.I)]
            pairs = []
            for candidate in concats:
                inputs, outputs = dims(candidate), dims(candidate, "output_shapes")
                for matrix in tasks:
                    if not (candidate.end_ns <= matrix.start_ns < matrix.end_ns <= prepares[0].start_ns
                            and "matmul" in (matrix.op_type + matrix.name).lower()):
                        continue
                    source, dest = dims(matrix), dims(matrix, "output_shapes")
                    if not (len(source) >= 2 and len(source[0]) == 2
                            and source[1] == [hidden, source[0][1]]
                            and dest == [[source[0][0], hidden]]):
                        continue
                    inferred = (len(inputs) > 1 and all(len(shape) == 2 and all(value > 0 for value in shape)
                                                       for shape in inputs))
                    if outputs and outputs != [source[0]]:
                        continue
                    if inferred and (any(shape[0] != source[0][0] for shape in inputs)
                                     or sum(shape[1] for shape in inputs) != source[0][1]):
                        continue
                    if not outputs and not inferred:
                        continue  # Opaque layouts do not establish this shape link.
                    pairs.append((candidate, matrix))
            concat, fusion = one(pairs, "auxiliary hidden-state concat/projection chain"
                            + " (scoped Concat=" + str(len(concats)) + ")")
            kv_projections = [task for task in tasks if prepares[-1].end_ns <= task.start_ns < writes[-1].start_ns
                              and "matmul" in (task.op_type + task.name).lower()]
            if (len(kv_projections) != len(writes) or any(
                    not a.end_ns <= b.start_ns for a, b in zip(kv_projections, writes))
                    or any(a.end_ns > b.start_ns for a, b in zip(writes, kv_projections[1:]))):
                raise ValueError("context-KV projections/writes do not form the expected sequence")
            # Packed context caches use an epilog instead of Scatter.
            # The proposer crops fused features to num_context before WKV;
            # their token counts need not equal the padded fusion output.
            # Payload, slots and in-place output must still agree with WKV.
            for matrix, write in zip(kv_projections, writes):
                if write.op_type.casefold() != "kvcompressepilog":
                    continue
                source, dest = dims(matrix), dims(matrix, "output_shapes")
                inputs, outputs = dims(write), dims(write, "output_shapes")
                types, output_types = dtypes(write), dtypes(write, "output_dtypes")
                def cache_dtype(value):
                    return "UINT8" if value in ("UINT8", "DTUINT8", "TORCHUINT8") else None
                cache_kind = cache_dtype(types[0]) if len(types) == 3 else None
                cache_shape = inputs[0] if len(inputs) == 3 else []
                fusion_shape = dims(fusion, "output_shapes")
                projection_shape = (len(source) >= 2 and len(source[0]) == len(source[1]) == 2
                                    and source[0][1] == source[1][1] == hidden
                                    and all(value > 0 for shape in source[:2] for value in shape))
                checks = [
                    ("context_rows/hidden", projection_shape and len(fusion_shape) == 1
                     and len(fusion_shape[0]) == 2 and fusion_shape[0][1] == hidden
                     and source[0][0] <= fusion_shape[0][0]),
                    ("shared_context_shape", projection_shape and all(
                     dims(other) and dims(other)[0] == source[0] for other in kv_projections)),
                    ("projection_output", projection_shape and dest == [[source[0][0], source[1][0]]]),
                    ("cache_layout", len(cache_shape) == 1 and cache_shape[0] > 0),
                    ("payload_shape", len(inputs) == 3 and len(dest) == 1 and inputs[1] == dest[0]),
                    ("slots_shape", len(inputs) == 3 and len(dest) == 1 and len(dest[0]) == 2
                     and inputs[2] == [dest[0][0]]),
                    ("cache_output_shape", bool(cache_shape) and outputs == [cache_shape]),
                    ("cache_dtype", cache_kind is not None),
                    ("payload_dtype", len(types) == 3
                     and types[1] in ("BF16", "DTBF16", "BFLOAT16", "DTBFLOAT16", "TORCHBFLOAT16")),
                    ("slots_dtype", len(types) == 3 and types[2] in ("INT32", "DTINT32", "TORCHINT32")),
                    ("cache_output_dtype", cache_kind is not None and len(output_types) == 1
                     and cache_dtype(output_types[0]) == cache_kind),
                ]
                failed = [label for label, valid in checks if not valid]
                if failed:
                    raise ValueError("KvCompressEpilog cache/payload/slots contradict context-KV projection"
                        + "; failed=" + ",".join(failed)
                        + "; fusion output=" + str(fusion_shape)[:160]
                        + "; projection row=" + str(matrix.row_index)
                        + " in=" + str(source)[:160] + " out=" + str(dest)[:160]
                        + "; epilog row=" + str(write.row_index)
                        + " in=" + str(inputs)[:200] + " out=" + str(outputs)[:160]
                        + "; types=" + str(types)[:160] + " -> " + str(output_types)[:100])
            if not projection.end_ns <= sample.start_ns < post.end_ns <= concat.start_ns < prepares[0].start_ns:
                raise ValueError("main output, verification and draft preparation anchors are out of order")
            metadata_start = after(writes[-1])
            boundaries = [None, norm, sample, concat, prepares[0], after(prepares[-1]), metadata_start, embed, None]
            phases = [("main_head", "末主输出归并与HC Head"), ("main_logits", "最终Norm、词表投影及采样前整理"),
                      ("verification", "拒绝采样与采样状态更新"), ("context_fusion", "草稿上下文特征融合"),
                      ("draft_inputs", "DFlash输入准备（按KV组）"), ("context_kv", "草稿Context KV投影与写入"),
                      ("draft_metadata", "草稿metadata及输入映射准备"), ("draft_embedding", "草稿Embedding与HC展开")]
        elif window["window_key"] == "draft_to_nextmain":
            zero = named(r"^_zero_kv_blocks_kernel$")
            slots = one(named(r"^_compute_slot_mappings_kernel$"), "next-main slot mappings")
            preparation = [one(named(pattern), pattern) for pattern in
                (r"^_expand_idx_mapping_kernel$", r"^_prepare_pos_seq_lens_kernel$",
                 r"^_combine_sampled_and_draft_tokens_kernel$", r"^_gather_block_tables_kernel$")] + [slots]
            apply = named(r"^_apply_write_kernel$")
            if (len(apply) > 1 or any(a.end_ns > b.start_ns for a, b in zip(preparation, preparation[1:]))
                    or any(task.end_ns > preparation[0].start_ns for task in zero + apply)
                    or apply and any(task.end_ns > apply[0].start_ns for task in zero)):
                raise ValueError("next-main KV/input preparation anchors are out of order")
            # No blocks to clear and no pending writes legitimately omit these
            # two kernels. Expand remains mandatory and bounds sampling then.
            preparation_start = min(zero + apply + preparation[:1], key=lambda task: task.start_ns)
            markov_tasks = [task for task in tasks if projection.end_ns <= task.start_ns < preparation_start.start_ns]
            gathers = [task for task in embeds if task is not embed and task in markov_tasks
                       and len(dims(task)[0]) == 2 and dims(task)[0][0] == vocab]
            argmaxes = [task for task in markov_tasks
                        if re.search(r"aclnnArgMax.*ArgMaxV2", task.name, re.I)
                        or re.fullmatch(r"ArgMax(?:V2)?", task.op_type, re.I)]
            counts = (" (Embedding=" + str(len(gathers)) + ", ArgMax=" + str(len(argmaxes))
                      + ", configured positions=" + str(case.get("draft_tokens", "not declared")) + ")")
            if any(re.fullmatch(r"_gumbel_sample_kernel", task.name) for task in markov_tasks):
                raise ValueError("Markov Gumbel sampling observed; greedy ArgMax/Cast/ViewCopy anchors do not identify this path" + counts)
            if not gathers or len(gathers) != case.get("draft_tokens", len(gathers)):
                raise ValueError("Markov embedding count contradicts draft positions" + counts)
            copies, lookup_shape = [], None
            for index, gather in enumerate(gathers):
                stop = gathers[index + 1].start_ns if index + 1 < len(gathers) else preparation_start.start_ns
                low = dims(gather)[0][1]
                lookup = dims(gather)
                if len(lookup) < 2 or len(lookup[1]) != 1 or lookup[1][0] <= 0 or low <= 0:
                    raise ValueError("Markov lookup requires a positive one-dimensional token-ID input" + counts)
                shape = [lookup[1][0], low]
                if (dims(gather, "output_shapes") and dims(gather, "output_shapes") != [shape]
                        or lookup_shape is not None and shape != lookup_shape):
                    raise ValueError("Markov lookup rows/rank contradict output or other positions" + counts)
                lookup_shape = shape
                matrices = [task for task in markov_tasks if gather.end_ns <= task.start_ns < task.end_ns <= stop
                            and "matmul" in (task.op_type + task.name).lower()
                            and len(dims(task)) >= 2 and dims(task)[0] == shape
                            and dims(task)[1] == [head_vocab, low]
                            and dims(task, "output_shapes") == [[shape[0], head_vocab]]]
                matrix = one(matrices, "Markov position " + str(index + 1) + " low-rank bias projection" + counts)
                shape = dims(matrix, "output_shapes")[0]
                argmax = one([task for task in argmaxes if matrix.end_ns <= task.start_ns < task.end_ns <= stop
                              and dims(task) and dims(task)[0] == shape
                              and dims(task, "output_shapes") == [[shape[0]]]],
                             "Markov position " + str(index + 1) + " vocabulary ArgMax" + counts)
                suffix = after(argmax)
                if re.search(r"aclnnArgMax.*Cast", suffix.name):
                    copy = after(suffix)
                    valid_suffix = (argmax.end_ns <= suffix.start_ns < suffix.end_ns <= copy.start_ns
                                    < copy.end_ns <= stop)
                else:
                    copy = suffix
                    copy_shapes, copy_outputs = dims(copy), dims(copy, "output_shapes")
                    copy_types, argmax_types = dtypes(copy), dtypes(argmax, "output_dtypes")
                    output_types = dtypes(copy, "output_dtypes")
                    # Native ArgMax can already return INT64. Direct ViewCopy
                    # is proven by the strided-copy source slot and dtypes;
                    # missing Cast with unknown dtype is still unresolved.
                    valid_suffix = (argmax.end_ns <= copy.start_ns < copy.end_ns <= stop
                        and len(argmax_types) == 1 and integer64(argmax_types[0])
                        and len(copy_shapes) == 8 and copy_shapes[4] == [shape[0]]
                        and len(copy_shapes[0]) == 1 and copy_shapes[0][0] >= shape[0]
                        and all(value == [1] for value in copy_shapes[1:4] + copy_shapes[5:])
                        and copy_outputs == [copy_shapes[0]] and len(copy_types) == 8
                        and all(integer64(value) for value in copy_types)
                        and len(output_types) == 1 and integer64(output_types[0]))
                if not re.search(r"aclnnInplaceCopy.*ViewCopy", copy.name) or not valid_suffix:
                    raise ValueError("unrecognized or out-of-order ArgMax token-buffer update suffix" + counts)
                copies.append(copy)
            markov_end = after(copies[-1])
            if not projection.end_ns <= gathers[0].start_ns or not markov_end.end_ns <= preparation_start.start_ns:
                raise ValueError("draft logits, Markov sampling and next-round anchors are out of order")
            metadata_start = after(slots)
            boundaries = [None, norm, gathers[0], markov_end, preparation_start, metadata_start, embed, None]
            phases = [("draft_head", "草稿输出归并与HC Head"), ("draft_logits", "草稿最终Norm与词表投影"),
                      ("markov", "逐位置Markov偏置与选token"), ("draft_results", "草稿结果整理与轮次交接"),
                      ("main_inputs", "下一主模型KV与输入准备"), ("main_metadata", "下一主metadata及输入映射准备"),
                      ("main_embedding", "下一主Embedding与HC展开")]
            for number, gather in enumerate(gathers):
                following = gathers[number + 1] if number + 1 < len(gathers) else markov_end
                children.append(record("markov_" + str(number + 1), "Markov位置" + str(number + 1), number + 1,
                    gather.start_ns, following.start_ns, gather, following, level=1, parent="markov"))
        else:
            raise ValueError("unsupported residual window kind")
        if not any(re.search(r"SparseAttnSharedkvMetadata|MixedQuantSparseFlashMlaMetadata", task.name)
                   and metadata_start.start_ns <= task.start_ns < embed.start_ns for task in tasks):
            raise ValueError("missing attention metadata between preparation and model embedding")
        stamps = [left] + [task.start_ns for task in boundaries[1:-1]] + [right]
        if any(a >= b for a, b in zip(stamps, stamps[1:])):
            raise ValueError("execution-stage boundaries are reversed, empty or outside the U window")
        result = [record(key, label, order, stamps[order - 1], stamps[order], boundaries[order - 1], boundaries[order])
                  for order, (key, label) in enumerate(phases, 1)]
        return result + children + residual_focus_substages(result, tasks)
    except (ValueError, IndexError, AttributeError) as error:
        return [record("unresolved", "未识别过渡阶段（保留原窗口）", 1, left, right, None, None,
                       status="UNRESOLVED", reason=str(error))]


def residual_stage_summary(stages, windows, level):
    totals = collections.Counter(row["window_key"] for row in windows)
    groups = collections.defaultdict(list)
    for row in stages:
        if row["level"] == level:
            groups[(row["window_key"], row["stage_key"])].append(row)
    result = []
    fields = ("duration_ms", "recorded_busy_ms", "no_recorded_ms", "kernel_sum_ms", "task_count",
              "task_wait_sum_ms", "total_cost_ms", "small_task_count", "small_kernel_sum_ms", "largest_gap_ms") + RESIDUAL_HOST_NUMBERS + RESIDUAL_DMA_NUMBERS
    for (key, stage), rows in groups.items():
        complete = len(rows) == totals[key] and all(row["status"] == "MATCHED" for row in rows)
        item = {field: rows[0][field] for field in ("stage_key", "stage_order", "label", "level", "parent_stage_key", "boundary_basis")}
        reasons = list(dict.fromkeys(row["reason"] for row in rows if row.get("reason")))
        # Per-round reasons retain CSV row references. Do not concatenate
        # hundreds of distinct samples into an oversized Excel cell.
        reason = "; ".join(value[:1200] + ("..." if len(value) > 1200 else "") for value in reasons[:3])
        if len(reasons) > 3:
            reason += "; " + str(len(reasons) - 3) + " additional distinct reasons; see per-round stages CSV"
        item.update(window_key=key, rounds=totals[key], matched_windows=sum(row["status"] == "MATCHED" for row in rows),
                    status="MATCHED" if complete else "UNRESOLVED" if stage == "unresolved" else "PARTIAL",
                    duration_ns_total=sum(row["duration_ns"] for row in rows),
                    reason=reason or None)
        for field in fields:
            values = [row.get(field) for row in rows]
            item[field + "_mean"] = statistics.fmean(values) if complete and all(value is not None for value in values) else None
        item["duration_ms_p50"] = statistics.median(row["duration_ms"] for row in rows) if complete else None
        item["duration_ms_p90"] = quantile([row["duration_ms"] for row in rows], .9) if complete else None
        for field in RESIDUAL_SOURCE_COUNTS:
            values = [row[field] for row in rows]
            item[field + "_total"] = sum(values) if all(value is not None for value in values) else None
        for field in RESIDUAL_SOURCE_NUMBERS:
            values = [row[field] for row in rows]
            # A partial source result describes the measured subset. A missing
            # whole window stays unknown rather than silently reducing its cost.
            item[field + "_mean"] = statistics.fmean(values) if len(rows) == totals[key] and all(value is not None for value in values) else None
        statuses = [row["source_status"] for row in rows]
        item["source_status"] = ("COMPLETE" if len(rows) == totals[key] and all(value == "COMPLETE" for value in statuses) else
                                  "PARTIAL" if any(value in ("COMPLETE", "PARTIAL") for value in statuses) else "UNAVAILABLE")
        result.append(item)
    return sorted(result, key=lambda row: (row["window_key"], row["stage_order"]))


def layer_stage_plan(layer, tasks):
    """Eleven exclusive anchor spans for main CSA/HCA and draft SWA HC layers.

    Compression and indexer work, when present, remains within attention
    preparation. Neither an indexer nor a compression kernel is a required
    anchor: the observed attention and two HC pairs define this partition.
    """
    attention_type = str(layer.get("attention") or "Attention")
    left, right = int(layer["start_ns"]), int(layer["end_ns"])
    inside = sorted((task for task in tasks if left <= task.start_ns < right and task.end_ns > task.start_ns),
                    key=lambda task: (task.start_ns, task.end_ns, task.row_index))

    def unique(pattern):
        found = [task for task in inside if pattern.search(task.label)]
        if len(found) != 1:
            raise ValueError("expected one " + pattern.pattern + ", observed " + str(len(found)))
        return found[0]

    def point(task, end=False):
        return {"row_index": task.row_index, "name": task.name,
                "timestamp_ns": str(task.end_ns if end else task.start_ns), "edge": "end" if end else "start"}

    try:
        pre = [task for task in inside if A_PRE.search(task.name) or A_PRE.search(task.op_type)]
        post = [task for task in inside if A_POST.search(task.name) or A_POST.search(task.op_type)]
        if len(pre) != 2 or len(post) != 2:
            raise ValueError(attention_type + " requires two ordered HCPre/HCPost pairs")
        attention = unique(re.compile(r"(?<![A-Za-z])(?:SparseAttnSharedkv|MixedQuantSparseFlashMla|SparseFlashAttention)(?![A-Za-z])", re.I))
        dispatch, combine = unique(A_DISPATCH), unique(A_COMBINE)
        chain = [pre[0], attention, post[0], pre[1], dispatch, combine, post[1]]
        if pre[0].start_ns != left or post[1].end_ns != right or any(
                a.end_ns > b.start_ns for a, b in zip(chain, chain[1:])):
            raise ValueError(attention_type + " anchors overlap, are reversed or disagree with the HC layer boundary")
        stamps = [left, pre[0].end_ns, attention.start_ns, attention.end_ns, post[0].start_ns, pre[1].start_ns,
                  dispatch.start_ns, dispatch.end_ns, combine.start_ns, combine.end_ns, post[1].start_ns, right]
        anchors = [point(pre[0]), point(pre[0], True), point(attention), point(attention, True), point(post[0]), point(pre[1]),
                   point(dispatch), point(dispatch, True), point(combine), point(combine, True), point(post[1]), point(post[1], True)]
        prepare = {"CSA": "CSA Q/KV、压缩/索引准备",
                   "HCA": "HCA Q/KV、压缩准备"}.get(attention_type, attention_type + " Q/KV准备")
        labels = [("attention_hcpre", attention_type + " HCPre"), ("attention_prepare", prepare),
                  ("attention", attention_type + " attention本体"),
                  ("attention_output", attention_type + "输出投影与拷贝"), ("attention_post", "Attention HCPost与衔接"),
                  ("moe_prepare", "FFN HCPre与MoE路由准备"), ("dispatch", "MoE Dispatch"),
                  ("experts", "专家计算与Dispatch/Combine衔接"), ("combine", "MoE Combine"),
                  ("ffn_output", "共享专家与FFN归并"), ("ffn_post", "FFN HCPost收尾")]
        return [{"stage_key": key, "label": label, "stage_order": number + 1, "status": "MATCHED", "reason": None,
                 "start_ns": str(stamps[number]), "end_ns": str(stamps[number + 1]),
                 "duration_ns": stamps[number + 1] - stamps[number], "duration_ms": (stamps[number + 1] - stamps[number]) / 1e6,
                 "start_anchor": anchors[number], "end_anchor": anchors[number + 1],
                 "boundary_basis": "设备锚点连续半开区间，统一按时间边界裁剪；HCPre时段可能伴随其他流任务；含段内间隙，已包含于"
                                   + attention_type + "层，不额外计入周期或TPOT"}
                for number, (key, label) in enumerate(labels)]
    except ValueError as error:
        return [{"stage_key": "unresolved", "label": attention_type + "细分未识别（保留层实测总跨度）", "stage_order": 1,
                 "status": "UNRESOLVED", "reason": str(error), "start_ns": str(left), "end_ns": str(right),
                 "duration_ns": right - left, "duration_ms": (right - left) / 1e6,
                 "start_anchor": None, "end_anchor": None, "boundary_basis": "原始HC层边界；未猜测缺失语义锚点"}]


def swa_stage_plan(layer, tasks):
    """Compatibility entry point for the original draft SWA partition."""
    return layer_stage_plan({**layer, "attention": "SWA"}, tasks)


def layer_analyze_capture(capture, measured, detail_dir, *, with_swa_compat=False):
    """Measure every main CSA/HCA and draft SWA layer without re-estimating.

    The optional compatibility mode returns ``(all_layers, draft_swa)`` and
    writes both detail CSVs from the same measured rows. The CLI uses this mode
    so legacy consumers retain their SWA output without a second analysis.
    """
    index = ATimeIndex(capture["tasks"])
    groups, stages, stage_groups = collections.defaultdict(list), [], collections.defaultdict(list)
    for cycle in measured["rounds"]:
        for layer in cycle["layers"]:
            left, right = int(layer["start_ns"]), int(layer["end_ns"])
            tasks = index.overlapping(left, right)
            metrics = diagnostic_metrics(tasks, left, right)
            groups[(layer["role"], layer["layer"], layer["attention"])].append({"wall_ms": (right - left) / 1e6, **metrics})
            if (layer["role"], layer["attention"]) not in (("main", "CSA"), ("main", "HCA"), ("draft", "SWA")):
                continue
            rows = layer_stage_plan(layer, tasks)
            if sum(row["duration_ns"] for row in rows) != right - left:
                raise ValueError("Layer substages do not close to the original layer interval")
            for row in rows:
                a, b = int(row["start_ns"]), int(row["end_ns"])
                row.update(round_id=cycle["round_id"], role=layer["role"], layer=layer["layer"], attention=layer["attention"],
                           **diagnostic_metrics(index.overlapping(a, b), a, b))
                stages.append(row)
                stage_groups[(layer["role"], layer["layer"], layer["attention"], row["stage_key"])].append(row)
    layer_summary = []
    for (role, layer, attention), rows in groups.items():
        item = {"role": role, "layer": layer, "attention": attention, "rounds": len(rows),
                "reference_eligible": role != "main" or layer != 0,
                "wall_ms_p50": statistics.median(row["wall_ms"] for row in rows),
                "wall_ms_p90": quantile([row["wall_ms"] for row in rows], .9)}
        for field in ("wall_ms", "recorded_busy_ms", "no_recorded_ms", "kernel_sum_ms", "total_cost_ms"):
            values = [row[field] for row in rows]
            item[field + "_mean"] = statistics.fmean(values) if all(value is not None for value in values) else None
        layer_summary.append(item)
    summary = []
    for (role, layer, attention_type, key), rows in stage_groups.items():
        complete = len(rows) == len(measured["rounds"]) and all(row["status"] == "MATCHED" for row in rows)
        item = {field: rows[0][field] for field in ("role", "layer", "attention", "stage_key", "label", "stage_order")}
        item.update(rounds=len(measured["rounds"]), matched_windows=sum(row["status"] == "MATCHED" for row in rows),
                    status="MATCHED" if complete else "UNRESOLVED" if key == "unresolved" else "PARTIAL",
                    reason="; ".join(dict.fromkeys(row["reason"] for row in rows if row.get("reason"))) or None)
        for field in ("duration_ms", "recorded_busy_ms", "no_recorded_ms", "kernel_sum_ms", "total_cost_ms"):
            values = [row[field] for row in rows]
            item[field + "_mean"] = statistics.fmean(values) if complete and all(value is not None for value in values) else None
        item["duration_ms_p50"] = statistics.median(row["duration_ms"] for row in rows) if complete else None
        item["duration_ms_p90"] = quantile([row["duration_ms"] for row in rows], .9) if complete else None
        summary.append(item)
    rank, source = str(capture["rank"]), str(capture.get("path", ""))
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", rank).strip("._")[:60] or "rank"
    suffix = hashlib.sha256((rank + "\0" + source).encode()).hexdigest()[:10]
    destination = Path(detail_dir) / (safe + "-" + suffix + "-layer-stages.csv")
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_csv(destination, [{"rank": rank, **row} for row in stages])
    diagnostic = {"status": "MATCHED" if summary and all(row["status"] == "MATCHED" for row in summary) else "PARTIAL",
            "scope": "源采样同rank逐层HCPre→末HCPost；CSA/HCA/SWA子段已含于原层，wait和kernel_sum非互斥成本；不同token桶不可等同工作量",
            "stages_csv": str(destination), "layer_summary": layer_summary,
            "stage_summary": sorted(summary, key=lambda row: (row["role"], row["layer"], row["attention"], row["stage_order"]))}
    if not with_swa_compat:
        return diagnostic
    swa_summary = [row for row in diagnostic["stage_summary"] if row["role"] == "draft" and row["attention"] == "SWA"]
    swa_destination = Path(detail_dir) / (safe + "-" + suffix + "-swa-stages.csv")
    write_csv(swa_destination, [{"rank": rank, **row} for row in stages
                                if row["role"] == "draft" and row["attention"] == "SWA"])
    swa = {"status": "MATCHED" if swa_summary and all(row["status"] == "MATCHED" for row in swa_summary) else "PARTIAL",
           "scope": "源采样同rank逐层HCPre→末HCPost；SWA子段已含于原层，wait和kernel_sum非互斥成本；不同token桶不可等同工作量",
           "stages_csv": str(swa_destination), "layer_summary": layer_summary, "stage_summary": swa_summary}
    return diagnostic, swa


def swa_analyze_capture(capture, measured, detail_dir):
    """Compatibility report retaining only draft SWA stage rows and CSV."""
    _, swa = layer_analyze_capture(capture, measured, detail_dir, with_swa_compat=True)
    return swa


def residual_analyze_capture(capture, measured, detail_dir, trace_path=None, progress=None, case=None,
                             *, include_next_main_overlap=False):
    """Measure ordered execution-stage spans inside the original HC residuals.

    Invalid HC boundaries raise ValueError. Missing, malformed or unaligned
    optional host traces produce DEVICE_ONLY and unknown host numeric fields.
    """
    directory = Path(detail_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    rank = str(capture.get("rank", measured.get("rank", "rank")))
    source_path = str(capture.get("path", ""))
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", rank).strip("._")[:60] or "rank"
    suffix = hashlib.sha256((rank + "\0" + source_path).encode()).hexdigest()[:10]
    prefix = safe + "-" + suffix
    device = directory / (prefix + "-device-tasks.csv")
    host = directory / (prefix + "-host-events.csv")
    residual_progress(progress, "统计HC周期主草稿切换和轮次尾部")
    windows = residual_windows(measured)
    index = ATimeIndex(sorted(capture["tasks"], key=lambda task: (task.start_ns, task.end_ns)))
    uncovered = residual_device_rows(capture, windows, index, device)
    stages = []
    for window in windows:
        rows = residual_stage_plan(window, index.overlapping(residual_ns(window["start_ns"]), residual_ns(window["end_ns"])), case)
        parents = [row for row in rows if row["level"] == 0]
        if (sum(row["duration_ns"] for row in parents) != residual_ns(window["end_ns"]) - residual_ns(window["start_ns"])
                or any(a["end_ns"] != b["start_ns"] for a, b in zip(parents, parents[1:]))):
            raise ValueError("execution stages do not continuously close to the original U window")
        window.update(stage_closed=True, stage_status=parents[0]["status"],
                      stage_reason=parents[0].get("reason") if parents[0]["status"] != "MATCHED" else None)
        for row in rows:
            left, right = residual_ns(row["start_ns"]), residual_ns(row["end_ns"])
            tasks = index.overlapping(left, right)
            clips = [(max(left, task.start_ns), min(right, task.end_ns)) for task in tasks]
            union = a_union(clips)
            busy_ns = sum(b - a for a, b in union)
            row.update(recorded_busy_ms=busy_ns / 1e6, no_recorded_ms=(right - left - busy_ns) / 1e6,
                       kernel_sum_ms=sum(b - a for a, b in clips) / 1e6, task_count=len(clips),
                       _uncovered=residual_complement(left, right, union), _task_rows=[task.row_index for task in tasks],
                       source_status="UNAVAILABLE", **dict.fromkeys(RESIDUAL_HOST_NUMBERS + RESIDUAL_SOURCE_COUNTS + RESIDUAL_SOURCE_NUMBERS))
            row.update(diagnostic_metrics(tasks, left, right))
            row["source_device_tasks"] = len(tasks)
        stages.extend(rows)
    path = Path(trace_path) if trace_path is not None else Path(source_path).parent / "trace_view.json"
    path = _source_path(path)
    access = _io_path(path)
    trace = {"status": "NOT_FOUND", "path": str(path), "sha256": None}
    host_path = None
    sources = {"source_links_csv": None, "source_status": "UNAVAILABLE", "source_scope": RESIDUAL_SOURCE_SCOPE}
    if path.suffix == ".gz":
        trace.update(status="UNSUPPORTED_GZIP", reason="provide the uncompressed trace_view.json")
    else:
        try:
            before = access.stat()
            residual_progress(progress, "扫描trace元数据与设备时钟锚点")
            scanned, offset = residual_trace_scan(path, capture["tasks"], progress)
            trace.update(scanned)
            if offset is not None:
                residual_progress(progress, "流式导出U窗口内主机事件")
                sources = residual_host_rows(path, capture, windows, uncovered, trace, offset, host, directory, progress, stages)
                host_path = str(host)
            after = access.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("trace changed during residual analysis")
        except FileNotFoundError as error:
            trace.update(status="NOT_FOUND", reason=str(error))
            host_path = None
            for row in windows + stages:
                row.update(dict.fromkeys(RESIDUAL_HOST_NUMBERS))
        except (OSError, ValueError, ArithmeticError, UnicodeError, sqlite3.Error) as error:
            trace.update(status="UNAVAILABLE", reason=str(error))
            host_path = None
            for row in windows + stages:
                row.update(dict.fromkeys(RESIDUAL_HOST_NUMBERS))
    if host_path is None:
        sources = {"source_links_csv": None, "source_status": "UNAVAILABLE", "source_scope": RESIDUAL_SOURCE_SCOPE}
        for row in stages:
            row.update(dict.fromkeys(RESIDUAL_SOURCE_COUNTS[1:] + RESIDUAL_SOURCE_NUMBERS), source_status="UNAVAILABLE")
        for row in windows + stages:
            row.update(dict.fromkeys(RESIDUAL_DMA_NUMBERS), trace_dma_status="UNAVAILABLE")
    stage_path = directory / (prefix + "-stages.csv")
    next_main = {}
    if include_next_main_overlap:
        from ep128_next_main_overlap import analyze_next_main_overlap

        source_csv = sources.get("source_links_csv")
        if source_csv and trace["status"] == "ALIGNED_X_EVENTS":
            with _io_path(source_csv).open(encoding="utf-8-sig", newline="") as stream:
                rows = analyze_next_main_overlap(measured, stages, index, csv.DictReader(stream),
                                                 trace_status=trace["status"])
        else:
            rows = analyze_next_main_overlap(measured, stages, index, (), trace_status=trace["status"])
        next_main["next_main_overlap"] = rows
    focus = residual_focus_diagnostics(stages, windows, index, rank, directory, prefix)
    residual_progress(progress, "按有序执行阶段导出过渡耗时，核对逐窗口闭合")
    fields = tuple(key for key in stages[0] if not key.startswith("_"))
    with residual_csv(stage_path, ("rank", *fields)) as writer:
        for row in stages:
            row.pop("_uncovered", None)
            row.pop("_task_rows", None)
            writer.writerow({"rank": rank, **{key: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                             if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()}})
    summary = []
    for key in ("main_to_draft", "draft_to_nextmain"):
        rows = [window for window in windows if window["window_key"] == key]
        record = {"window_key": key, "label": rows[0]["label"], "rounds": len(rows), "scope": RESIDUAL_SCOPE}
        for field in ("duration_ms", "recorded_busy_ms", "no_recorded_ms", "kernel_sum_ms", "task_count") + RESIDUAL_HOST_NUMBERS + RESIDUAL_DMA_NUMBERS:
            values = [row[field] for row in rows]
            record[field + "_mean"] = statistics.fmean(values) if all(value is not None for value in values) else None
        summary.append(record)
    return {"version": RESIDUAL_VERSION, "status": "DEVICE_AND_HOST" if host_path is not None else "DEVICE_ONLY", "scope": RESIDUAL_SCOPE,
            "rank": rank, "capture_path": source_path, "capture_sha256": capture.get("sha256"),
            "windows": windows, "summary": summary, "device_tasks_csv": str(device), "host_events_csv": host_path,
            "stages_csv": str(stage_path), "stage_summary": residual_stage_summary(stages, windows, 0),
            "substage_summary": residual_stage_summary(stages, windows, 1), "stage_basis": RESIDUAL_STAGE_BASIS,
            "focus_diagnostics": focus,
            **sources,
            **next_main,
            "trace": trace, "residual_ms_mean": statistics.fmean(windows[index]["cycle_residual_ms"] for index in range(0, len(windows), 2))}


def atomic_text(path, text):
    with atomic_writer(path) as stream:
        stream.write(text)


def atomic_json(path, value, progress=None):
    """Stream a complete core report without constructing its full JSON string."""
    encoder = json.JSONEncoder(ensure_ascii=False, indent=2, allow_nan=False)
    with atomic_writer(path) as stream:
        chunks, size, last = [], 0, time.monotonic()
        for chunk in encoder.iterencode(value):
            chunks.append(chunk)
            size += len(chunk)
            if size < 256 * 1024:
                continue
            stream.write(''.join(chunks))
            chunks, size = [], 0
            now = time.monotonic()
            if progress is not None and now - last >= 5:
                stream.flush()
                progress(f'写入 {Path(path).name}：已写 {stream.tell() / 1024 / 1024:.1f} MiB')
                last = now
        stream.write(''.join(chunks))
        stream.write('\n')


def write_csv(path, rows, progress=None):
    """Write incrementally; a callable supplies two repeatable row scans."""
    if callable(rows):
        row_factory = rows
    else:
        if not isinstance(rows, (list, tuple)):
            rows = tuple(rows)
        row_factory = lambda: iter(rows)
    fields, last = {}, time.monotonic()
    for index, row in enumerate(row_factory(), 1):
        fields.update(dict.fromkeys(row))
        now = time.monotonic()
        if progress is not None and now - last >= 5:
            progress(f'写入 {Path(path).name}：扫描字段，已检查 {index:,} 行')
            last = now
    with atomic_writer(path, encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields) or ['status'])
        writer.writeheader()
        for index, row in enumerate(row_factory(), 1):
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                             if isinstance(value, (list, dict)) else value for key, value in row.items()})
            now = time.monotonic()
            if progress is not None and now - last >= 5:
                progress(f'写入 {Path(path).name}：已写 {index:,} 行')
                last = now


def displayed_methods(case):
    return (case.get('projection') or {}).get('layer_mean_methods', [])


def result_value(method, field):
    if method.get('status') != LAYER_MEAN_STATUS or method.get('reasons'):
        return None
    value = method.get(field)
    return value if type(value) in (int, float) and math.isfinite(value) else None


def print_case_result(result):
    for method in displayed_methods(result):
        cycle, rate = result_value(method, 'cycle_ms'), result_value(method, 'per_device_tokens_s')
        text = (f'{rate:.6f} token/s/卡；周期={cycle:.6f}ms；rank={method["selected_rank"]}'
                if rate is not None else '不可计算：' + ' | '.join(method.get('reasons', [])))
        print('  ' + method['name'] + ': ' + text, flush=True)


def result_rows(report):
    rows = []
    for case in report['cases']:
        config, target = case.get('config') or {}, case.get('target_model') or {}
        for method in displayed_methods(case):
            rows.append({'采样组合': case['name'], '每DP请求BS': config.get('bs'),
                         '草稿token数S': config.get('draft_tokens'),
                         '有效输出Neff(含bonus)': config.get('effective_tokens_per_round'),
                         '配置接受率': config.get('acceptance'),
                         '接受率口径': config.get('acceptance_semantics'),
                         '目标EP': config.get('target_ep'),
                         '数据范围': '目标' + str((target.get('main') or {}).get('num_hidden_layers', '未知'))
                                    + '主＋' + str((target.get('draft') or {}).get('num_hidden_layers', '未知')) + '草稿条件估算',
                         '方法': method['name'], '周期(ms)': result_value(method, 'cycle_ms'),
                         '单卡吞吐(token/s/卡)': result_value(method, 'per_device_tokens_s'),
                         'TPOT(ms)': result_value(method, 'tpot_ms'), '源参考rank': method.get('selected_rank'),
                         '状态': '条件估算' if result_value(method, 'cycle_ms') is not None else '缺少实际输入',
                         '口径与原因': ' | '.join(method.get('reasons', [])) or
                         '先按源完整周期均值选共用rank；剔除主0参考后按该rank逐类型均值外推；衔接及轮次剩余区间分别计入。'})
    rows.extend({'采样组合': failure['case'], '状态': 'FAILED', '口径与原因': failure['error']}
                for failure in report.get('failures', []))
    return rows


LAYER_MEAN_STATUS = "LAYER_MEAN_ESTIMATE"
LAYER_MEAN_METHOD_IDS = ("method1", "method2", "method3")
LAYER_MEAN_METHOD_NAMES = {
    "method1": "方法1：按层类型均值＋逻辑通信倍率",
    "method2": "方法2：按层类型均值＋历史通信倍率",
    "method3": "方法3：按层类型均值＋通信不变、仅专家计算增量",
}
LAYER_MEAN_ASSUMPTIONS = [
    "Per-rank/per-round means group by model role and attention kind, pooling hash and normal routing; main layer0 is excluded from reference means by default.",
    "A layer wall is its first HCPre start to final HCPost end, not proof of complete Python-layer ownership. Target depth multiplies these observed wall means.",
    "Retain every observed same-role boundary once; each added layer contributes the same-role reference boundary mean, excluding edges touching excluded main layers.",
    "Cross-role/tail residual equals the measured cycle minus both complete source chain spans and is retained once. Excluded source layer0 is never moved into this residual.",
    "Method1 target Dispatch/Combine=observed duration*remote logical share ratio*role TopK ratio; add only the delta, plus a fixed 14us per Dispatch/Combine target call; no fixed/payload split.",
    "Only named routed GroupedMatmul/Ggmm kernels between Dispatch completion and Combine start scale with TopK at equal efficiency; independent activations are not included.",
    "Packed FP4/MXFP shapes may be opaque. Native operator name plus routed phase is an explicit subset assumption, not proof of a fully decomposed MLP.",
    "H, M, local expert count and quantization remain fixed. Router/expert-width changes are retained in the source layer mean without a separate target delta.",
    "All modeled increments are exposed. Target overlap, routing, padding, graph capacity, context, network contention and stationarity are not measured.",
    "Throughput uses configured new tokens per request per round, including bonus, and explicit DP/physical cards; it is not measured accepted-token throughput.",
]


def _lm_number(value, label, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or positive and value <= 0:
        raise ValueError(label + " must be " + ("positive " if positive else "") + "finite")
    return float(value)


def _lm_method_assumptions(method_id):
    assumptions = list(LAYER_MEAN_ASSUMPTIONS)
    if method_id == "method3":
        assumptions[4] = ("Method3 retains each target layer's observed Dispatch/Combine duration: "
            "both multipliers are exactly 1 and extra_ms_per_call is 0. Only the named routed GMM "
            "receives the existing role TopK delta; target layer counts and boundary treatment remain unchanged. "
            "This is per-layer communication identity, not constant whole-round communication across added layers.")
    return assumptions


def _lm_method3_communication(shapes):
    return {"model": "observed_duration_identity_per_target_layer", "remote_ratio": 1.,
            "extra_ms_per_call": 0., "basis": "explicit_communication_identity_scenario",
            "scope": "per_target_layer; target layer-count extrapolation is retained",
            "multipliers": {role: {"dispatch": 1., "combine": 1.} for role in shapes}}


def _lm_method3_metadata(method):
    method["warnings"].append("METHOD3_PER_LAYER_COMMUNICATION_IDENTITY_NOT_CONSTANT_WHOLE_ROUND_COMMUNICATION")
    method["formula"] = ("R=NHCA*mean(Wmain_HCA+delta)+NCSA*mean(Wmain_CSA+delta)+"
        "Ndraft*mean(Wdraft_SWA+delta)+source_main_gaps+Nadded_main*mean(reference_main_gaps)+"
        "source_draft_gaps+U; U=Rsource-source_main_chain-source_draft_chain; "
        "delta=GMM*(Ktarget/Ksource-1); mD=mC=1; extra_ms_per_call=0; "
        "Dispatch/Combine identity is per target layer, not whole round")
    return method


def _lm_exact_ns(value):
    return a_exact_ns(value, "HC timestamp")


def _lm_union_ms(intervals):
    return sum(right - left for left, right in a_union(intervals)) / 1e6


def _lm_gmm(task):
    label = re.sub(r"[^a-z0-9]", "", task.label.lower())
    return ("groupedmatmul" in label or "ggmm" in label
            or bool(re.search(r"(?:mxfp[48]|fp[48]).*gmm|gmm.*(?:mxfp[48]|fp[48])", label)))


def _lm_native_layer(tasks, starts, layer, model, ep, require_compute=True):
    left, right = _lm_exact_ns(layer["start_ns"]), _lm_exact_ns(layer["end_ns"])
    inside = tasks[bisect.bisect_left(starts, left):bisect.bisect_left(starts, right)]
    dispatch = [task for task in inside if re.search("MoeDistributeDispatch", task.label, re.I)]
    combine = [task for task in inside if re.search("MoeDistributeCombine", task.label, re.I)]
    if len(dispatch) != 1 or len(combine) != 1:
        raise ValueError("layer-mean requires exactly one native Dispatch and Combine in each reference layer")
    dispatch, combine = dispatch[0], combine[0]
    if not left <= dispatch.start_ns < dispatch.end_ns <= combine.start_ns < combine.end_ns <= right:
        raise ValueError("reference Dispatch/Combine ordering or HC interval bounds conflict")
    named = [task for task in inside if _lm_gmm(task)]
    if any(task.start_ns < dispatch.end_ns or task.end_ns > combine.start_ns for task in named):
        raise ValueError("named routed GMM crosses Dispatch/Combine phase boundaries")
    if not named and require_compute:
        raise ValueError("ROUTED_GMM_UNAVAILABLE: no GroupedMatmul/Ggmm kernel in the Dispatch-to-Combine reference phase")
    local = model["n_routed_experts"] // ep
    logical = 0
    for task in named:
        shapes = [shape for shape in a_dims(task.input_shapes) if shape]
        if len(shapes) >= 2 and len(shapes[0]) == 2 and len(shapes[1]) >= 3 and shapes[1][0] == local:
            logical += 1
    duration = _lm_union_ms((task.start_ns, task.end_ns) for task in named) if named else None
    if duration is not None:
        _lm_number(duration, "routed native GMM union", True)
    evidence = {"role": layer["role"], "layer": layer["layer"], "attention": layer["attention"],
                "names": list(dict.fromkeys(task.name for task in named)),
                "operator_names": list(dict.fromkeys(task.label for task in named)),
                "shapes": list(dict.fromkeys(task.input_shapes for task in named)),
                "input_shapes": list(dict.fromkeys(task.input_shapes for task in named)),
                "matched_calls": len(named), "logical_expert_axis_matches": logical,
                "duration_ms": duration, "routed_compute_ms": duration,
                "row_indices": [getattr(task, "row_index", None) for task in named],
                "phase_basis": "native named GMM subset fully inside Dispatch.end -> Combine.start; independent SwiGlu excluded",
                "shape_basis": ("unidentified_source_compute; unchanged TopK implies zero delta only" if not named else
                                "logical expert axis available" if logical == len(named) else
                                "name_and_routed_phase_assumption_for_opaque_or_packed_shapes")}
    return {"wall_ms": (right - left) / 1e6,
            "dispatch_ms": (dispatch.end_ns - dispatch.start_ns) / 1e6,
            "combine_ms": (combine.end_ns - combine.start_ns) / 1e6,
            "routed_compute_ms": duration}, evidence


_LM_LEGACY_TARGET_STAGE_KEYS = ("attention_prepare", "attention", "attention_output", "attention_post",
                              "moe_prepare", "dispatch", "experts", "combine", "ffn_output", "ffn_post")
_LM_TARGET_STAGE_KEYS = ("attention_hcpre",) + _LM_LEGACY_TARGET_STAGE_KEYS


_LM_OPERATOR_FIELDS = ("name", "op_type", "input_shapes", "output_shapes", "input_dtypes", "output_dtypes",
                       "stream_id", "task_type")
_LM_OPERATOR_NOTE = (
    "按完整参考HC层区间统计Top算子，不再划分层内阶段或计算目标算子贡献。"
    "kernel_sum_ms和calls_mean以本rank全部保留轮次、全部同类型参考层为分母，未出现调用计0；缺证据不补0。"
    "kernel_sum_ms为相交调用裁剪时间累计的单层均值；并发调用可重叠，不可相加为周期。"
    "duration_mean_ms/p90为实际相交调用的层内裁剪时长分布。PMU使用唯一原生整次调用，不乘外推倍率。"
)

_LM_PMU_NOTE = (
    "PMU仅为源采样实际kernel整次调用的指标，按整次Duration加权；不乘目标层数、通信或TopK倍率。"
    "层边界裁剪只改变耗时统计，不能测出局部PMU；跨层引用同次调用时不可相加。"
    "覆盖率分母为本项实际相交的唯一原始调用及其整次Duration，逐指标另列已知/总样本；"
    "未采集、非法或冲突值保持未知，观测到的0保留。流水可重叠，比例不能相加；"
    "bound为保守的流水倾向，非因果证明；MTE高不等于HBM饱和，cube_utilization不是MFU。"
)
_LM_PMU_SOURCES = [
    "https://github.com/mindstudio-docs/master/blob/master/msprof/docs/zh/user_guide/profile_data_file_references.md",
    "https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0009.html",
    "https://github.com/Ascend/msopprof/blob/3d18a9fa93d348f56a3877e2b73f43c34abd1586/docs/en/user_guide/msopprof_performance_data.md",
    "https://asc.gitcode.com/api/SIMD-API/c_api/data_move_guide/overview/data_path.html",
]


def _lm_operator_pmu_observation(task, start, end, scope):
    raw = getattr(task, "pmu", None)
    raw = raw if isinstance(raw, dict) else {}
    # Identity excludes the stage and clipping bounds: one native call may
    # intersect multiple reference intervals, but must not bias its PMU mean.
    identity = tuple(scope.get(field) for field in ("rank",)) + tuple(getattr(task, field, None)
        for field in ("row_index", "start_ns", "end_ns", "stream_id", "task_id"))
    if isinstance(raw, _ANativePmu):
        metrics, invalid = raw["metrics"], raw["invalid_fields"]
    else:
        metrics = {}
        raw_metrics = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {}
        for field, value in raw_metrics.items():
            if field not in _A_PMU_FIELDS or isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if math.isfinite(value) and value >= 0 and (_A_PMU_FIELDS[field] != "ratio" or value <= 1):
                metrics[field] = value
        invalid = [field for field in raw.get("invalid_fields", ()) or () if field in _A_PMU_FIELDS]
        for field in invalid:
            metrics.pop(field, None)
    return {"identity": identity, "duration_ns": task.end_ns - task.start_ns,
            "clipped": start != task.start_ns or end != task.end_ns,
            "metrics": metrics, "invalid_fields": invalid,
            "core_type": str(raw.get("core_type") or getattr(task, "task_type", None) or "")}


def _lm_pmu_core_kind(core_type, metrics):
    text = re.sub(r"[^A-Z0-9]", "", core_type.upper())
    if "AICPU" in text:
        return "aicpu"
    if "MIX" in text:
        return "mix"
    if "VECTOR" in text or text in ("AIV", "AIVECTORCORE"):
        return "aiv"
    if text in ("AICORE", "AIC", "CUBE", "AICUBECORE"):
        return "aic"
    # Names alone do not prove the active accelerator. Positive exported
    # counters can supply a conservative fallback; all-zero counters cannot.
    aic = any(metrics.get("aic_" + pipe + "_ratio", 0) > 0 for pipe in ("mac", "scalar", "mte1", "mte2", "mte3", "fixpipe"))
    aiv = any(metrics.get("aiv_" + pipe + "_ratio", 0) > 0 for pipe in ("vec", "scalar", "mte2", "mte3"))
    return "mix" if aic and aiv else "aic" if aic else "aiv" if aiv else "unknown"


_LM_PMU_REQUIRED_PIPES = {"aic": ("mac", "scalar", "mte1", "mte2", "fixpipe"),
                          "aiv": ("vec", "scalar", "mte2", "mte3")}


def _lm_pmu_required_metrics(core):
    return [core + "_" + pipe + "_ratio" for pipe in _LM_PMU_REQUIRED_PIPES[core]]


def _lm_pmu_valid_ratio(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def _lm_pmu_pipeline_direction(prefix, metrics):
    """Screen competing pipelines; activity ratios never establish a bound."""
    compute = prefix + ("_mac_ratio" if prefix == "aic" else "_vec_ratio")
    # AIC MTE3 is optional/architecture dependent. A missing AIC MTE3 is not
    # evidence of a missing result path: Fixpipe is an independent candidate.
    move_pipes = ("mte1", "mte2", "mte3", "fixpipe") if prefix == "aic" else ("mte2", "mte3")
    moves = [prefix + "_" + pipe + "_ratio" for pipe in move_pipes]
    scalar = prefix + "_scalar_ratio"
    values = {field: metrics[field]["value"] for field in (compute, *moves, scalar)
              if isinstance(metrics.get(field), dict) and _lm_pmu_valid_ratio(metrics[field].get("value"))}
    if not values or max(values.values()) == 0:
        return "unknown", "未观察到有效流水活动", []
    def shown(field):
        return field + "=" + format(values[field] * 100, ".1f") + "%"
    evidence = [shown(field) for field in sorted(values, key=values.get, reverse=True)[:3]]
    comp = values.get(compute)
    mover = max((field for field in moves if field in values), key=values.get, default=None)
    transfer = values[mover] if mover else None
    compute_name = "矩阵计算" if prefix == "aic" else "向量计算"
    complete = all(field in values for field in _lm_pmu_required_metrics(prefix))
    if complete:
        if min(comp, transfer) >= .85 and abs(comp - transfer) < .10:
            return "mixed", compute_name + "/搬运同时高活动候选", evidence
        if comp >= .90 and comp - transfer >= .10 and comp - values[scalar] >= .10:
            return "compute", compute_name + "高活动候选（未验证compute-bound）", evidence
        if transfer >= .75 and transfer - comp >= .15 and transfer - values[scalar] >= .10:
            pipe = mover[len(prefix) + 1:-len("_ratio")]
            name = {"mte1": "片内供数(MTE1)", "mte2": "GM读入搬运(MTE2，非HBM带宽结论)",
                    "mte3": "逻辑写出/片内搬运(MTE3，通路依架构)",
                    "fixpipe": "矩阵结果搬运/随路处理(Fixpipe)"}[pipe]
            return "transfer", name + "高活动候选（未验证搬运bound）", evidence
        if values[scalar] >= .60 and values[scalar] - max(comp, transfer) >= .10:
            return "scalar", "标量/控制流水高活动候选（非CPU或指令瓶颈证明）", evidence
    if comp is not None and comp >= .75:
        return "busy_compute", compute_name + "流水偏忙，竞争流水或主导证据不足", evidence
    if transfer is not None and transfer >= .75:
        return "busy_transfer", "搬运流水偏忙，竞争流水或主导证据不足", evidence
    if values.get(scalar) is not None and values[scalar] >= .60:
        return "busy_scalar", "标量/控制流水偏忙，竞争流水或主导证据不足", evidence
    return "unknown", "无单一流水显著主导，需核对依赖/分核/启动开销", evidence


def _lm_pmu_sample_diagnostics(samples):
    """Compact native-call checks that cannot be reconstructed from averages."""
    timed = [sample for sample in samples if type(sample.get("duration_ns")) is int and sample["duration_ns"] > 0]
    observed = bool(timed) and len(timed) == len(samples)
    total = sum(sample["duration_ns"] for sample in timed)
    short = sum(sample["duration_ns"] for sample in timed if sample["duration_ns"] <= 20000)
    comparable, gap = [], []
    for sample in timed:
        raw = sample.get("metrics", {})
        kind = _lm_pmu_core_kind(str(sample.get("core_type") or ""), raw)
        fields = {"aic": ("aicore_time_us",), "aiv": ("aiv_time_us",),
                  "mix": ("aicore_time_us", "aiv_time_us")}.get(kind, ())
        times = [raw.get(field) for field in fields]
        if not times or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in times):
            continue
        comparable.append(sample)
        active = [value for value in times if value > 0]
        duration_us = sample["duration_ns"] / 1000
        if active and max(active) < .65 * duration_us and duration_us - max(active) > 3:
            gap.append(sample)
    comparable_ns = sum(sample["duration_ns"] for sample in comparable)
    gap_ns = sum(sample["duration_ns"] for sample in gap)
    joint = {}
    for core in ("aic", "aiv"):
        eligible = [sample for sample in timed if _lm_pmu_core_kind(
            str(sample.get("core_type") or ""), sample.get("metrics", {})) in (core, "mix")]
        native_ns = sum(sample["duration_ns"] for sample in eligible)
        known = [sample for sample in eligible if all(_lm_pmu_valid_ratio(sample.get("metrics", {}).get(field))
                 for field in _lm_pmu_required_metrics(core))]
        known_ns = sum(sample["duration_ns"] for sample in known)
        joint[core] = {"known_calls": len(known) if observed else None,
            "total_calls": len(eligible) if observed else None,
            "known_duration_ms": known_ns / 1e6 if observed else None,
            "total_duration_ms": native_ns / 1e6 if observed else None,
            "duration_coverage": known_ns / native_ns if observed and native_ns else None}
    return {"scope": "unique_native_whole_calls", "per_call_checks_observed": observed,
        "total_calls": len(timed) if observed else None, "total_duration_ms": total / 1e6 if observed else None,
        "short_call_threshold_us": 20, "short_duration_share": short / total if observed else None,
        "core_time_comparable_duration_share": comparable_ns / total if observed else None,
        "core_time_gap_duration_share": gap_ns / total if observed and comparable else None,
        "core_time_gap_checks_observed": observed and bool(comparable),
        "pipeline_joint_coverage": joint}


def _lm_operator_pmu_bound(member, metrics, coverage, samples, *, sample_diagnostics=None):
    label = " ".join(str(member.get(field) or "") for field in ("name", "op_type", "task_type")).upper()
    result = {"code": "unknown", "label": "PMU证据不足，bound未知", "confidence": "低", "evidence": [],
        "evidence_level": "insufficient_evidence", "bound_verified": False,
        "scope": "native_whole_call_pipeline_screening", "required_metrics": [], "missing_metrics": [],
        "pipeline_coverage": {}, "caveats": [
            "高ratio仅筛选流水活动候选；未结合工作量、实际搬运量、硬件上限及依赖证明算子bound。",
            "流水可重叠；比例不可相加，MAC活动比例不是MFU，MTE2活动比例不是HBM带宽利用率。",
            "未核实具体芯片拓扑；MTE1为片内供数候选、Fixpipe为结果搬运/随路处理，MTE3通路随架构和指令变化。"]}
    evidence = result["evidence"]
    if re.search(r"MOEDISTRIBUTE|HCCL|ALLTOALL|ALLGATHER|ALLREDUCE|REDUCESCATTER|SENDRECV", label):
        result.update(code="communication_mixed", label="通信/路由/同步复合任务，PMU不能拆出通信瓶颈", evidence_level="not_applicable")
        evidence.append("需结合跨rank时间线和通信明细；不能由MAC低推断HBM或CPU瓶颈")
        return result
    if member.get("record_kind") == "synchronization_control":
        result.update(code="synchronization_control", label="同步/控制任务，计算搬运bound不适用", evidence_level="not_applicable")
        return result
    kinds = {_lm_pmu_core_kind(str(sample.get("core_type") or ""), sample.get("metrics", {})) for sample in samples}
    if not kinds or kinds == {"unknown"}:
        raw = {field: value["value"] for field, value in metrics.items()
               if isinstance(value, dict) and _lm_pmu_valid_ratio(value.get("value"))}
        kinds.add(_lm_pmu_core_kind(str(member.get("task_type") or ""), raw))
    if kinds == {"aicpu"}:
        result.update(code="aicpu", label="AICPU任务，AIC/AIV流水不能判断服务器CPU瓶颈", evidence_level="not_applicable")
        return result
    cores = set()
    if "mix" in kinds or "aic" in kinds:
        cores.add("aic")
    if "mix" in kinds or "aiv" in kinds:
        cores.add("aiv")
    directions = [(core, *_lm_pmu_pipeline_direction(core, metrics)) for core in sorted(cores)]
    for field, title in (("aicore_time_us", "AIC核内时间"), ("aiv_time_us", "AIV核内时间")):
        if field in metrics:
            evidence.append(title + "=" + format(metrics[field]["value"], ".3f") + "μs（整调用Duration加权；非互斥墙钟时间）")
    for core, _, message, values in directions:
        evidence.append(core.upper() + "：" + message + ("；" + "，".join(values) if values else ""))
    usable = [(core, code, message) for core, code, message, _ in directions if code != "unknown"]
    if len(usable) == 1:
        core, code, message = usable[0]
        result.update(code=core + "_" + code, label=core.upper() + " " + message)
    elif usable:
        result.update(code="mixed_core", label="AIC/AIV联合任务：" + "；".join(core.upper() + " " + message for core, _, message in usable))
        evidence.append("AIC与AIV的比例分母不同，不能直接相加或凭比例比较谁决定总时长")
    elif directions and any(value["value"] > 0 for field, value in metrics.items() if field.endswith("_ratio")):
        result["label"] = "流水无明确主导，需查依赖/分核/调度，bound待确认"
    if usable:
        result["confidence"] = "中"
        result["evidence_level"] = "pipeline_screening"
    diagnostics = sample_diagnostics if isinstance(sample_diagnostics, dict) else _lm_pmu_sample_diagnostics(samples)
    relevant = []
    for core in sorted(cores):
        required = _lm_pmu_required_metrics(core)
        optional = ["aic_mte3_ratio"] if core == "aic" else []
        observed = [field for field in required + optional if isinstance(metrics.get(field), dict)
                    and _lm_pmu_valid_ratio(metrics[field].get("value"))]
        missing = [field for field in required if field not in observed]
        coverage_by_metric = {field: (metrics[field].get("duration_coverage") if field in observed else None)
                              for field in required + [field for field in optional if field in observed]}
        low = [field for field in observed if not _lm_pmu_valid_ratio(metrics[field].get("duration_coverage"))
               or metrics[field]["duration_coverage"] < .8]
        joint = (diagnostics.get("pipeline_joint_coverage") or {}).get(core) or {}
        joint_ratio = joint.get("duration_coverage")
        result["pipeline_coverage"][core] = {"required_metrics": required, "observed_metrics": observed,
            "missing_metrics": missing, "low_coverage_metrics": low, "duration_coverage": coverage_by_metric,
            "joint_duration_coverage": joint_ratio, "joint_known_calls": joint.get("known_calls"),
            "joint_total_calls": joint.get("total_calls"),
            "complete": not missing and not low and _lm_pmu_valid_ratio(joint_ratio) and joint_ratio >= .8}
        result["required_metrics"].extend(required)
        result["missing_metrics"].extend(missing)
        relevant.extend(observed)
        if missing:
            evidence.append(core.upper() + " 必需竞争流水未采齐：" + ", ".join(missing) + "；缺失值未补0")
            result["confidence"] = "低"
        if not _lm_pmu_valid_ratio(joint_ratio):
            evidence.append(core.upper() + " 缺少同次调用联合流水覆盖证据，不能从各列均值恢复")
            result["confidence"] = "低"
        elif joint_ratio < .8:
            evidence.append(core.upper() + " 必需流水在同次调用的联合Duration覆盖不足80%")
            result["confidence"] = "低"
    if (not _lm_pmu_valid_ratio(coverage.get("duration_coverage")) or coverage["duration_coverage"] < .8
            or any(not _lm_pmu_valid_ratio(metrics[field].get("duration_coverage"))
                   or metrics[field]["duration_coverage"] < .8 for field in relevant)):
        evidence.append("PMU已知样本Duration覆盖不足80%；缺失指标未补0")
        result["confidence"] = "低"
    if diagnostics.get("per_call_checks_observed") is not True:
        evidence.append("未保留真实单次调用检查；短任务占比及联合采样不能由聚合均值反推")
        result["confidence"] = "低"
    short = diagnostics.get("short_duration_share")
    if _lm_pmu_valid_ratio(short) and short >= .5:
        evidence.append("至少半数耗时来自≤20μs短任务，启动/调度/响应开销需单独核对")
        result["confidence"] = "低"
    elif not _lm_pmu_valid_ratio(short):
        result["caveats"].append("短调用Duration占比未知；不能由平均Duration推断全部调用均为长任务。")
        result["confidence"] = "低"
    gap = diagnostics.get("core_time_gap_duration_share")
    if diagnostics.get("core_time_gap_checks_observed") is True and _lm_pmu_valid_ratio(gap) and gap >= .5:
        result.update(code="task_core_time_gap", label="任务跨度显著大于核内时间，需查调度/分核不均/同步", confidence="低",
                      evidence_level="task_core_time_discrepancy")
        evidence.append("aicore_time/aiv_time是按分核周期推导的时间，并非任务Duration；差值不能直接归因等待或CPU")
    elif diagnostics.get("core_time_gap_checks_observed") is not True:
        evidence.append("核内时间未覆盖真实调用，任务/核内时差检查保持未知；不从均值相减归因")
    ranges = [(metrics[field].get("min"), metrics[field].get("max")) for field in relevant]
    if any(_lm_pmu_valid_ratio(left) and _lm_pmu_valid_ratio(right) and right - left >= .35
           for left, right in ranges):
        evidence.append("同指纹调用的流水比例差异≥35个百分点，均值可能掩盖不同执行状态")
        result["confidence"] = "低"
    elif any(not _lm_pmu_valid_ratio(left) or not _lm_pmu_valid_ratio(right) for left, right in ranges):
        result["caveats"].append("部分流水缺少调用分布范围，不能从均值恢复同指纹波动。")
    if coverage.get("clipped_calls"):
        evidence.append("存在跨父阶段裁剪：本表引用整次调用PMU，并非该阶段局部测量")
    return result


def _lm_operator_pmu_summary(member, observations):
    # The same physical call can be encountered in two adjacent reference
    # layers/stages. Deduplicate before weighting by its original Duration.
    unique = {}
    for item in observations:
        if item["identity"] not in unique:
            unique[item["identity"]] = dict(item)
        else:
            unique[item["identity"]]["clipped"] |= item["clipped"]
    samples = list(unique.values())
    total_ns = sum(sample["duration_ns"] for sample in samples)
    known = [sample for sample in samples if sample["metrics"]]
    known_ns = sum(sample["duration_ns"] for sample in known)
    coverage = {"known_calls": len(known), "total_calls": len(samples),
                "known_duration_ms": known_ns / 1e6, "total_duration_ms": total_ns / 1e6,
                "duration_coverage": known_ns / total_ns if total_ns else 0.,
                "clipped_calls": sum(sample["clipped"] for sample in samples),
                "invalid_calls": sum(bool(sample["invalid_fields"]) for sample in samples)}
    metrics = {}
    for field in _A_PMU_FIELDS:
        available = [sample for sample in samples if field in sample["metrics"]]
        if not available:
            continue
        duration_ns = sum(sample["duration_ns"] for sample in available)
        if not duration_ns:
            continue
        values = [sample["metrics"][field] for sample in available]
        metrics[field] = {"value": math.fsum(sample["metrics"][field] * (sample["duration_ns"] / duration_ns) for sample in available),
            "unit": _A_PMU_FIELDS[field], "known_calls": len(available), "total_calls": len(samples),
            "known_duration_ms": duration_ns / 1e6, "total_duration_ms": total_ns / 1e6,
            "duration_coverage": duration_ns / total_ns if total_ns else 0., "min": min(values), "max": max(values)}
    diagnostics = _lm_pmu_sample_diagnostics(samples)
    for field, metric in metrics.items():
        if field in _A_PMU_FIELD_INFO:
            metric["field_info"] = dict(_A_PMU_FIELD_INFO[field])
        # Amount/work counters need arithmetic call statistics. A sum of
        # bandwidth rates (for example GB/s) is not an amount of traffic.
        if _A_PMU_FIELDS[field] not in ("ratio", "us", "cycles", "count") and "/" not in _A_PMU_FIELDS[field]:
            values = [sample["metrics"][field] for sample in samples if field in sample["metrics"]]
            try:
                amount_sum = math.fsum(values)
            except OverflowError:
                amount_sum = None
            metric.update(sample_sum=amount_sum, sample_mean=math.fsum(value / len(values) for value in values),
                          sample_aggregation="arithmetic_over_known_whole_calls")
            if amount_sum is None:
                metric["sample_statistics_status"] = "sum_overflow; original finite values and mean retained"
    return {"metrics": metrics, "coverage": coverage, "sample_diagnostics": diagnostics,
            "bound": _lm_operator_pmu_bound(member, metrics, coverage, samples, sample_diagnostics=diagnostics),
            "scope_note": _LM_PMU_NOTE, "sources": _LM_PMU_SOURCES,
            "core_types": sorted({sample["core_type"] for sample in samples if sample["core_type"]}),
            "aggregation": "native_whole_call_duration_weighted",
            "heuristics": "必需竞争流水齐全后才筛选主导候选：计算≥90%且领先搬运≥10个百分点；搬运≥75%且领先计算≥15个百分点；仍须核对Scalar、联合采样与单次诊断，非硬件bound认证"}


def _lm_operator_member(task, time_index):
    values = tuple(getattr(task, field, None if field in ("stream_id", "task_type") else "")
                   for field in _LM_OPERATOR_FIELDS)
    # Missing export metadata is unknown, not grounds to discard a timed task.
    values = tuple(None if value is None else str(value) for value in values)
    cache = getattr(time_index, "_operator_members", None)
    if cache is None:
        cache = time_index._operator_members = {}
    if values not in cache:
        key = "op_" + hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()
        member = dict(zip(_LM_OPERATOR_FIELDS, values))
        label = re.sub(r"[^A-Z0-9]", "", " ".join(str(member.get(field) or "")
                             for field in ("name", "op_type", "task_type")).upper())
        member.update(key=key, record_kind=("synchronization_control" if any(token in label for token in
            ("EVENTWAIT", "EVENTRECORD", "NOTIFYWAIT", "NOTIFYRECORD", "CONDITIONSQE",
             "STREAMWAITEVENT", "SYNCHRONIZE")) else "device_record"))
        cache[values] = member
    return cache[values]


def _lm_operator_example(task, start, end, scope):
    return {**scope, "row_index": getattr(task, "row_index", None),
            "row_indices": list(getattr(task, "row_indices", [getattr(task, "row_index", None)])),
            "start_ns": str(start), "end_ns": str(end), "clip_start_ns": str(start), "clip_end_ns": str(end),
            "duration_ns": end - start, "task_start_ns": str(task.start_ns), "task_end_ns": str(task.end_ns)}


def _lm_operator_layer(layer, time_index, scope):
    """Scan one complete HC layer once; keep native calls without stage sweeps."""
    result = {"layer": layer["layer"], "status": "UNAVAILABLE", "reason": None, "kernels": {}}
    try:
        left, right = _lm_exact_ns(layer["start_ns"]), _lm_exact_ns(layer["end_ns"])
        if right <= left:
            raise ValueError("operator layer has nonpositive bounds")
        for task in time_index.overlapping(left, right):
            a, b = max(left, _lm_exact_ns(task.start_ns)), min(right, _lm_exact_ns(task.end_ns))
            if b <= a:
                continue
            member = _lm_operator_member(task, time_index)
            kernel = result["kernels"].setdefault(member["key"], {"member": member, "durations_ns": [],
                "example": _lm_operator_example(task, a, b, scope), "pmu_observations": []})
            kernel["durations_ns"].append(b - a)
            kernel["pmu_observations"].append(_lm_operator_pmu_observation(task, a, b, scope))
        result["status"] = "MATCHED"
    except (ValueError, KeyError, TypeError, ArithmeticError) as error:
        result.update(reason=str(error), kernels={})
    return result


def _lm_operator_source_means(source_rounds):
    """Whole-layer source hotspots, normalized over every reference layer-round."""
    output = {}
    keys = {key for cycle in source_rounds for key in cycle.get("class_operator_values", {})}
    for group in sorted(keys):
        samples = [cycle.get("class_operator_values", {}).get(group, []) for cycle in source_rounds]
        references = [sample.get("layer") for sample in samples[0]]
        item = {"role": group[0], "attention": group[1], "status": "UNAVAILABLE", "reason": None,
                "note": _LM_OPERATOR_NOTE, "kernels": [], "reference_layers": references,
                "rounds": len(source_rounds), "layer_round_samples": None}
        output[group] = item
        try:
            if not references or any([sample.get("layer") for sample in cycle] != references for cycle in samples):
                raise ValueError("operator references disagree with retained layers/rounds")
            evidence = [sample for cycle in samples for sample in cycle]
            if any(sample.get("status") != "MATCHED" for sample in evidence):
                raise ValueError(next(sample.get("reason") or "whole-layer operator evidence unavailable"
                                      for sample in evidence if sample.get("status") != "MATCHED"))
            denominator, kernels = len(evidence), {}
            for sample in evidence:
                for key, kernel in sample["kernels"].items():
                    combined = kernels.setdefault(key, {"member": kernel["member"], "durations_ns": [],
                        "example": kernel["example"], "pmu_observations": []})
                    combined["durations_ns"].extend(kernel["durations_ns"])
                    combined["pmu_observations"].extend(kernel.get("pmu_observations", []))
            item["kernels"] = [dict(kernel["member"],
                calls_mean=len(kernel["durations_ns"]) / denominator,
                kernel_sum_ms=sum(kernel["durations_ns"]) / denominator / 1e6,
                duration_mean_ms=statistics.fmean(kernel["durations_ns"]) / 1e6,
                duration_p90_ms=quantile(kernel["durations_ns"], .9) / 1e6,
                example=kernel["example"], pmu=_lm_operator_pmu_summary(kernel["member"], kernel["pmu_observations"]))
                for kernel in kernels.values()]
            item["kernels"].sort(key=lambda row: (-row["kernel_sum_ms"], row["key"]))
            item.update(status="MATCHED", layer_round_samples=denominator)
        except (ValueError, KeyError, TypeError, ArithmeticError) as error:
            item["reason"] = str(error)
    return output


def _lm_source_layer_stages(layer, tasks, starts, native, *, time_index=None, round_id=None, rank=None, model=None):
    """Optional stage evidence, without changing the parent layer estimator."""
    entry = {"layer": layer["layer"], "status": "UNAVAILABLE", "reason": None,
             "note": None, "stage_rows": []}
    try:
        left, right = _lm_exact_ns(layer["start_ns"]), _lm_exact_ns(layer["end_ns"])
        inside = tasks[bisect.bisect_left(starts, left):bisect.bisect_left(starts, right)]
        stages = layer_stage_plan(layer, inside)
        if (len(stages) != len(_LM_TARGET_STAGE_KEYS)
                or tuple(row["stage_key"] for row in stages) != _LM_TARGET_STAGE_KEYS
                or any(row["status"] != "MATCHED" for row in stages)):
            raise ValueError("; ".join(row.get("reason") or "native stage anchors unavailable" for row in stages
                                       if row.get("status") != "MATCHED") or "native stages unavailable")
        cursor = left
        for row in stages:
            a, b = _lm_exact_ns(row["start_ns"]), _lm_exact_ns(row["end_ns"])
            if a != cursor or b < a or row["duration_ns"] != b - a:
                raise ValueError("reference stage intervals are not an exclusive continuous partition")
            cursor = b
        if cursor != right or sum(row["duration_ns"] for row in stages) != right - left:
            raise ValueError("reference stages do not close to the source layer wall")
        experts = stages[_LM_TARGET_STAGE_KEYS.index("experts")]
        expert_left, expert_right = _lm_exact_ns(experts["start_ns"]), _lm_exact_ns(experts["end_ns"])
        named = [task for task in inside if _lm_gmm(task)]
        if any(task.start_ns < expert_left or task.end_ns > expert_right for task in named):
            raise ValueError("reference routed GMM is outside the experts substage")
        routed = native["routed_compute_ms"]
        if routed is not None:
            observed = _lm_union_ms((task.start_ns, task.end_ns) for task in named)
            if (not math.isclose(observed, routed, rel_tol=1e-12, abs_tol=1e-8)
                    or routed > experts["duration_ms"] + 1e-8):
                raise ValueError("reference routed GMM union conflicts with the experts substage")
        else:
            entry["note"] = ("源 routed_compute_ms 未识别，保持未知；仅在父估算允许的 TopK 不变条件下沿用零计算增量，"
                             "不把未知 GMM 耗时补零。")
        entry.update(status="MATCHED", stage_rows=[{"stage_key": row["stage_key"],
            "stage_order": row["stage_order"], "label": row["label"], "source_ms": row["duration_ms"]} for row in stages])
        # Auxiliary legacy evidence keeps the original complete preparation
        # window. The main stage table partitions it at HCPre.end instead.
        prepare_left = _lm_exact_ns(stages[0]["start_ns"])
        prepare_right = _lm_exact_ns(next(row for row in stages if row["stage_key"] == "attention_prepare")["end_ns"])
        try:
            entry["_attention_prepare"] = analyze_attention_prepare(
                (time_index if time_index is not None else ATimeIndex(tasks)).overlapping(
                    prepare_left, prepare_right),
                prepare_left, prepare_right,
                model=model, attention=layer["attention"],
                scope={"rank": rank, "round_id": round_id, "layer": layer["layer"]})
        except (ValueError, KeyError, TypeError, ArithmeticError) as error:
            entry["_attention_prepare"] = {"status": "UNAVAILABLE", "reason": str(error),
                "parent_wall_ns": None, "rows": []}
    except (ValueError, KeyError, TypeError, ArithmeticError) as error:
        entry["reason"] = str(error)
    return entry


def _lm_target_stage_breakdowns(classes, groups, cycle_ms, *, rounds=1, layer_samples=False):
    """Explain the existing target class means; never recompute cycle totals.

    A single round first averages its reference layers.  Rank results then
    average those round means, using the exact same retained rounds as the
    parent estimator. Only native D/C/GMM deltas change the source spans.
    Stored legacy ten-stage inputs keep their original unsplit preparation.
    """
    output = []
    for parent in classes:
        role, attention = parent["role"], parent["attention"]
        references = list(parent["reference_layers"])
        count = parent["target_layers"]
        entry = {"role": role, "attention": attention, "status": "UNAVAILABLE", "reason": None,
                 "note": "细分是父层估算的展开，已包含于目标周期；不得再次加到周期、TPOT 或吞吐。",
                 "reference_layers": references, "target_layers": count, "rounds": rounds,
                 "source_wall_ms": parent["wall_ms"], "target_wall_ms": parent["target_wall_ms"],
                 "target_total_ms": count * parent["target_wall_ms"], "stage_rows": []}
        try:
            samples = groups.get((role, attention), [])
            if layer_samples:
                if [row.get("layer") for row in samples] != references:
                    raise ValueError("native stage references are missing or disagree with parent reference_layers")
            elif len(samples) != rounds or any(row.get("reference_layers") != references for row in samples):
                raise ValueError("stage rounds/reference layers disagree with the retained parent estimate")
            if not samples or any(row.get("status") != "MATCHED" for row in samples):
                reasons = [row.get("reason") or "reference stage evidence unavailable" for row in samples
                           if row.get("status") != "MATCHED"]
                raise ValueError("; ".join(dict.fromkeys(reasons)) or "reference stage evidence unavailable")
            keys = tuple(row["stage_key"] for row in samples[0]["stage_rows"])
            if keys not in (_LM_TARGET_STAGE_KEYS, _LM_LEGACY_TARGET_STAGE_KEYS):
                raise ValueError("reference stage keys/order do not match a supported stage definition")
            for sample in samples:
                if tuple(row["stage_key"] for row in sample["stage_rows"]) != keys:
                    raise ValueError("reference stage schemas disagree across retained samples")
            delta_fields = {"dispatch": "dispatch_delta_ms", "combine": "combine_delta_ms",
                            "experts": "routed_compute_delta_ms"}
            rows = []
            for index, key in enumerate(keys):
                source_ms = statistics.fmean(_lm_number(sample["stage_rows"][index]["source_ms"], "source stage")
                                             for sample in samples)
                delta = parent[delta_fields[key]] if key in delta_fields else 0.
                target_ms = source_ms + delta
                if source_ms < 0 or not math.isfinite(target_ms) or target_ms < 0:
                    raise ValueError("source or target stage duration is invalid")
                total = count * target_ms
                rows.append({"stage_key": key, "stage_order": index + 1,
                             "label": samples[0]["stage_rows"][index]["label"],
                             "source_ms": source_ms, "delta_ms": delta, "target_ms": target_ms,
                             "target_total_ms": total, "cycle_share": total / cycle_ms})
            for field, expected in (("source_ms", parent["wall_ms"]), ("target_ms", parent["target_wall_ms"]),
                                    ("target_total_ms", entry["target_total_ms"])):
                if not math.isclose(math.fsum(row[field] for row in rows), expected, rel_tol=1e-12, abs_tol=1e-8):
                    raise ValueError("target stages do not close to parent " + field)
            if any(not 0 <= row["cycle_share"] <= 1 for row in rows):
                raise ValueError("target stage cycle share is outside the parent cycle")
            notes = list(dict.fromkeys(sample["note"].replace(entry["note"], "").strip()
                                      for sample in samples if sample.get("note")))
            notes = [note for note in notes if note]
            entry.update(status="MATCHED", stage_rows=rows)
            if keys == _LM_LEGACY_TARGET_STAGE_KEYS:
                entry["note"] += " 旧十阶段证据未单独拆分HCPre，保留原准备合并项，不推算拆分值。"
            if notes:
                entry["note"] += " " + " ".join(notes)
        except (ValueError, KeyError, TypeError, ArithmeticError) as error:
            entry["reason"] = str(error)
            entry["note"] += " 子段不可用时仍保留父层估算总量，不将未知子段补零。"
        output.append(entry)
    return output


def _lm_attention_prepare_source_means(source_rounds, rank):
    """Source-only functional groups; incomplete attribution never becomes zero."""
    keys = {key for cycle in source_rounds for key in cycle.get("class_stage_values", {})}
    output = []
    for key in sorted(keys):
        samples = [cycle.get("class_stage_values", {}).get(key, []) for cycle in source_rounds]
        references = [sample.get("layer") for sample in samples[0]]
        total = sum(len(cycle) for cycle in samples)
        group = {"role": key[0], "attention": key[1], "rank": rank,
            "status": "UNAVAILABLE", "reason": None, "reference_layers": references,
            "rounds": len(source_rounds), "layer_round_samples": total,
            "parent_wall_ms": None, "recorded_busy_ms": None, "uncovered_ms": None, "rows": [],
            "note": "源参考层×保留轮次均值；不乘目标层数或外推倍率。业务分支可重叠，kernel累计、各组并集和跨度均不能相加成父项。"
                    "仅全部样本确认归属才显示分组均值；同名算子不按次序猜测，融合kernel不拆内部耗时；未覆盖区间不直接命名为CPU或同步等待。"}
        output.append(group)
        try:
            if not references or any([sample.get("layer") for sample in cycle] != references for cycle in samples):
                raise ValueError("attention preparation references disagree with the source class")
            windows = [sample.get("_attention_prepare") for cycle in samples for sample in cycle]
            if any(not isinstance(window, dict) or window.get("parent_wall_ns") is None for window in windows):
                raise ValueError("source attention preparation boundaries or observations unavailable")
            if any(window.get("status") == "UNAVAILABLE" for window in windows):
                raise ValueError("; ".join(dict.fromkeys(window.get("reason") or "preparation unavailable"
                    for window in windows if window.get("status") == "UNAVAILABLE")))
            for target, field in (("parent_wall_ms", "parent_wall_ns"),
                                  ("recorded_busy_ms", "recorded_busy_ns"), ("uncovered_ms", "uncovered_ns")):
                group[target] = statistics.fmean(window[field] for window in windows) / 1e6
            if not math.isclose(group["parent_wall_ms"], group["recorded_busy_ms"] + group["uncovered_ms"],
                                rel_tol=1e-12, abs_tol=1e-8):
                raise ValueError("source attention preparation record coverage does not close")
            row_keys = list(dict.fromkeys(row["key"] for window in windows for row in window.get("rows") or []))
            for row_key in row_keys:
                observed = [next((row for row in window.get("rows") or [] if row["key"] == row_key), None)
                            for window in windows]
                present = [row for row in observed if row is not None]
                template = present[0]
                known = [row for row in present if row.get("status") == "MATCHED"
                         or row_key == "unassigned" and row.get("status") == "UNASSIGNED"]
                not_applicable = len(present) == total and all(row.get("status") == "NOT_APPLICABLE" for row in present)
                complete = len(known) == total
                row = {"key": row_key, "label": template["label"],
                    "status": "NOT_APPLICABLE" if not_applicable else "MATCHED" if complete else "UNKNOWN",
                    "reason": ("记录时长已知，业务归属未确认" if row_key == "unassigned" else None) if complete else "该层类型不适用" if not_applicable else
                              "归属证据仅确认 " + str(len(known)) + "/" + str(total) + " 个参考层轮样本，未推算全样本均值",
                    "function_entries": list(dict.fromkeys(entry for item in present for entry in item.get("function_entries") or [])),
                    "known_samples": len(known), "total_samples": total,
                    "kernel_count_mean": None, "kernel_sum_ms": None, "busy_union_ms": None, "span_ms": None}
                if complete:
                    row["kernel_count_mean"] = statistics.fmean(item["kernel_count"] for item in known)
                    for target, field in (("kernel_sum_ms", "kernel_sum_ns"), ("busy_union_ms", "busy_union_ns"),
                                          ("span_ms", "span_ns")):
                        row[target] = statistics.fmean(item[field] for item in known) / 1e6
                group["rows"].append(row)
            group["status"] = "MATCHED" if (group["rows"]
                and all(window.get("status") == "MATCHED" for window in windows)
                and all(row["status"] in ("MATCHED", "NOT_APPLICABLE") for row in group["rows"])) else "PARTIAL"
            if group["status"] == "PARTIAL":
                group["reason"] = "部分业务归属无法从现有记录唯一确认；已保留未归属记录及未知项"
        except (ValueError, KeyError, TypeError, ArithmeticError) as error:
            group["reason"] = str(error)
    return output


def _lm_source_round(cycle, tasks, starts, model, case, source_schedule, excluded, compute_required,
                     *, time_index=None, rank=None):
    start, end = _lm_exact_ns(cycle["start_ns"]), _lm_exact_ns(cycle["end_ns"])
    if end <= start:
        raise ValueError("layer-mean source cycle must have positive exact duration")
    duration = (end - start) / 1e6
    if not math.isclose(_lm_number(cycle["duration_ms"], "source cycle", True), duration, rel_tol=1e-12, abs_tol=1e-8):
        raise ValueError("source cycle duration disagrees with exact timestamps")
    layers = sorted(cycle["layers"], key=lambda value: _lm_exact_ns(value["start_ns"]))
    expected = [(role, number, attention) for role, number, attention, _ in source_schedule]
    observed = [(layer.get("role"), layer.get("layer"), layer.get("attention")) for layer in layers]
    if observed != expected:
        raise ValueError("layer-mean source schedule is missing, duplicated or inconsistent with model roles/attention")
    previous = start
    for layer in layers:
        left, right = _lm_exact_ns(layer["start_ns"]), _lm_exact_ns(layer["end_ns"])
        if not start <= left < right <= end or left < previous:
            raise ValueError("source HC layers overlap or cross the retained cycle")
        wall = (right - left) / 1e6
        if not math.isclose(_lm_number(layer["wall_ms"], "source HC wall", True), wall, rel_tol=1e-12, abs_tol=1e-8):
            raise ValueError("source HC wall disagrees with exact timestamps")
        previous = right
    time_index = time_index if time_index is not None else ATimeIndex(tasks)
    roles, class_values, evidence = {}, collections.defaultdict(list), []
    class_operator_values = collections.defaultdict(list)
    class_stage_values = collections.defaultdict(list)
    for role in ("main", "draft"):
        selected = [layer for layer in layers if layer["role"] == role]
        if not selected:
            raise ValueError("source chain missing for " + role)
        raw_wall = math.fsum((_lm_exact_ns(layer["end_ns"]) - _lm_exact_ns(layer["start_ns"])) / 1e6 for layer in selected)
        gaps, reference_gaps = [], []
        for left, right in zip(selected, selected[1:]):
            gap = (_lm_exact_ns(right["start_ns"]) - _lm_exact_ns(left["end_ns"])) / 1e6
            gaps.append(gap)
            if role != "main" or left["layer"] not in excluded and right["layer"] not in excluded:
                reference_gaps.append(gap)
        chain = (_lm_exact_ns(selected[-1]["end_ns"]) - _lm_exact_ns(selected[0]["start_ns"])) / 1e6
        if not math.isclose(raw_wall + math.fsum(gaps), chain, rel_tol=1e-12, abs_tol=1e-8):
            raise ValueError("source layer walls plus gaps do not close the " + role + " chain")
        roles[role] = {"source_layer_envelopes_ms": raw_wall, "source_chain_ms": chain,
                       "source_gap_ms": math.fsum(gaps), "source_gap_count": len(gaps),
                       "reference_gap_mean_ms": statistics.fmean(reference_gaps) if reference_gaps else 0.,
                       "reference_gap_count": len(reference_gaps), "source_layers": len(selected)}
        for layer in selected:
            if role == "main" and layer["layer"] in excluded:
                continue
            values, proof = _lm_native_layer(tasks, starts, layer, model, case["base_ep"], compute_required[role])
            class_values[(role, layer["attention"])].append((layer["layer"], values))
            class_operator_values[(role, layer["attention"])].append(_lm_operator_layer(
                layer, time_index, {"rank": rank, "round_id": cycle.get("round_id"),
                                    "role": role, "attention": layer["attention"], "layer": layer["layer"]}))
            class_stage_values[(role, layer["attention"])].append(_lm_source_layer_stages(
                layer, tasks, starts, values, time_index=time_index, round_id=cycle.get("round_id"), rank=rank, model=model))
            evidence.append({"round_id": cycle.get("round_id"), **proof})
    span_sum = math.fsum(value["source_chain_ms"] for value in roles.values())
    residual = duration - span_sum
    if residual < -1e-8:
        raise ValueError("source main/draft chains exceed the retained cycle")
    residual = max(0., residual)
    excluded_wall = math.fsum((_lm_exact_ns(layer["end_ns"]) - _lm_exact_ns(layer["start_ns"])) / 1e6
                             for layer in layers if layer["role"] == "main" and layer["layer"] in excluded)
    partition = {"source_cycle_ms": duration, "source_main_chain_ms": roles["main"]["source_chain_ms"],
                 "source_draft_chain_ms": roles["draft"]["source_chain_ms"],
                 "source_layer_envelopes_ms": math.fsum(value["source_layer_envelopes_ms"] for value in roles.values()),
                 "source_internal_gap_ms": math.fsum(value["source_gap_ms"] for value in roles.values()),
                 "cross_role_tail_residual_ms": residual, "residual_ms": residual,
                 "excluded_reference_layer_wall_ms": excluded_wall,
                 "partition_total_ms": span_sum + residual, "closed": True,
                 "scope": "all original source layer walls and same-role gaps plus cross-role/tail residual, each once; layer0 exclusion changes references only"}
    return {"round_id": cycle.get("round_id"), "source_cycle_ms": duration,
            "roles": roles, "class_values": class_values, "source_partition": partition,
            "compute_evidence": evidence, "class_operator_values": class_operator_values,
            "class_stage_values": class_stage_values}


def _lm_average_records(rounds, field, key_fields):
    groups = collections.defaultdict(list)
    for cycle in rounds:
        for row in cycle[field]:
            groups[tuple(row[key] for key in key_fields)].append(row)
    output = []
    for _, values in groups.items():
        row = dict(values[0])
        for key, value in row.items():
            if key == "samples":
                row[key] = sum(item[key] for item in values)
            elif type(value) in (int, float) and key not in ("target_layers", "source_layers", "source_gap_count", "reference_gap_count"):
                entries = [item[key] for item in values]
                row[key] = statistics.fmean(entries) if all(type(item) in (int, float) for item in entries) else None
        output.append(row)
    return output


def _lm_partition_mean(rounds):
    first = rounds[0]["source_partition"]
    return {key: statistics.fmean(cycle["source_partition"][key] for cycle in rounds)
            if type(value) in (int, float) else value for key, value in first.items()}


def _lm_source_summary(prepared):
    """Keep measured references available even if a target method is unavailable."""
    output = []
    for rank, source_rounds in prepared.items():
        rounds = []
        for source in source_rounds:
            classes = []
            for (role, attention), values in source["class_values"].items():
                classes.append({"role": role, "attention": attention,
                                "reference_layers": [number for number, _ in values], "samples": len(values),
                                **{key: (statistics.fmean(value[key] for _, value in values)
                                         if all(value[key] is not None for _, value in values) else None)
                                   for key in ("wall_ms", "dispatch_ms", "combine_ms", "routed_compute_ms")}})
            rounds.append({"round_id": source["round_id"], "source_cycle_ms": source["source_cycle_ms"],
                           "cycle_ms": None, "class_means": classes,
                           "role_details": [{"role": role, **values} for role, values in source["roles"].items()],
                           "source_partition": source["source_partition"]})
        output.append({"rank": rank, "rounds": rounds, "cycle_ms": None,
                       "source_cycle_ms": statistics.fmean(row["source_cycle_ms"] for row in rounds),
                       "class_means": _lm_average_records(rounds, "class_means", ("role", "attention")),
                       "role_details": _lm_average_records(rounds, "role_details", ("role",)),
                       "source_partition": _lm_partition_mean(rounds)})
    return output


def _lm_source_rank_selection(result, prepared=None):
    """Choose one captured source rank before either target communication model.

    This pure selector also works on exported JSON without rereading a CSV.
    Retained full-cycle durations are authoritative; prepared source durations
    only support internal callers without measurement records. Target cycles,
    per-component maxima and method-specific ranks are never selection inputs.
    """
    measurements = result.get("measurements")
    rows = []
    if measurements is not None:
        if not isinstance(measurements, list) or not measurements:
            raise ValueError("source-rank selection requires retained source measurements")
        for measured in measurements:
            rank, rounds = measured["rank"], measured["rounds"]
            if not isinstance(rank, str) or not rank.strip() or not isinstance(rounds, list) or not rounds:
                raise ValueError("source-rank selection requires named ranks with retained source rounds")
            durations = [_lm_number(cycle["duration_ms"], "retained source cycle", True) for cycle in rounds]
            rows.append({"rank": rank, "source_cycle_ms": statistics.fmean(durations), "rounds": len(rounds)})
    elif prepared is not None:
        for rank, rounds in prepared.items():
            if not isinstance(rank, str) or not rank.strip() or not rounds:
                raise ValueError("source-rank selection requires named ranks with prepared source rounds")
            durations = [_lm_number(cycle["source_cycle_ms"], "prepared source cycle", True) for cycle in rounds]
            rows.append({"rank": rank, "source_cycle_ms": statistics.fmean(durations), "rounds": len(rounds)})
    if not rows or len({row["rank"] for row in rows}) != len(rows):
        raise ValueError("source-rank selection requires unique captured source ranks")
    captures = result.get("captures")
    if captures is not None:
        order = [capture["rank"] for capture in captures]
        if len(order) != len(set(order)) or set(order) != {row["rank"] for row in rows}:
            raise ValueError("source-rank selection capture and measurement rank identities disagree")
        lookup = {row["rank"]: row for row in rows}
        rows = [lookup[rank] for rank in order]
    selected = max(rows, key=lambda row: row["source_cycle_ms"])
    source = result.get("source")
    source = source if isinstance(source, dict) else {}
    aggregate = source.get("aggregate")
    aggregate = aggregate if isinstance(aggregate, dict) else {}
    if aggregate.get("selected_rank") is not None and aggregate["selected_rank"] != selected["rank"]:
        raise ValueError("source aggregate rank disagrees with retained source-cycle rank selection")
    if aggregate.get("cycle_ms") is not None and not math.isclose(
            _lm_number(aggregate["cycle_ms"], "source aggregate cycle", True), selected["source_cycle_ms"],
            rel_tol=1e-12, abs_tol=1e-8):
        raise ValueError("source aggregate cycle disagrees with retained source-cycle rank selection")
    if prepared is not None:
        if set(prepared) != {row["rank"] for row in rows}:
            raise ValueError("prepared and measured source-rank identities disagree")
        for row in rows:
            rounds = prepared[row["rank"]]
            durations = [_lm_number(cycle["source_cycle_ms"], "prepared source cycle", True) for cycle in rounds]
            if len(rounds) != row["rounds"] or not math.isclose(statistics.fmean(durations), row["source_cycle_ms"],
                    rel_tol=1e-12, abs_tol=1e-8):
                raise ValueError("prepared and retained source-cycle means disagree for " + row["rank"])
    config = result.get("config")
    config = config if isinstance(config, dict) else {}
    expected = config.get("expected_ranks", aggregate.get("expected_ranks"))
    expected = expected if type(expected) is int and expected > 0 else None
    complete = None if expected is None else len(rows) == expected
    if config.get("_rank_coverage_complete") is False or aggregate.get("rank_coverage_complete") is False:
        complete = False
    cards, chips = config.get("source_devices"), config.get("source_chips_per_card", 1)
    if type(cards) is int and cards > 0 and type(chips) is int and chips > 0 and expected != cards * chips:
        complete = False
    return {"policy": "max_of_captured_rank_mean_source_cycle",
            "basis": "retained_source_full_cycle_before_extrapolation", "status": "SELECTED",
            "selected_rank": selected["rank"], "selected_source_cycle_ms": selected["source_cycle_ms"],
            "tie_break": "first_source_input_rank", "scope": "captured_ranks_only",
            "captured_ranks": len(rows), "captured_rank_names": [row["rank"] for row in rows],
            "expected_ranks": expected, "rank_coverage_complete": complete, "per_rank": rows,
            "scope_note": "Maximum among captured source ranks only; incomplete coverage does not establish the full-system slowest rank."}


def _lm_estimate_method(result, prepared, shapes, target_schedule, communication, method_id, excluded,
                        operator_cache=None, rank_selection=None):
    config = result["config"]
    selection = rank_selection if rank_selection is not None else _lm_source_rank_selection(result, prepared)
    target_counts = collections.Counter((role, attention) for role, _, attention, _ in target_schedule)
    per_rank, all_details, all_evidence = [], [], []
    for rank, source_rounds in prepared.items():
        rounds = []
        for source in source_rounds:
            classes, details = [], []
            for (role, attention), count in target_counts.items():
                values = source["class_values"].get((role, attention))
                if not values:
                    raise ValueError("no retained reference layer for " + role + "/" + attention)
                mean = {key: (statistics.fmean(item[key] for _, item in values)
                              if all(item[key] is not None for _, item in values) else None)
                        for key in ("wall_ms", "dispatch_ms", "combine_ms", "routed_compute_ms")}
                kratio = shapes[role]["target"]["num_experts_per_tok"] / shapes[role]["source"]["num_experts_per_tok"]
                factors = communication["multipliers"][role]
                row = {"role": role, "attention": attention, "reference_layers": [number for number, _ in values],
                       "samples": len(values), "target_layers": count, **mean}
                delta = 0.
                for component, multiplier in (("dispatch", factors["dispatch"]), ("combine", factors["combine"]),
                                              ("routed_compute", kratio)):
                    factor = _lm_number(multiplier, component + " multiplier", True)
                    extra = communication.get("extra_ms_per_call", 0.) if component in ("dispatch", "combine") else 0.
                    source_ms = mean[component + "_ms"]
                    if source_ms is None:
                        if component != "routed_compute" or factor != 1:
                            raise ValueError("missing source component for a nonidentity target delta: " + component)
                        change, target_ms = 0., None
                    else:
                        change, target_ms = source_ms * (factor - 1) + extra, source_ms * factor + extra
                    row[component + "_target_ms"] = target_ms
                    row[component + "_delta_ms"] = change
                    delta += change
                    details.append({"rank": rank, "round_id": source["round_id"], "role": role, "attention": attention,
                                    "class_key": role + "_" + attention, "reference_layers": row["reference_layers"],
                                    "component": component, "target_layers": count, "source_ms": source_ms,
                                    "target_ms": target_ms, "delta_ms": change, "weighted_delta_ms": count * change,
                                    "multiplier": factor, "extra_ms_per_call": extra,
                                    "formula": f"{count} * (source_ms * ({factor}-1) + {extra})",
                                    "status": LAYER_MEAN_STATUS, "basis": "layer_type_mean_and_explicit_scaling_assumption"})
                row["target_wall_ms"] = _lm_number(mean["wall_ms"] + delta, "target layer wall", True)
                classes.append(row)
            roles = []
            for role in ("main", "draft"):
                source_role = source["roles"][role]
                target_layers = sum(count for (name, _), count in target_counts.items() if name == role)
                added = target_layers - source_role["source_layers"]
                if added < 0 or added and not source_role["reference_gap_count"]:
                    raise ValueError("depth reduction or missing same-role reference gaps for " + role)
                class_rows = [row for row in classes if row["role"] == role]
                target_wall = math.fsum(row["target_layers"] * row["target_wall_ms"] for row in class_rows)
                added_gap = added * source_role["reference_gap_mean_ms"]
                target_gap = source_role["source_gap_ms"] + added_gap
                roles.append({"role": role, **source_role, "target_layers": target_layers, "added_layers": added,
                              "target_layer_envelopes_ms": target_wall, "added_gap_ms": added_gap,
                              "target_gap_ms": target_gap, "target_chain_ms": target_wall + target_gap,
                              "dispatch_delta_ms": math.fsum(row["target_layers"] * row["dispatch_delta_ms"] for row in class_rows),
                              "combine_delta_ms": math.fsum(row["target_layers"] * row["combine_delta_ms"] for row in class_rows),
                              "routed_mlp_delta_ms": math.fsum(row["target_layers"] * row["routed_compute_delta_ms"] for row in class_rows)})
            by_role = {row["role"]: row for row in roles}
            residual = source["source_partition"]["residual_ms"]
            breakdown = [{"key": role + suffix, "label": label, "value_ms": by_role[role][field]}
                         for role, suffix, label, field in (
                             ("main", "_layer_envelopes", "主模型按类型均值外推的层区间", "target_layer_envelopes_ms"),
                             ("main", "_internal_gaps", "主模型层间衔接区间", "target_gap_ms"),
                             ("draft", "_layer_envelopes", "草稿按自身SWA均值估算的层区间", "target_layer_envelopes_ms"),
                             ("draft", "_internal_gaps", "草稿层间衔接区间", "target_gap_ms"))]
            breakdown.append({"key": "residual_once", "label": "轮次剩余区间：主草稿切换及尾部（保留一次）", "value_ms": residual})
            cycle = _lm_number(math.fsum(row["target_chain_ms"] for row in roles) + residual, "target layer-mean cycle", True)
            if not math.isclose(math.fsum(item["value_ms"] for item in breakdown), cycle, rel_tol=1e-12, abs_tol=1e-8):
                raise ValueError("layer-mean target decomposition does not close")
            rounds.append({"round_id": source["round_id"], "source_cycle_ms": source["source_cycle_ms"],
                           "cycle_ms": cycle, "class_means": classes, "role_details": roles,
                           "source_partition": source["source_partition"], "breakdown": breakdown,
                           "detail_rows": details,
                           "target_stage_breakdowns": _lm_target_stage_breakdowns(classes,
                               source.get("class_stage_values", {}), cycle, layer_samples=True)})
            all_evidence.extend({"rank": rank, **proof} for proof in source["compute_evidence"])
        rank_details = _lm_average_records(rounds, "detail_rows", ("role", "attention", "component"))
        for row in rank_details:
            row.pop("round_id", None)
            row["rounds_averaged"] = len(rounds)
        all_details.extend(rank_details)
        per_rank.append({"rank": rank, "rounds": rounds, "detail_rows": rank_details,
                         "source_cycle_ms": statistics.fmean(cycle["source_cycle_ms"] for cycle in rounds),
                         "cycle_ms": statistics.fmean(cycle["cycle_ms"] for cycle in rounds),
                         "class_means": _lm_average_records(rounds, "class_means", ("role", "attention")),
                         "role_details": _lm_average_records(rounds, "role_details", ("role",)),
                         "source_partition": _lm_partition_mean(rounds),
                         "breakdown": _lm_average_records(rounds, "breakdown", ("key",))})
        stage_groups = collections.defaultdict(list)
        for source_round in rounds:
            for group in source_round["target_stage_breakdowns"]:
                stage_groups[(group["role"], group["attention"])].append(group)
        per_rank[-1]["target_stage_breakdowns"] = _lm_target_stage_breakdowns(
            per_rank[-1]["class_means"], stage_groups, per_rank[-1]["cycle_ms"], rounds=len(rounds))
    if not per_rank:
        raise ValueError("no source ranks/rounds for layer-mean estimation")
    selected_rows = [row for row in per_rank if row["rank"] == selection["selected_rank"]]
    if len(selected_rows) != 1:
        raise ValueError("shared source-selected rank is missing from target estimates")
    selected, = selected_rows
    if not math.isclose(selected["source_cycle_ms"], selection["selected_source_cycle_ms"], rel_tol=1e-12, abs_tol=1e-8):
        raise ValueError("shared source-selected cycle disagrees with its target estimate source")
    operator_cache = operator_cache if operator_cache is not None else {}
    if selected["rank"] not in operator_cache:
        operator_cache[selected["rank"]] = _lm_operator_source_means(prepared[selected["rank"]])
    hotspots = list(operator_cache[selected["rank"]].values())
    prepare_key = ("attention_prepare", selected["rank"])
    if prepare_key not in operator_cache:
        operator_cache[prepare_key] = _lm_attention_prepare_source_means(prepared[selected["rank"]], selected["rank"])
    preparation = operator_cache[prepare_key]
    cards, dp, bs = (config.get(key) for key in ("target_devices", "target_dp", "bs"))
    chips = config.get("target_chips_per_card", 1)
    if any(type(value) is not int or value <= 0 for value in (cards, dp, bs, chips)):
        raise ValueError("layer-mean target physical cards/chips/DP/BS must be explicit positive integers")
    if max(dp, config["target_ep"]) > cards * chips:
        raise ValueError("target DP/EP exceeds declared physical-card participating chip budget")
    neff = _lm_number(config.get("effective_tokens_per_round"), "configured effective output tokens", True)
    if not 1 <= neff <= 1 + config["draft_tokens"]:
        raise ValueError("configured effective output length is outside [1,S+1]")
    for rank in per_rank:
        for row in rank["rounds"] + [rank]:
            row.update(per_device_tokens_s=1000 * bs * dp * neff / (row["cycle_ms"] * cards),
                       global_tokens_s=1000 * bs * dp * neff / row["cycle_ms"], tpot_ms=row["cycle_ms"] / neff)
    opaque = sum(proof["logical_expert_axis_matches"] < proof["matched_calls"] for proof in all_evidence)
    warnings = ["HC_MARKER_LAYER_WALL_PROXY_NOT_COMPLETE_PYTHON_OWNERSHIP",
                "HASH_NORMAL_POOLED_BY_ATTENTION_KIND",
                "ADDED_LAYER_GAP_MEAN_AND_CROSS_ROLE_TAIL_STATIONARITY_ASSUMED",
                "ROUTER_EXPERT_WIDTH_TARGET_DELTA_NOT_MODELED"]
    if opaque:
        warnings.append("PACKED_OR_OPAQUE_GMM_SHAPES: native names and routed phase used in " + str(opaque) + " reference layers")
    missing_compute = sum(not proof["matched_calls"] for proof in all_evidence)
    if missing_compute:
        warnings.append("ROUTED_GMM_UNMEASURED_UNCHANGED_TOPK: source/target compute metrics remain unknown; zero modeled delta follows from unchanged TopK only")
    method = {"id": method_id, "name": LAYER_MEAN_METHOD_NAMES[method_id],
            "status": LAYER_MEAN_STATUS, "reasons": [], "assumptions": _lm_method_assumptions(method_id), "warnings": warnings,
            "cycle_ms": selected["cycle_ms"], "per_device_tokens_s": selected["per_device_tokens_s"],
            "global_tokens_s": selected["global_tokens_s"], "tpot_ms": selected["tpot_ms"],
            "source_cycle_ms": selected["source_cycle_ms"], "selected_rank": selected["rank"],
            "source_rank": selected["rank"], "rank_selection": selection,
            "aggregation": "per_round_layer_type_means_on_shared_source_cycle_rank",
            "per_rank": per_rank, "class_means": selected["class_means"], "role_details": selected["role_details"],
            "operator_hotspots": hotspots, "target_stage_breakdowns": selected["target_stage_breakdowns"],
            "attention_prepare_breakdowns": preparation,
            "source_partition": selected["source_partition"], "breakdown": selected["breakdown"],
            "detail_rows": all_details, "compute_evidence": all_evidence, "communication": communication, "comm_model": communication,
            "compute_coverage": {"reference_layer_calls": len(all_evidence),
                                 "matched_reference_layers": len(all_evidence) - missing_compute,
                                 "unmatched_reference_layers": missing_compute,
                                 "missing_metric_policy": "None, never zero source cost; zero delta permitted only for unchanged TopK"},
            "reference_policy": {"exclude_main_layers": sorted(excluded), "grouping": "role+attention, hash/normal pooled"},
            "formula": "R=NHCA*mean(Wmain_HCA+delta)+NCSA*mean(Wmain_CSA+delta)+Ndraft*mean(Wdraft_SWA+delta)+source_main_gaps+Nadded_main*mean(reference_main_gaps)+source_draft_gaps+U; U=Rsource-source_main_chain-source_draft_chain; delta=D*(mD-1)+C*(mC-1)+GMM*(Ktarget/Ksource-1)+2*extra_ms_per_call; extra_ms_per_call=" + str(communication.get("extra_ms_per_call", 0.)) + "ms (one fixed addition per Dispatch/Combine target call)"}
    return _lm_method3_metadata(method) if method_id == "method3" else method


def _attach_layer_mean_estimates(report, read_capture, schedule_fn, shapes_fn, comm_fn):
    """Old per-role/attention layer means, with explicit measurement/closure guards.

    Complete-owner flags and component calibration declarations are not inputs
    to this model. Actual missing native tasks, contradictory shapes/topology,
    or unavailable historical communication values are reported as unavailable.
    """
    for result in report["cases"]:
        cached = result.pop('_prepared_layer_means', None)
        methods, prepared, coverage_warnings = [], {}, []
        operator_cache = {}
        source_errors = result.pop('_layer_mean_source_errors', [])
        coverage = {}
        try:
            rank_selection = _lm_source_rank_selection(result)
        except (ValueError, KeyError, TypeError, ArithmeticError) as error:
            rank_selection = {"policy": "max_of_captured_rank_mean_source_cycle",
                "basis": "retained_source_full_cycle_before_extrapolation", "status": "UNAVAILABLE",
                "selected_rank": None, "selected_source_cycle_ms": None, "scope": "captured_ranks_only",
                "reason": str(error)}
            source_errors.append(str(error))
        try:
            config, model = result["config"], result["source_model"]
            source_schedule, target_schedule, errors = schedule_fn(model, config, result.get("target_model"))
            shapes, shape_errors = shapes_fn(model, result.get("target_model"), config)
            if errors or shape_errors:
                raise ValueError("; ".join(errors + shape_errors))
            compute_required = {role: shape["target"]["num_experts_per_tok"] != shape["source"]["num_experts_per_tok"]
                                for role, shape in shapes.items()}
            excluded_list = config.get("exclude_target_layers", [0])
            if (not isinstance(excluded_list, list) or any(type(number) is not int or not 0 <= number < model["num_hidden_layers"] for number in excluded_list)
                    or len(set(excluded_list)) != len(excluded_list)):
                raise ValueError("layer-mean excluded main reference layers must be distinct valid integer layer numbers")
            excluded = set(excluded_list)
            cards, chips = config.get("source_devices"), config.get("source_chips_per_card", 1)
            if any(type(value) is not int or value <= 0 for value in (cards, chips)):
                raise ValueError("layer-mean source physical cards/chips must be explicit positive integers")
            captures = {item["rank"]: item for item in result["captures"]}
            ranks = [capture["rank"] for capture in result["measurements"]]
            logical = cards * chips
            if (len(captures) != len(result["captures"]) or len(ranks) != len(set(ranks))
                    or not ranks or set(ranks) != set(captures)):
                raise ValueError("layer-mean requires unique matching source capture/measurement rank identities")
            if len({capture.get("sha256") for capture in captures.values()}) != len(captures):
                raise ValueError("distinct source ranks require distinct native CSV hashes")
            expected_count = config.get("expected_ranks", logical)
            coverage = {"captured_ranks": len(ranks), "expected_ranks": expected_count,
                        "captured_rank_names": ranks, "source_logical_devices": logical,
                        "complete": len(ranks) == expected_count == logical and config.get("_rank_coverage_complete") is not False}
            if not coverage["complete"]:
                coverage_warnings.append("PARTIAL_SOURCE_RANK_COVERAGE: estimates use only captured ranks; the full-system slowest rank is not established")
            if source_errors:
                raise ValueError("; ".join(source_errors))
            for measured in result["measurements"]:
                rank, rounds = measured["rank"], measured["rounds"]
                if not rounds:
                    raise ValueError("source rank has no retained rounds: " + rank)
                if cached is not None:
                    prepared[rank] = cached[rank]
                    continue
                original = captures[rank]
                path = Path(original["path"])
                if not path.is_absolute():
                    path = Path(config.get("_source_point_report_base", ".")) / path
                native = read_capture(path, rank)
                if native["sha256"] != original.get("sha256"):
                    raise ValueError("native source CSV changed after measurement: " + str(path))
                tasks = native["tasks"]
                starts = [task.start_ns for task in tasks]
                time_index = ATimeIndex(tasks)
                prepared[rank] = [_lm_source_round(cycle, tasks, starts, model, config, source_schedule, excluded, compute_required,
                                                  time_index=time_index, rank=rank)
                                  for cycle in rounds]
        except (ValueError, KeyError, OSError, TypeError, ArithmeticError) as error:
            source_errors.append(str(error))
        for method_id in LAYER_MEAN_METHOD_IDS:
            comm = {}
            try:
                if source_errors:
                    raise ValueError("; ".join(source_errors))
                if method_id == "method1":
                    ep0, ep1 = config["base_ep"], config["target_ep"]
                    scope = config.get("traffic_scope", "interhost")
                    if scope == "intranode":
                        if ep1 != ep0 or config.get("ranks_per_node", 0) < ep0:
                            raise ValueError("intranode source cannot establish cross-node EP expansion")
                        ratio = 1.
                    else:
                        local = config.get("ranks_per_node", 8) if scope == "interhost" else 1
                        if scope not in ("interhost", "remote", "all_remote") or not ep1 >= ep0 > local:
                            raise ValueError("logical remote share requires target_ep>=base_ep>local")
                        ratio = (1 - local / ep1) / (1 - local / ep0)
                    comm = {"model": "observed_duration_times_remote_share_times_topk_plus_fixed_overhead", "remote_ratio": ratio,
                            "extra_ms_per_call": METHOD1_EXTRA_US / 1000, "basis": "layer_mean_scaling_assumption",
                            "multipliers": {role: {component: ratio * shape["target"]["num_experts_per_tok"] / shape["source"]["num_experts_per_tok"]
                                                   for component in ("dispatch", "combine")} for role, shape in shapes.items()}}
                elif method_id == "method2":
                    declaration = {"communication": {"method2": {"basis": "assumed",
                                   "description": "explicit old layer-mean historical ratio transfer assumption",
                                   "fit": "log2_ols_ep16_extrapolation", "reference_bs": config["bs"]}}}
                    comm, errors, assumptions = comm_fn(method_id, model, shapes, config, declaration,
                                                       report.get("communication_reference", {}).get("rows", []))
                    if errors:
                        raise ValueError("; ".join(errors))
                else:
                    comm = _lm_method3_communication(shapes)
                method = _lm_estimate_method(result, prepared, shapes, target_schedule, comm, method_id, excluded,
                                             operator_cache=operator_cache, rank_selection=rank_selection)
                method["warnings"].extend(coverage_warnings)
                method["coverage"] = coverage
                if method_id == "method2":
                    method["assumptions"].extend(assumptions)
            except (ValueError, KeyError, OSError, TypeError, ArithmeticError) as error:
                source_summary = _lm_source_summary(prepared) if prepared else []
                source_reference = next((row for row in source_summary
                                         if row["rank"] == rank_selection["selected_rank"]), None)
                method = {"id": method_id, "name": LAYER_MEAN_METHOD_NAMES[method_id],
                          "status": "UNAVAILABLE", "reasons": [str(error)], "assumptions": _lm_method_assumptions(method_id),
                          "warnings": coverage_warnings, "coverage": coverage,
                          "cycle_ms": None, "per_device_tokens_s": None, "global_tokens_s": None,
                          "tpot_ms": None, "selected_rank": None, "source_rank": rank_selection["selected_rank"],
                          "rank_selection": rank_selection, "per_rank": source_summary,
                          "class_means": source_reference["class_means"] if source_reference else [],
                          "role_details": source_reference["role_details"] if source_reference else [],
                          "source_partition": source_reference["source_partition"] if source_reference else {},
                          "breakdown": [], "detail_rows": [], "compute_evidence": [], "operator_hotspots": [], "target_stage_breakdowns": [], "attention_prepare_breakdowns": [],
                          "communication": comm, "comm_model": comm}
            methods.append(method)
        result["projection"]["layer_mean_methods"] = methods
        result["projection"]["display_method_set"] = "layer_mean_methods"
        result["projection"]["rank_selection"] = rank_selection
    report.setdefault("contract", {})["layer_mean"] = "per-rank/per-round attention-kind means; main0 reference excluded by default; original chain boundaries and cross-role/tail residual retained once; all methods share the rank selected by retained source full-cycle mean before extrapolation; method3 retains per-target-layer communication durations and only the existing routed-GMM TopK delta; explicit uncalibrated estimate"
    return report


def attach_layer_mean_report(report):
    """Project HC layer means; ownership/calibration declarations are not inputs."""
    return _attach_layer_mean_estimates(report, read_capture, b_schedule, b_shapes, b_comm)


def _lm_stored_boundary_means(case, rank, source_schedule, excluded):
    """Optional independent HC-boundary checks; no native kernels are reread.

    Compact historical reports can omit layer timestamps. Complete source
    aggregate closure is still required below; present timestamps must agree.
    """
    measured, = [row for row in case["measurements"] if row["rank"] == rank]
    rounds = measured["rounds"]
    if all("layers" not in cycle for cycle in rounds):
        return None
    residual_windows(measured)
    expected = [(role, number, attention) for role, number, attention, _ in source_schedule]
    class_walls, roles, excluded_walls = collections.defaultdict(list), collections.defaultdict(list), []
    for cycle in rounds:
        layers = sorted(cycle["layers"], key=lambda row: _lm_exact_ns(row["start_ns"]))
        if [(row.get("role"), row.get("layer"), row.get("attention")) for row in layers] != expected:
            raise ValueError("stored HC boundaries disagree with the source schedule for " + rank)
        walls = {}
        for layer in layers:
            wall = (_lm_exact_ns(layer["end_ns"]) - _lm_exact_ns(layer["start_ns"])) / 1e6
            if "wall_ms" in layer and not math.isclose(_lm_number(layer["wall_ms"], "stored HC wall", True),
                    wall, rel_tol=1e-12, abs_tol=1e-8):
                raise ValueError("stored HC wall disagrees with its exact boundaries for " + rank)
            walls[layer["role"], layer["layer"]] = wall
        for key in {(row["role"], row["attention"]) for row in layers}:
            retained = [walls[row["role"], row["layer"]] for row in layers
                if (row["role"], row["attention"]) == key and (row["role"] != "main" or row["layer"] not in excluded)]
            if retained:
                class_walls[key].append(statistics.fmean(retained))
        excluded_walls.append(math.fsum(walls["main", number] for number in excluded))
        for role in ("main", "draft"):
            selected = [row for row in layers if row["role"] == role]
            gaps = [(_lm_exact_ns(right["start_ns"]) - _lm_exact_ns(left["end_ns"])) / 1e6
                    for left, right in zip(selected, selected[1:])]
            reference = [gap for gap, left, right in zip(gaps, selected, selected[1:])
                         if role != "main" or left["layer"] not in excluded and right["layer"] not in excluded]
            wall = math.fsum(walls[role, row["layer"]] for row in selected)
            roles[role].append({"source_layer_envelopes_ms": wall, "source_gap_ms": math.fsum(gaps),
                "source_chain_ms": wall + math.fsum(gaps),
                "reference_gap_mean_ms": statistics.fmean(reference) if reference else 0.})
    return {"class_walls": {key: statistics.fmean(values) for key, values in class_walls.items()},
            "roles": {role: {field: statistics.fmean(row[field] for row in values) for field in values[0]}
                      for role, values in roles.items()},
            "excluded_wall_ms": statistics.fmean(excluded_walls)}


def _lm_stored_method3_source(case, donor, shapes, source_schedule, excluded, selection):
    """Recover source aggregates only, never another method's modeled deltas.

    The estimator is affine in the stored source means. One internal aggregate
    record therefore suffices to evaluate its mean, but is not a recovered HC
    round. The caller removes this internal record from exported round tables.
    """
    ranks = [row["rank"] for row in selection["per_rank"]]
    stored = donor.get("per_rank") or []
    if (not isinstance(stored, list) or any(not isinstance(row, dict) for row in stored)
            or len(stored) != len(ranks) or len({row.get("rank") for row in stored}) != len(stored)
            or {row.get("rank") for row in stored} != set(ranks)):
        raise ValueError("stored source class means do not cover each measured rank exactly once")
    schedule_classes = collections.defaultdict(list)
    schedule_roles = collections.defaultdict(list)
    for role, number, attention, _ in source_schedule:
        schedule_roles[role].append(number)
        if role != "main" or number not in excluded:
            schedule_classes[role, attention].append(number)
    prepared, operator_cache, sample_counts = {}, {}, {}
    source_fields = ("source_layers", "source_layer_envelopes_ms", "source_gap_ms", "source_gap_count",
                     "reference_gap_count", "reference_gap_mean_ms", "source_chain_ms")
    for rank in ranks:
        record, = [row for row in stored if row["rank"] == rank]
        measured, = [row for row in selection["per_rank"] if row["rank"] == rank]
        source_ms = _lm_number(record.get("source_cycle_ms"), "stored source cycle", True)
        if not math.isclose(source_ms, measured["source_cycle_ms"], rel_tol=1e-12, abs_tol=1e-8):
            raise ValueError("stored source cycle disagrees with retained source measurements for " + rank)
        boundaries = _lm_stored_boundary_means(case, rank, source_schedule, excluded)
        classes = record.get("class_means") or []
        if not isinstance(classes, list) or any(not isinstance(row, dict) for row in classes):
            raise ValueError("stored source classes must be a list of objects for " + rank)
        keyed = {(row.get("role"), row.get("attention")): row for row in classes}
        if len(keyed) != len(classes) or set(keyed) != set(schedule_classes):
            raise ValueError("stored source classes do not match the source schedule for " + rank)
        values = {}
        for key, row in keyed.items():
            references = row.get("reference_layers")
            if references != schedule_classes[key]:
                raise ValueError("stored reference layers disagree with the excluded source schedule for " + rank)
            mean = {field: _lm_number(row.get(field), "stored source " + field, field == "wall_ms")
                    for field in ("wall_ms", "dispatch_ms", "combine_ms")}
            if min(mean["dispatch_ms"], mean["combine_ms"]) < 0 or mean["dispatch_ms"] + mean["combine_ms"] > mean["wall_ms"] + 1e-8:
                raise ValueError("stored source communication is outside the layer wall for " + rank)
            routed = row.get("routed_compute_ms")
            mean["routed_compute_ms"] = None if routed is None else _lm_number(routed, "stored source routed GMM")
            # routed_compute_ms is a native GMM interval union, not the sum
            # of possibly overlapping kernel calls exported in kernel_sum_ms.
            if routed is not None and (routed < 0 or mean["dispatch_ms"] + mean["combine_ms"] + routed > mean["wall_ms"] + 1e-8):
                raise ValueError("stored source routed GMM/communication exceed the layer wall for " + rank)
            if boundaries and not math.isclose(mean["wall_ms"], boundaries["class_walls"][key],
                    rel_tol=1e-12, abs_tol=1e-8):
                raise ValueError("stored source class wall disagrees with retained HC boundaries for " + rank)
            samples = row.get("samples")
            if samples is not None and (type(samples) is not int or samples != len(references) * measured["rounds"]):
                raise ValueError("stored source sample count disagrees with retained layers/rounds for " + rank)
            values[key] = [(number, mean) for number in references]
            sample_counts[rank, key] = samples
        roles = {}
        role_rows = record.get("role_details") or []
        if (not isinstance(role_rows, list) or any(not isinstance(row, dict) for row in role_rows)
                or len(role_rows) != 2 or {row.get("role") for row in role_rows} != {"main", "draft"}):
            raise ValueError("stored source role boundary accounting is missing for " + rank)
        for row in role_rows:
            role = row["role"]
            source = {field: _lm_number(row.get(field), "stored source " + field) for field in source_fields}
            references = schedule_roles[role]
            reference_gaps = sum(role != "main" or left not in excluded and right not in excluded
                                 for left, right in zip(references, references[1:]))
            if (any(value < 0 for value in source.values()) or source["source_layers"] != len(schedule_roles[role])
                    or source["source_gap_count"] != len(schedule_roles[role]) - 1
                    or source["reference_gap_count"] != reference_gaps
                    or not math.isclose(source["source_layer_envelopes_ms"] + source["source_gap_ms"],
                                        source["source_chain_ms"], rel_tol=1e-12, abs_tol=1e-8)):
                raise ValueError("stored source role walls/gaps do not close for " + rank + "/" + role)
            if boundaries and any(not math.isclose(source[field], expected, rel_tol=1e-12, abs_tol=1e-8)
                                  for field, expected in boundaries["roles"][role].items()):
                raise ValueError("stored source role gaps/walls disagree with retained HC boundaries for " + rank)
            roles[role] = source
        partition = record.get("source_partition") or {}
        if not isinstance(partition, dict):
            raise ValueError("stored source partition must be an object for " + rank)
        excluded_wall = _lm_number(partition.get("excluded_reference_layer_wall_ms"), "stored excluded source wall")
        if excluded_wall < 0 or boundaries and not math.isclose(excluded_wall, boundaries["excluded_wall_ms"],
                rel_tol=1e-12, abs_tol=1e-8):
            raise ValueError("stored excluded source wall disagrees with retained HC boundaries for " + rank)
        for role in ("main", "draft"):
            reference_wall = math.fsum(len(rows) * rows[0][1]["wall_ms"] for (name, _), rows in values.items() if name == role)
            if not math.isclose(reference_wall + (excluded_wall if role == "main" else 0.),
                    roles[role]["source_layer_envelopes_ms"], rel_tol=1e-12, abs_tol=1e-8):
                raise ValueError("stored reference class walls do not close to the source layer envelopes for " + rank)
        residual = _lm_number(partition.get("residual_ms"), "stored source residual")
        if residual < 0 or not math.isclose(math.fsum(row["source_chain_ms"] for row in roles.values()) + residual,
                                           source_ms, rel_tol=1e-12, abs_tol=1e-8):
            raise ValueError("stored source chains/residual do not close to the retained cycle for " + rank)
        for field, expected in (("source_cycle_ms", source_ms), ("partition_total_ms", source_ms),
                                ("source_main_chain_ms", roles["main"]["source_chain_ms"]),
                                ("source_draft_chain_ms", roles["draft"]["source_chain_ms"])):
            if not math.isclose(_lm_number(partition.get(field), "stored source " + field), expected,
                                rel_tol=1e-12, abs_tol=1e-8):
                raise ValueError("stored source partition disagrees with its boundary accounting for " + rank)
        cache = {}
        groups = _aligned_source_rank_hotspots(donor, record, rank)
        for key, references in schedule_classes.items():
            matches = [group for group in groups if (group.get("role"), group.get("attention")) == key
                       and group.get("reference_layers") == references and group.get("rounds") == measured["rounds"]]
            if len(matches) != 1:
                continue
            group = matches[0]
            same_rank = all(isinstance(kernel.get("example"), dict) and kernel["example"].get("rank") == rank
                            for kernel in group.get("kernels") or [])
            cache[key] = dict(group) if same_rank else dict(group, status="UNAVAILABLE", kernels=[],
                reason="stored operator examples do not establish same-rank source provenance")
        stage_groups = _aligned_source_rank_stages(donor, record, rank)
        source_stages = {}
        for key, references in schedule_classes.items():
            matches = [group for group in stage_groups if (group.get("role"), group.get("attention")) == key
                       and group.get("reference_layers") == references and group.get("rounds") == measured["rounds"]]
            group = matches[0] if len(matches) == 1 else {}
            source_stages[key] = [{"layer": number, "status": group.get("status", "UNAVAILABLE"),
                "reason": group.get("reason") or (None if group.get("status") == "MATCHED" else "stored source stages unavailable"),
                "note": group.get("note"), "stage_rows": group.get("stage_rows") or []} for number in references]
        operator_cache[("attention_prepare", rank)] = _lm_stored_prepare_groups(donor, record, rank)
        prepared[rank] = [{"round_id": "stored_source_aggregate_not_a_measured_round",
            "source_cycle_ms": source_ms, "roles": roles, "class_values": values,
            "source_partition": partition, "compute_evidence": [], "class_stage_values": source_stages}]
        operator_cache[rank] = cache
    return prepared, operator_cache, sample_counts


def _lm_method3_arithmetic(method):
    """Evidence-independent signature used only to retain a valid saved M3.

    A fresh report may contain real per-round evidence which an aggregate
    redraw cannot recover. Keep that evidence when all modeled arithmetic
    agrees; recompute stale/conflicting estimates instead of accepting an id.
    """
    scalar = ("status", "cycle_ms", "per_device_tokens_s", "global_tokens_s", "tpot_ms", "source_cycle_ms",
              "selected_rank", "source_rank")
    class_fields = ("role", "attention", "reference_layers", "target_layers", "wall_ms", "dispatch_ms", "combine_ms",
        "routed_compute_ms", "target_wall_ms", "dispatch_target_ms", "combine_target_ms", "routed_compute_target_ms",
        "dispatch_delta_ms", "combine_delta_ms", "routed_compute_delta_ms")
    def fields(row, names):
        return {field: row.get(field) for field in names}
    def stages(groups):
        return [{**fields(group, ("role", "attention", "status", "reference_layers", "target_layers", "rounds",
                      "source_wall_ms", "target_wall_ms", "target_total_ms")),
                 "stages": [fields(row, ("stage_key", "stage_order", "source_ms", "delta_ms", "target_ms",
                                          "target_total_ms", "cycle_share")) for row in group.get("stage_rows", [])]}
                for group in groups or []]
    comm = method.get("communication") or method.get("comm_model") or {}
    return {**fields(method, scalar), "communication": fields(comm, ("model", "remote_ratio", "extra_ms_per_call", "multipliers")),
        "classes": [fields(row, class_fields) for row in method.get("class_means", [])],
        "roles": method.get("role_details"), "partition": method.get("source_partition"),
        "breakdown": method.get("breakdown"), "stages": stages(method.get("target_stage_breakdowns")),
        "ranks": [{**fields(rank, ("rank", *scalar[1:6])),
            "classes": [fields(row, class_fields) for row in rank.get("class_means", [])],
            "roles": rank.get("role_details"), "partition": rank.get("source_partition"), "breakdown": rank.get("breakdown"),
            "stages": stages(rank.get("target_stage_breakdowns"))}
            for rank in method.get("per_rank", [])]}


def _lm_same_arithmetic(left, right):
    if type(left) in (int, float) and type(right) in (int, float):
        return math.isfinite(left) and math.isfinite(right) and math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-8)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_lm_same_arithmetic(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_lm_same_arithmetic(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


def add_method3_report(report):
    """Pure offline method3 from saved source means; no CSV reads or mutation.

    Existing method1/2 objects and values are retained. Incomplete source
    accounting makes method3 unavailable. No per-round results are invented.
    """
    if not isinstance(report, dict) or not isinstance(report.get("cases"), list):
        raise ValueError("method3 addition requires a report with a cases list")
    cases = []
    for case in report["cases"]:
        projection = case.get("projection") or {}
        methods = projection.get("layer_mean_methods") or []
        existing = [method for method in methods if method.get("id") == "method3"]
        if len(existing) > 1:
            raise ValueError("duplicate method3 entries in case=" + str(case.get("name")))
        selection = _lm_source_rank_selection(case)
        for method in methods:
            if (method.get("status") == LAYER_MEAN_STATUS and not method.get("reasons")
                    and method.get("selected_rank") != selection["selected_rank"]):
                raise ValueError("case=" + str(case.get("name")) + ": stored methods do not use the common source rank; "
                                 "run --align-source-rank before --add-method3")
        provenance = {"mode": "offline_from_stored_source_aggregates", "source_csv_read": False,
            "per_round_results_reconstructed": False, "rank": selection["selected_rank"],
            "arithmetic": "recompute target classes, original source gaps/residual and throughput; never reuse target deltas"}
        comm = {}
        try:
            config, model = case["config"], case["source_model"]
            source_schedule, target_schedule, errors = b_schedule(model, config, case.get("target_model"))
            shapes, shape_errors = b_shapes(model, case.get("target_model"), config)
            if errors or shape_errors:
                raise ValueError("; ".join(errors + shape_errors))
            excluded_list = config.get("exclude_target_layers", [0])
            if (not isinstance(excluded_list, list) or len(set(excluded_list)) != len(excluded_list)
                    or any(type(number) is not int or not 0 <= number < model["num_hidden_layers"] for number in excluded_list)):
                raise ValueError("stored excluded reference layers are not valid source layer numbers")
            excluded = set(excluded_list)
            donor = next((method for method in methods if method.get("per_rank")), None)
            if donor is None:
                raise ValueError("stored per-rank source class means/boundary accounting are unavailable")
            prepared, operator_cache, sample_counts = _lm_stored_method3_source(
                case, donor, shapes, source_schedule, excluded, selection)
            comm = _lm_method3_communication(shapes)
            method = _lm_estimate_method(case, prepared, shapes, target_schedule, comm, "method3", excluded,
                                         operator_cache=operator_cache, rank_selection=selection)
            round_counts = {row["rank"]: row["rounds"] for row in selection["per_rank"]}
            for rank in method["per_rank"]:
                rank.pop("rounds", None)
                for row in rank["class_means"]:
                    original_samples = sample_counts[rank["rank"], (row["role"], row["attention"])]
                    if type(original_samples) is int and original_samples > 0:
                        row["samples"] = original_samples
                for detail in rank["detail_rows"]:
                    detail["rounds_averaged"] = round_counts[rank["rank"]]
                for group in rank["target_stage_breakdowns"]:
                    group["rounds"] = round_counts[rank["rank"]]
            for group in method["target_stage_breakdowns"]:
                group["rounds"] = round_counts[selection["selected_rank"]]
            for detail in method["detail_rows"]:
                detail["rounds_averaged"] = round_counts[detail["rank"]]
            method["compute_coverage"] = dict(donor.get("compute_coverage") or {
                "reference_layer_calls": None, "matched_reference_layers": None,
                "unmatched_reference_layers": None, "missing_metric_policy": "stored coverage was not exported"},
                source_scope="stored source evidence; no new per-round kernel observations")
            method["coverage"] = donor.get("coverage") or {}
            for warning in donor.get("warnings") or []:
                if (warning.startswith("PARTIAL_SOURCE_RANK_COVERAGE") or warning.startswith("PACKED_OR_OPAQUE_GMM")
                        or warning.startswith("ROUTED_GMM_UNMEASURED")) and warning not in method["warnings"]:
                    method["warnings"].append(warning)
            method["aggregation"] = "stored_source_means_on_shared_source_cycle_rank"
            provenance["source_mean_method"] = donor.get("id")
        except (ValueError, KeyError, TypeError, ArithmeticError) as error:
            method = {"id": "method3", "name": LAYER_MEAN_METHOD_NAMES["method3"], "status": "UNAVAILABLE",
                "reasons": ["Cannot derive method3 from saved source evidence: " + str(error)],
                "assumptions": _lm_method_assumptions("method3"), "warnings": [], "coverage": {},
                "cycle_ms": None, "per_device_tokens_s": None, "global_tokens_s": None, "tpot_ms": None,
                "source_cycle_ms": selection["selected_source_cycle_ms"], "selected_rank": None,
                "source_rank": selection["selected_rank"], "rank_selection": selection, "per_rank": [],
                "class_means": [], "role_details": [], "source_partition": {}, "breakdown": [],
                "detail_rows": [], "compute_evidence": [], "operator_hotspots": [], "target_stage_breakdowns": [], "attention_prepare_breakdowns": [],
                "communication": comm, "comm_model": comm}
        method["offline_derivation"] = provenance
        if existing:
            if (method["status"] == LAYER_MEAN_STATUS
                    and _lm_same_arithmetic(_lm_method3_arithmetic(existing[0]), _lm_method3_arithmetic(method))):
                method = existing[0]
            else:
                method["warnings"].append("METHOD3_RECOMPUTED_CONFLICTING_OR_UNVERIFIABLE_STORED_RESULT")
        cases.append(dict(case, projection=dict(projection,
            layer_mean_methods=[item for item in methods if item.get("id") != "method3"] + [method])))
    contract = dict(report.get("contract") or {})
    contract["method3_addition"] = ("offline from retained source aggregates; original methods unchanged; "
                                    "per-target-layer communication identity; no CSV reread or recovered per-round evidence")
    return dict(report, cases=cases, contract=contract)


def layer_mean_complete(report):
    """Every requested case needs its primary estimate; method2 may lack a reference."""
    return bool(report['cases']) and all(any(method.get('id') == 'method1'
           and method.get('status') == 'LAYER_MEAN_ESTIMATE' and not method.get('reasons')
           for method in displayed_methods(case)) for case in report['cases'])


def verify_result_rows(report, rows):
    """Check both available and unavailable result cells against core values."""
    index = 0
    fields = {'cycle_ms': '周期(ms)', 'per_device_tokens_s': '单卡吞吐(token/s/卡)',
              'tpot_ms': 'TPOT(ms)'}
    for case in report['cases']:
        projection = case.get('projection') or {}
        if projection.get('display_method_set') != 'layer_mean_methods':
            raise ValueError('结果一致性检查失败：未选择当前层均值结果 ' + case['name'])
        for method in projection.get('layer_mean_methods', []):
            if index >= len(rows):
                raise ValueError('结果一致性检查失败：最终结果表缺少 ' + case['name'] + '/' + method['id'])
            row = rows[index]
            index += 1
            label = case['name'] + '/' + method['id']
            available = method.get('status') == LAYER_MEAN_STATUS and not method.get('reasons')
            expected_status = '条件估算' if available else '缺少实际输入'
            if row.get('采样组合') != case['name'] or row.get('方法') != method['name'] or row.get('状态') != expected_status:
                raise ValueError('结果一致性检查失败：' + label + ' 被显示为另一套结果或待估算')
            for key, column in fields.items():
                actual = row.get(column)
                if not available:
                    if actual is not None:
                        raise ValueError(f'结果一致性检查失败：{label} 缺少输入却显示{column}={actual!r}')
                    continue
                expected = method.get(key)
                if (type(expected) not in (int, float) or not math.isfinite(expected) or expected <= 0
                        or type(actual) not in (int, float) or actual != expected):
                    raise ValueError(f'结果一致性检查失败：{label} {column}；核心={expected!r}，显示={actual!r}')
    if len(rows) != index + len(report.get('failures', [])):
        raise ValueError('结果一致性检查失败：最终结果表含额外记录或缺少失败记录')


def iter_report_rows(report, kind):
    """Export flat records; large per-round evidence is never nested in summary cells."""
    for case in report['cases']:
        name, source = case['name'], case['source']
        methods = displayed_methods(case)
        evidence_method = next((method for method in methods if method.get('compute_evidence')), None)
        if kind == 'summary':
            yield {'case': name, 'kind': 'source', **source['aggregate'], 'status': source['status']}
        elif kind == 'per_rank':
            yield from ({'case': name, **item} for item in source['per_rank'])
        elif kind == 'components':
            yield from ({'case': name, **item} for item in source.get('class_stats', []))
        elif kind in ('step_residual_focus_steps', 'step_residual_focus_summary'):
            for capture in case.get('measurements', []):
                focus = (capture.get('step_residuals') or {}).get('focus_diagnostics') or {}
                for stage in focus.get('stages', []):
                    identity = {'case': name, 'rank': capture['rank'], 'step_kind': 'retained_hc_cycle',
                                'parent_stage_key': stage.get('stage_key'), 'parent_label': stage.get('label')}
                    if kind == 'step_residual_focus_steps':
                        # Exact segment evidence lives in the per-capture CSV;
                        # keep this table directly useful for step comparisons.
                        yield from ({**identity, **{key: value for key, value in item.items()
                                     if key not in ('components', 'component_durations_ms')}}
                                    for item in stage.get('per_step', []))
                    else:
                        yield from ({**identity, **item} for item in stage.get('summary', []))
        elif kind in ('layer_stage_summary', 'swa_stage_summary'):
            for capture in case.get('measurements', []):
                diagnostic = capture.get('layer_diagnostics' if kind == 'layer_stage_summary' else 'swa_diagnostics') or {}
                yield from ({'case': name, 'rank': capture['rank'], **item}
                            for item in diagnostic.get('stage_summary', []))
        elif kind in ('step_residual_windows', 'step_residual_summary', 'step_residual_sources',
                      'step_residual_stages', 'step_residual_substages'):
            for capture in case.get('measurements', []):
                diagnostic = capture.get('step_residuals')
                if diagnostic is None:
                    continue
                identity = {'case': name, 'rank': capture['rank'], 'step_kind': 'hc_cycle'}
                if kind == 'step_residual_sources':
                    trace = diagnostic.get('trace') or {}
                    yield {**identity, 'diagnostic_status': diagnostic.get('status'),
                           'trace_status': trace.get('status'),
                           **{key: value for key, value in trace.items() if key != 'status'},
                           **{key: diagnostic.get(key) for key in ('device_tasks_csv', 'host_events_csv', 'stages_csv', 'stage_basis',
                                                                 'source_links_csv', 'source_status', 'source_scope', 'source_task_status_counts')}}
                else:
                    field = {'step_residual_windows': 'windows', 'step_residual_summary': 'summary',
                             'step_residual_stages': 'stage_summary', 'step_residual_substages': 'substage_summary'}[kind]
                    yield from ({**identity, **item} for item in diagnostic.get(field, []))
        elif kind in ('rounds', 'layers', 'time_ledger'):
            for capture in case.get('measurements', []):
                for cycle in capture['rounds']:
                    identity = {'case': name, 'rank': capture['rank'], 'round_id': cycle['round_id']}
                    if kind == 'rounds':
                        yield {**identity, **{key: value for key, value in cycle.items() if key not in ('layers', 'ledger')}}
                    elif kind == 'layers':
                        yield from ({**identity, **item} for item in cycle.get('layers', []))
                    else:
                        yield from ({**identity, **item} for item in cycle.get('ledger', {}).get('rows', []))
        for method in methods:
            identity = {'case': name, 'method': method['id']}
            if kind == 'summary':
                yield {**identity, **{key: method.get(key) for key in
                        ('name', 'status', 'selected_rank', 'cycle_ms', 'per_device_tokens_s', 'tpot_ms')},
                       'reasons': ' | '.join(method.get('reasons', []))}
            elif kind == 'projection_details':
                yield from ({**identity, **item} for item in method.get('detail_rows', []))
            elif kind == 'compute_evidence' and method is evidence_method:
                yield from ({'case': name, **item} for item in method.get('compute_evidence', []))
            for rank in method.get('per_rank', []):
                rank_id = {**identity, 'rank': rank['rank']}
                if kind == 'layer_means':
                    yield from ({**rank_id, **item} for item in rank.get('class_means', []))
                elif kind == 'rank_estimates':
                    yield {**rank_id, **{key: rank.get(key) for key in
                           ('source_cycle_ms', 'cycle_ms', 'per_device_tokens_s', 'tpot_ms')}}
                elif kind == 'round_estimates':
                    for cycle in rank.get('rounds', []):
                        yield {**rank_id, 'round_id': cycle['round_id'],
                               **{key: cycle.get(key) for key in ('source_cycle_ms', 'cycle_ms', 'per_device_tokens_s', 'tpot_ms')},
                               **{role['role'] + '_target_chain_ms': role.get('target_chain_ms') for role in cycle.get('role_details', [])},
                               'residual_ms': cycle.get('source_partition', {}).get('residual_ms')}
                elif kind == 'boundary_accounting':
                    yield from ({**rank_id, **{key: value for key, value in item.items()
                                if key == 'role' or 'gap' in key or 'chain' in key}} for item in rank.get('role_details', []))
                    yield {**rank_id, 'role': 'cross_role_tail', **rank.get('source_partition', {})}
            if kind == 'review':
                for field in ('reasons', 'assumptions', 'warnings'):
                    yield from ({**identity, 'kind': field, 'reason': value} for value in method.get(field, []))
        if kind == 'review':
            for field in ('reasons', 'findings'):
                yield from ({'case': name, 'kind': field, 'reason': value} for value in case.get('review', {}).get(field, []))


def report_json_payload(report):
    """Keep renderable means in JSON; write full round estimates and GMM evidence once to CSV."""
    cases = []
    for case in report['cases']:
        methods = []
        for method in displayed_methods(case):
            compact = {key: value for key, value in method.items() if key not in ('compute_evidence', 'communication')}
            compact['per_rank'] = [{key: value for key, value in rank.items() if key != 'rounds'}
                                   for rank in method.get('per_rank', [])]
            methods.append(compact)
        cases.append({**{key: value for key, value in case.items() if not key.startswith('_')},
                      'projection': {'display_method_set': 'layer_mean_methods', 'layer_mean_methods': methods}})
    return {**report, 'cases': cases, 'detail_tables': {'round_estimates': 'round_estimates.csv',
                                                     'compute_evidence': 'compute_evidence.csv'}}


def export_report(report, out, reference_rows, progress=None, u_top=5, u_rank=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def write(name, action):
        path = out / name
        if progress is not None:
            progress('报告导出：写入 ' + name)
        started = time.monotonic()
        try:
            action(path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(f'报告导出失败：{path}；{error}') from error
        if progress is not None:
            progress(f'报告导出完成：{name}（{path.stat().st_size / 1024 / 1024:.2f} MiB，'
                     f'{time.monotonic() - started:.1f} 秒）')

    # Publish the small result table before potentially large evidence exports.
    final_rows = result_rows(report)
    verify_result_rows(report, final_rows)
    write('最终结果.csv', lambda path: write_csv(path, final_rows, progress=progress))
    write('report.html', lambda path: render_html(path, report))
    write('model_architecture_report.json', lambda path: atomic_json(path, report_json_payload(report), progress=progress))
    from ep128_u_hotspots import export_u_hotspots
    if progress is not None:
        progress('报告导出：U主要耗时简图（只读已保存阶段均值）')
    export_u_hotspots(report, out, top=u_top, rank=u_rank)
    kinds = ['summary', 'per_rank', 'rounds', 'layers', 'components', 'time_ledger', 'projection_details', 'review']
    kinds += ['layer_means', 'rank_estimates', 'round_estimates', 'boundary_accounting', 'compute_evidence']
    if any('step_residuals' in capture for case in report['cases'] for capture in case.get('measurements', [])):
        kinds += ['step_residual_windows', 'step_residual_summary', 'step_residual_sources',
                  'step_residual_stages', 'step_residual_substages']
    if any((capture.get('step_residuals') or {}).get('focus_diagnostics')
           for case in report['cases'] for capture in case.get('measurements', [])):
        kinds += ['step_residual_focus_steps', 'step_residual_focus_summary']
    if any('swa_diagnostics' in capture for case in report['cases'] for capture in case.get('measurements', [])):
        kinds += ['swa_stage_summary']
    if any('layer_diagnostics' in capture for case in report['cases'] for capture in case.get('measurements', [])):
        kinds += ['layer_stage_summary']
    for kind in kinds:
        write(kind + '.csv', lambda path, kind=kind:
              write_csv(path, lambda: iter_report_rows(report, kind), progress=progress))
    # Exact original communication values are evidence, with unknown units kept.
    write('communication_reference.csv', lambda path: write_csv(path, reference_rows, progress=progress))
    write('problems.txt', lambda path: atomic_text(path, '\n'.join(f['case'] + ': ' + f['error'] for f in report['failures']) + ('\n' if report['failures'] else '')))
    architecture = ['# HC层均值估算', '',
                    '源8主＋3草稿；主0只排除参考，目标层数按配置。',
                    '方法一每次Dispatch/Combine加14μs；方法二历史比值不叠加；方法三按目标单层保留源通信耗时、仅具名专家GMM按TopK变化。',
                    '层间衔接与轮次剩余区间分别计入；单卡吞吐按物理卡数均摊。', '']
    for case in report['cases']:
        architecture += ['## ' + case['name'], '']
        for method in displayed_methods(case):
            architecture += [method['name'] + ': ' + method['status']]
            architecture += ['- ' + reason for reason in method.get('reasons', [])]
    write('model_architecture_report.md', lambda path: atomic_text(path, '\n'.join(architecture) + '\n'))


def render_html(path, report):
    esc = lambda value: html.escape('待估算' if value is None else str(value), quote=True)
    rows = result_rows(report)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>10T模型推理估算</title><style>body{font:15px system-ui;margin:32px;background:#f4f7fb;color:#182c45}h1{font-size:26px}p{line-height:1.8}table{border-collapse:collapse;width:100%;background:white}td,th{padding:12px;border:1px solid #d7e0eb;text-align:left}th{background:#163551;color:white}</style>',
             '<h1>10T模型推理估算</h1>',
             '<p>主0只排除参考；HCA/CSA按各rank各轮同类型均值外推，草稿独立。通信及路由GMM只加变化量。方法一每次Dispatch/Combine目标耗时加14μs；方法二不再叠加；方法三保持目标单层通信耗时不变，仅专家GMM增加TopK对应变化量，目标层数仍按配置外推。</p>',
             '<p>源层间衔接及轮次剩余区间分别保留一次。先按外推前源完整周期均值选rank，各方法共用该rank；吞吐按目标物理卡数均摊。</p>',
             '<table><thead><tr>' + ''.join('<th>' + esc(key) + '</th>' for key in fields) + '</tr></thead><tbody>']
    parts.extend('<tr>' + ''.join('<td>' + esc(row.get(key)) + '</td>' for key in fields) + '</tr>' for row in rows)
    parts += ['</tbody></table><p>Q_card＝1000×BS×目标DP×Neff/(目标周期ms×目标物理卡数)。</p>',
              '<p><a href="u_hotspots.html">U主要耗时简图（时间＋占比）</a> · <a href="最终结果.csv">目标结果</a> · <a href="per_rank.csv">源基线</a> · <a href="layers.csv">源层原值</a> · <a href="round_estimates.csv">逐轮估算</a> · <a href="review.csv">复核记录</a></p>',
              '<small>生成时间：' + esc(report.get('generated_at')) + '</small></html>']
    atomic_text(path, '\n'.join(parts))


def build_cli_excel(report, out, expected_method_set):
    """Require a renderer that honors the exact result set requested by the CLI."""
    import build_ep128_leadership_excel as renderer
    runtime = renderer.runtime_diagnostics()
    print('Excel生成器：' + runtime['renderer_path'] + '（' + runtime['renderer_version'] + '）', flush=True)
    print('Excel写入器：' + runtime['writer_path'] + '（' + runtime['writer_version'] + '）', flush=True)
    destination = Path(out) / ESTIMATE_XLSX
    print('Excel目标文件：' + str(destination.resolve()), flush=True)
    try:
        renderer.build_workbook(destination, report=Path(out) / 'model_architecture_report.json',
                                report_data=report, expected_method_set=expected_method_set,
                                progress=lambda stage: print('Excel阶段：' + stage, flush=True))
    except TypeError as error:
        raise ValueError('Excel生成器接口不匹配或生成失败；请同步更新profile_ep128.py和build_ep128_leadership_excel.py。'
                         + '实际生成器：' + runtime['renderer_path'] + '（' + runtime['renderer_version'] + '）；'
                         + '本次预测已保存在 ' + str((Path(out) / '最终结果.csv').resolve()) + '；原始错误：' + str(error)) from error


class _CaseProgressStream:
    """Label existing rank progress without changing the analysis API."""
    def __init__(self, stream, name):
        self.stream = stream
        self.prefix = '[case ' + str(name).replace('\n', ' ').replace('\r', ' ') + '] '
        self.at_line_start = True

    def write(self, message):
        for part in message.splitlines(keepends=True):
            if self.at_line_start and part:
                self.stream.write(self.prefix)
            self.stream.write(part)
            self.at_line_start = part.endswith(('\n', '\r'))
        return len(message)

    def flush(self):
        self.stream.flush()


def _cli_case_cgroups(controller):
    """Locate the process cgroup and visible ancestors, including remounted hierarchies."""
    root_path = Path('/sys/fs/cgroup')
    groups = [(root_path, root_path, True), (root_path / controller, root_path / controller, False)]
    try:
        memberships = [line.split(':', 2) for line in Path('/proc/self/cgroup').read_text().splitlines()]
        for line in Path('/proc/self/mountinfo').read_text().splitlines():
            left, right = line.split(' - ', 1)
            fields, mounted = left.split(), right.split()
            unified = mounted[0] == 'cgroup2'
            if not unified and not (mounted[0] == 'cgroup' and controller in mounted[2].split(',')):
                continue
            decode = lambda value: re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), value)
            root, mount = Path(decode(fields[3])), Path(decode(fields[4]))
            for hierarchy, controllers, member in memberships:
                if (unified and hierarchy == '0' and not controllers) or (not unified and controller in controllers.split(',')):
                    try:
                        relative = Path(member).relative_to(root)
                    except ValueError:
                        continue
                    if '..' not in relative.parts:
                        groups.append((mount / relative, mount, unified))
    except (OSError, ValueError, IndexError):
        pass
    visited, output = set(), []
    for directory, mount, unified in groups:
        while (directory, unified) not in visited:
            visited.add((directory, unified))
            output.append((directory, unified))
            if directory == mount or mount not in directory.parents:
                break
            directory = directory.parent
    return output


def _cli_case_memory_available():
    """Best-effort host and current/ancestor cgroup memory headroom."""
    import os
    available = []
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                available.append(int(line.split()[1]) * 1024)
                break
    except (OSError, ValueError, IndexError):
        pass
    if not available:
        try:
            available.append(os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))
        except (AttributeError, OSError, ValueError):
            pass
    # On Windows use the standard-library ctypes interface when available.
    if not available and sys.platform == 'win32':
        try:
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in ('total_phys', 'avail_phys', 'total_page',
                    'avail_page', 'total_virtual', 'avail_virtual', 'avail_extended')]
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                available.append(status.avail_phys)
        except (AttributeError, OSError, ValueError):
            pass
    for directory, unified in _cli_case_cgroups('memory'):
        try:
            limit_name, usage_name = ('memory.max', 'memory.current') if unified else ('memory.limit_in_bytes', 'memory.usage_in_bytes')
            limit = int((directory / limit_name).read_text().strip())
            usage = int((directory / usage_name).read_text().strip())
            if 0 < limit < 1 << 60 and usage >= 0:
                available.append(max(0, limit - usage))
        except (OSError, ValueError):
            pass
    return min(available) if available else None


def _cli_case_cpu_budget():
    """Honor affinity and v1/v2 CPU quota, not only the host's reported CPU count."""
    import os
    cpu = max(1, os.cpu_count() or 1)
    try:
        cpu = min(cpu, max(1, len(os.sched_getaffinity(0))))
    except (AttributeError, OSError):
        pass
    for directory, unified in _cli_case_cgroups('cpu'):
        try:
            if unified:
                quota, period = (directory / 'cpu.max').read_text().split()
            else:
                quota = (directory / 'cpu.cfs_quota_us').read_text().strip()
                period = (directory / 'cpu.cfs_period_us').read_text().strip()
            quota, period = int(quota), int(period)
            if quota > 0 and period > 0:
                cpu = min(cpu, max(1, math.ceil(quota / period)))
        except (OSError, ValueError):
            pass
    return cpu


def _cli_case_workers(requested, case_count, granularity='case'):
    """Conservative automatic budget; explicit requests only receive resource warnings."""
    cpu = _cli_case_cpu_budget()
    memory = _cli_case_memory_available()
    low_memory = memory is not None and memory < 4 * 1024 ** 3
    automatic = min(2, cpu, max(1, case_count))
    if low_memory:
        automatic = 1
    workers = min(requested if requested is not None else automatic, max(1, case_count))
    memory_label = '未知' if memory is None else f'{memory / 1024 ** 3:.2f} GiB'
    print(f'执行粒度：{granularity}；进程数={workers}；CPU预算={cpu}；可用内存/容器余量={memory_label}；'
          + ('自动选择' if requested is None else '显式指定'), flush=True)
    if requested is not None and requested > automatic:
        print(f'并行提示：当前自动建议上限为{automatic}；按显式请求执行，更多进程会增加内存、磁盘争用。', flush=True)
    return workers


def _cli_case_complete(index, case, model, target, base, reference_rows):
    """Finalize one case before releasing its potentially large prepared evidence."""
    from contextlib import redirect_stdout
    start = time.perf_counter()
    with redirect_stdout(_CaseProgressStream(sys.stdout, case['name'])):
        print('开始读取与统计；本case内各rank顺序执行', flush=True)
        result = analyze_case(case, model, target, base, reference_rows)
        print(f'测量完成（{time.perf_counter() - start:.2f}s）；开始方法1/方法2估算', flush=True)
        partial = {'cases': [result], 'communication_reference': {'rows': reference_rows}}
        attach_layer_mean_report(partial)
        print(f'统计与估算完成（共{time.perf_counter() - start:.2f}s）', flush=True)
    return {'index': index, 'result': result, 'contract': partial['contract']}


def _cli_case_worker(job, spool_directory):
    """Only file identity crosses IPC; large finalized results stay on local disk."""
    import pickle
    index, case, model, target, base, reference_rows = job
    try:
        payload = _cli_case_complete(index, case, model, target, base, reference_rows)
    except (ValueError, KeyError, OSError, ArithmeticError, TypeError, re.error) as error:
        payload = {'index': index, 'failure': {'case': str(case['name']), 'error': str(error)}}
        print('[case ' + str(case['name']) + '] FAILED: ' + str(error), flush=True)
    destination = Path(spool_directory) / ('case-' + str(index) + '.pickle')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('wb', dir=spool_directory, prefix='.case-', delete=False) as stream:
            temporary = Path(stream.name)
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return index, str(destination)


def _cli_run_case_jobs(jobs, workers):
    """Run one parallel level, restore input order, isolate failures, and clean spools."""
    import multiprocessing
    import pickle
    from concurrent.futures import ProcessPoolExecutor, as_completed
    output = {}
    def failed(job, failure):
        index, case = job[:2]
        known = isinstance(failure, (ValueError, KeyError, OSError, ArithmeticError, TypeError, re.error))
        message = str(failure) if known else 'CASE_WORKER_ERROR: ' + type(failure).__name__ + ': ' + str(failure)
        output[index] = {'index': index, 'failure': {'case': str(case['name']), 'error': message}}
        print('[case ' + str(case['name']) + '] FAILED: ' + message + '；不自动重跑', flush=True)
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            try:
                payload = _cli_case_complete(*job)
            except Exception as error:
                failed(job, error)
            else:
                output[job[0]] = payload
        return [output[index] for index in sorted(output)]
    with tempfile.TemporaryDirectory(prefix='ep128-case-results-') as spool_directory:
        def collect(job, outcome=None, error=None):
            index, case = job[:2]
            try:
                if error is not None:
                    raise error
                expected = Path(spool_directory) / ('case-' + str(index) + '.pickle')
                # Do not load paths supplied by input configuration or arbitrary worker output.
                if outcome != (index, str(expected)):
                    raise ValueError('case worker returned an unexpected result file identity')
                with expected.open('rb') as stream:
                    payload = pickle.load(stream)
                expected.unlink()
                if payload.get('index') != index:
                    raise ValueError('case result index does not match its submitted job')
                output[index] = payload
            except Exception as failure:
                failed(job, failure)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as executor:
            pending = {}
            for job in jobs:
                try:
                    pending[executor.submit(_cli_case_worker, job, spool_directory)] = job
                except Exception as error:
                    collect(job, error=error)
            for future in as_completed(pending):
                job = pending[future]
                try:
                    outcome = future.result()
                except Exception as error:
                    collect(job, error=error)
                else:
                    collect(job, outcome=outcome)
    return [output[index] for index in sorted(output)]


def _cli_rank_worker(job, spool_directory):
    """One rank per job; preserve full case context and return only spool identity."""
    import pickle
    from contextlib import redirect_stdout
    case_index, rank_index, plan = job
    context = {}
    name = str(plan['case']['name']) + ' / rank ' + str(plan['names'][rank_index])
    with redirect_stdout(_CaseProgressStream(sys.stdout, name)):
        try:
            result = _analyze_case_rank(plan, rank_index, context=context)
        except Exception as error:
            known = isinstance(error, (ValueError, KeyError, OSError, ArithmeticError, TypeError, re.error))
            message = str(error) if known else 'RANK_WORKER_ERROR: ' + type(error).__name__ + ': ' + str(error)
            result = {'capture': context.get('capture'), 'failure': message}
            print('FAILED: ' + message + '；不自动重跑', flush=True)
    payload = {'case_index': case_index, 'rank_index': rank_index, 'result': result}
    destination = Path(spool_directory) / f'case-{case_index}-rank-{rank_index}.pickle'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('wb', dir=spool_directory, prefix='.rank-', delete=False) as stream:
            temporary = Path(stream.name)
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return case_index, rank_index, str(destination)


def _cli_run_rank_jobs(jobs, workers=None):
    """Use a single global rank pool and finalize one complete case at a time."""
    import multiprocessing
    import pickle
    from concurrent.futures import ProcessPoolExecutor, as_completed
    output, plans, originals, pending_cases = {}, {}, {}, {}
    rank_jobs = []

    def failed(index, error):
        name = str(originals[index][1]['name'])
        output[index] = {'index': index, 'failure': {'case': name, 'error': str(error)}}
        print('[case ' + name + '] FAILED: ' + str(error) + '；不自动重跑', flush=True)

    for job in jobs:
        index, case, model, target, base, reference_rows = job
        originals[index] = job
        try:
            plan = _case_analysis_plan(case, model, target, base)
        except Exception as error:
            failed(index, error)
            continue
        plans[index], pending_cases[index] = plan, {}
        # Keep each case's ranks contiguous so finished case spools can be
        # consumed promptly, while all jobs share the same process budget.
        rank_jobs.extend((index, rank_index, plan) for rank_index in range(len(plan['names'])))
    worker_count = _cli_case_workers(workers, len(rank_jobs), granularity='rank')
    if not rank_jobs:
        return [output[index] for index in sorted(output)]

    with tempfile.TemporaryDirectory(prefix='ep128-rank-results-') as spool_directory:
        def destination(index, rank_index):
            return Path(spool_directory) / f'case-{index}-rank-{rank_index}.pickle'

        def finalize(index):
            plan, identities = plans[index], pending_cases[index]
            rank_results = []
            try:
                for rank_index in range(len(plan['names'])):
                    outcome, error = identities[rank_index]
                    if error is not None:
                        rank_results.append({'failure': 'RANK_WORKER_ERROR: ' + type(error).__name__ + ': ' + str(error)})
                        continue
                    expected = destination(index, rank_index)
                    try:
                        if outcome != (index, rank_index, str(expected)):
                            raise ValueError('rank worker returned an unexpected result file identity')
                        with expected.open('rb') as stream:
                            payload = pickle.load(stream)
                        if payload.get('case_index') != index or payload.get('rank_index') != rank_index:
                            raise ValueError('rank result identity does not match its submitted job')
                        rank_results.append(payload['result'])
                    except Exception as error:
                        rank_results.append({'failure': 'RANK_WORKER_ERROR: ' + type(error).__name__ + ': ' + str(error)})
                    finally:
                        expected.unlink(missing_ok=True)
                result = _assemble_case_analysis(plan, rank_results)
                # The assembler and the estimate temporarily share prepared
                # lists. Drop rank wrappers before attaching/releasing them.
                rank_results.clear()
                partial = {'cases': [result], 'communication_reference': {'rows': originals[index][5]}}
                print('[case ' + str(plan['case']['name']) + '] 全部rank完成；开始方法1/方法2估算', flush=True)
                attach_layer_mean_report(partial)
                output[index] = {'index': index, 'result': result, 'contract': partial['contract']}
                print('[case ' + str(plan['case']['name']) + '] 统计与估算完成', flush=True)
            except Exception as error:
                failed(index, error)
            finally:
                rank_results.clear()
                for rank_index in range(len(plan['names'])):
                    destination(index, rank_index).unlink(missing_ok=True)
                del pending_cases[index]
                del plans[index]

        def collect(job, outcome=None, error=None):
            index, rank_index, _ = job
            pending_cases[index][rank_index] = (outcome, error)
            if len(pending_cases[index]) == len(plans[index]['names']):
                finalize(index)

        if worker_count <= 1 or len(rank_jobs) <= 1:
            for job in rank_jobs:
                try:
                    outcome = _cli_rank_worker(job, spool_directory)
                except Exception as error:
                    collect(job, error=error)
                else:
                    collect(job, outcome=outcome)
        else:
            with ProcessPoolExecutor(max_workers=worker_count, mp_context=multiprocessing.get_context('spawn')) as executor:
                pending = {}
                for job in rank_jobs:
                    try:
                        pending[executor.submit(_cli_rank_worker, job, spool_directory)] = job
                    except Exception as error:
                        collect(job, error=error)
                for future in as_completed(pending):
                    job = pending[future]
                    try:
                        outcome = future.result()
                    except Exception as error:
                        collect(job, error=error)
                    else:
                        collect(job, outcome=outcome)
    return [output[index] for index in sorted(output)]


def _cli_positive_workers(value):
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError('--workers需要正整数') from error
    if number <= 0:
        raise argparse.ArgumentTypeError('--workers需要正整数')
    return number


def _fixed_overlap_input(case, rank, base):
    # Explicit manifests can be reused even if the other ranks' files are
    # unavailable on this machine. Resolve only the requested rank's input.
    if case.get('inputs') is not None:
        if not isinstance(case['inputs'], list):
            raise ValueError('inputs must be a list of explicit rank inputs')
        selected = [item for item in case['inputs'] if isinstance(item, dict) and item.get('rank') == rank]
        if len(selected) != 1:
            raise ValueError(f'Expected one explicit input for rank {rank}, found {len(selected)}')
        files, _ = case_inputs({'inputs': selected}, base)
        return files[0]
    files, ranks = case_inputs(case, base)
    if rank not in ranks:
        raise ValueError(f'Rank {rank} absent from discovered inputs')
    path = files[ranks.index(rank)]
    if rank_name(path, 0) == 'trace0':
        raise ValueError('Specify an explicit input rank when the capture path has no rank marker')
    return path


def _run_fixed_rank_u_overlap(config, base, rank, out):
    from ep128_next_main_overlap import ROUND_FIELDS, summarize_next_main_overlap

    model = referenced_object(config['sample_model'], base, 'sample_model')
    validate_models(model, None)
    seen, summaries, rounds, captures = set(), [], [], []
    for item in config['cases']:
        name = item.get('name', 'unnamed') if isinstance(item, dict) else 'invalid'
        identity = {'case': str(name), 'rank': rank, 'bs': None, 'S': None}
        evidence = {**identity, 'error': None}
        phase_rows = []
        try:
            case = normalize_case(config.get('defaults', {}), item, base)
            identity.update(case=case['name'], bs=case['bs'], S=case['draft_tokens'])
            evidence.update(identity)
            if case['name'] in seen:
                raise ValueError('Duplicate case name: ' + case['name'])
            seen.add(case['name'])
            path = _fixed_overlap_input(case, rank, base)
            print(f'固定 rank 统计 {case["name"]} / {rank}: {path}', flush=True)
            capture = read_capture(path, rank)
            evidence.update(kernel_path=capture['path'], kernel_sha256=capture['sha256'])
            measured = measure_capture(capture, model, case, base)
            slug = re.sub(r'[^\w.-]+', '_', case['name'])[:48] or 'case'
            suffix = hashlib.sha256(case['name'].encode()).hexdigest()[:8]
            detail_dir = out / 'step_residual_details' / (slug + '-' + suffix)
            diagnostic = residual_analyze_capture(
                capture, measured, detail_dir, trace_path=_case_trace_path(case, rank, base), case=case,
                progress=lambda message: print('    ' + message, flush=True), include_next_main_overlap=True)
            phase_rows = diagnostic['next_main_overlap']
            evidence.update(trace=diagnostic['trace'], stage_details_csv=diagnostic['stages_csv'],
                            source_links_csv=diagnostic['source_links_csv'])
            if not any(row['stage_status'] == 'MATCHED' for row in phase_rows):
                evidence['error'] = 'No recognized stage 13/14 anchors'
        except (ValueError, KeyError, OSError, ArithmeticError, TypeError, csv.Error, sqlite3.Error, re.error) as error:
            evidence['error'] = str(error)
        if evidence['error']:
            print(f'  {name} / {rank}: {evidence["error"]}', flush=True)
        summaries.extend(summarize_next_main_overlap(phase_rows, identity, case_error=evidence['error']))
        rounds.extend({**identity, **row} for row in phase_rows)
        captures.append(evidence)

    def order(row):
        return (row['S'] is None, row['S'] or 0, row['bs'] or 0, row['case'])

    summaries.sort(key=order)
    rounds.sort(key=order)
    captures.sort(key=order)
    for name, fields, rows in (
        ('u_next_main_overlap_rounds.csv', ROUND_FIELDS, rounds),
        ('u_next_main_overlap_summary.csv', tuple(summaries[0]), summaries),
    ):
        with residual_csv(out / name, fields) as writer:
            writer.writerows(rows)
    atomic_json(out / 'u_next_main_overlap.json', {
        'profile_version': PROFILE_VERSION, 'rank': rank, 'cases': captures, 'summary': summaries,
        'scope': {
            'rank': 'exact rank label across cases; no source-rank selection or extrapolation',
            'device': 'stage wall is CSV task union plus uncovered; only aligned trace DMA in CSV gaps adds to the union',
            'host': 'wall spans of uniquely attributed CPU source events; deduplicated and unioned separately per phase',
            'draft_graph': 'recorded Task ID 0 to last same-Model-ID draft task; task metric intersects recorded draft-ID CSV execution union',
            'interpretation': 'temporal overlap of linked calls, without critical-path attribution; uncovered time has no assigned wait cause',
            'missing': 'null/blank when unavailable; each metric reports its own contributing round count',
        },
    })
    print('固定 rank U13/14 对比: ' + str((out / 'u_next_main_overlap_summary.csv').resolve()), flush=True)
    return int(any(row['error'] for row in captures))


def main():
    parser = argparse.ArgumentParser(description='按HC层均值外推目标周期与单卡吞吐；标准库离线统计')
    parser.add_argument('cases', nargs='?', type=Path, help='原采样cases配置')
    parser.add_argument('--version', action='version', version='EP128 profile ' + PROFILE_VERSION)
    parser.add_argument('--out', type=Path, default=Path('ep128_report'))
    parser.add_argument('--excel', action='store_true', help='同时导出10T模型推理估算Excel')
    parser.add_argument('--comm-reference', type=Path, help='原通信参考表')
    parser.add_argument('--bound-profile', type=Path, help='显式源逻辑NPU硬件及有效工作量依据；可在已有JSON上离线补充')
    parser.add_argument('--list-inputs', action='store_true', help='只核对输入文件，不读取CSV')
    parser.add_argument('--inventory', type=Path, help='查看少量CSV的字段和设备任务数量')
    parser.add_argument('--u-overlap-rank', metavar='RANK',
                        help='离线仅分析此 rank 的 U 第13/14阶段及草稿执行期间的 Host 重叠')
    parser.add_argument('--u-hotspots-report', type=Path, metavar='REPORT',
                        help='仅从已有报告目录或model_architecture_report.json重绘U主要耗时；不读取采样/trace')
    parser.add_argument('--u-top', type=int, default=5, metavar='N',
                        help='U简图展示耗时前N个父阶段，其余合计；1..15，默认5')
    parser.add_argument('--u-hotspots-rank', metavar='RANK',
                        help='U简图固定使用此rank；默认沿用各case保存的源rank')
    parser.add_argument('--u-hotspots-case', action='append', metavar='CASE',
                        help='仅重绘模式下筛选case；可重复填写')
    parser.add_argument('--u-swimlane-json', type=Path, metavar='JSON',
                        help='直接从已有完整/代表轮泳道JSON画图，不读CSV/trace；输出额外图表统计sheet及HTML')
    parser.add_argument('--u-swimlane-rank', default='dp4', metavar='RANK', help='泳道固定rank，默认dp4')
    parser.add_argument('--u-swimlane-report', type=Path, metavar='REPORT',
                        help='可选已有model_architecture_report.json，将泳道并入完整Excel的额外图表统计页')
    parser.add_argument('--workers', type=_cli_positive_workers, default=None,
                        help='总分析进程数；默认最多2，低内存自动用1；--workers 1串行')
    parser.add_argument('--parallel', choices=('case', 'rank'), default='case',
                        help='并行任务粒度；case按case并行（默认），rank用一个全局池处理各case的rank')
    args = parser.parse_args()
    if not 1 <= args.u_top <= 15:
        parser.error('--u-top必须为1..15的整数')
    if args.u_swimlane_json:
        if (args.cases or args.inventory or args.list_inputs or args.excel or args.u_overlap_rank
                or args.u_hotspots_report or args.u_hotspots_case or args.bound_profile or args.comm_reference
                or args.workers is not None or args.parallel != 'case'):
            parser.error('--u-swimlane-json是只读已有JSON的绘图模式，请单独运行')
        from build_ep128_leadership_excel import build_swimlane_workbook, build_workbook
        out = _source_path(args.out)
        source = _source_path(args.u_swimlane_json)
        report_source = _source_path(args.u_swimlane_report) if args.u_swimlane_report else None
        if report_source is not None and _io_path(report_source).is_dir():
            report_source = report_source / 'model_architecture_report.json'
        destination = out / 'u_swimlane.xlsx'
        protected = {source} | ({report_source} if report_source is not None else set())
        if any(p in protected for p in (destination, destination.with_suffix('.html'))):
            parser.error('泳道绘图输出不能覆盖输入JSON')
        progress = lambda message: print('泳道绘图：' + message, flush=True)
        try:
            if report_source is None:
                path = build_swimlane_workbook(destination, swimlane_json=source, rank=args.u_swimlane_rank, progress=progress)
            else:
                path = build_workbook(destination, report=report_source, swimlane_json=source,
                                      swimlane_rank=args.u_swimlane_rank, progress=progress)
        except (OSError, ValueError, TypeError, KeyError) as error:
            parser.error('泳道绘图失败：' + type(error).__name__ + ': ' + str(error))
        print('Excel（额外图表统计页）：' + str(path.resolve()), flush=True)
        print('可缩放HTML泳道：' + str(path.with_suffix('.html').resolve()), flush=True)
        return 0
    if args.u_swimlane_report:
        parser.error('--u-swimlane-report只能与--u-swimlane-json一起使用')
    if args.u_hotspots_report:
        if (args.cases or args.inventory or args.list_inputs or args.excel or args.u_overlap_rank
                or args.bound_profile or args.comm_reference or args.workers is not None or args.parallel != 'case'):
            parser.error('--u-hotspots-report是只读已有报告的快速重绘模式，请单独运行')
        from ep128_u_hotspots import export_u_hotspots
        source = args.u_hotspots_report.expanduser()
        if _io_path(source).is_dir():
            source = source / 'model_architecture_report.json'
        print('U简图：只读取已有报告 ' + str(source.resolve()) + '，不读取kernel CSV或trace。', flush=True)
        report = json.loads(_io_path(source).read_text(encoding='utf-8-sig'))
        paths = export_u_hotspots(report, args.out, top=args.u_top, rank=args.u_hotspots_rank, names=args.u_hotspots_case)
        matched = sum(panel['status'] == 'MATCHED' for panel in paths['panels'])
        print(f'U简图重绘完成：{matched}/{len(paths["panels"])}个case可绘图；版本 {PROFILE_VERSION}', flush=True)
        for panel in paths['panels']:
            if panel['status'] != 'MATCHED':
                print(f'  {panel["case"]} / {panel["rank"]}：未绘图；{panel["reason"]}', flush=True)
        print('U主要耗时横向图：' + str(paths['html'].resolve()), flush=True)
        print('可编辑Excel：' + str(paths['xlsx'].resolve()), flush=True)
        print('时间和占比CSV：' + str(paths['csv'].resolve()), flush=True)
        return int(not paths['panels'] or any(panel['status'] != 'MATCHED' for panel in paths['panels']))
    if args.u_hotspots_case:
        parser.error('--u-hotspots-case仅用于--u-hotspots-report快速重绘')
    if args.u_overlap_rank and (args.inventory or args.list_inputs or args.excel or args.bound_profile
                                or args.comm_reference or args.workers not in (None, 1) or args.parallel != 'case'):
        parser.error('--u-overlap-rank 为单 rank 离线诊断模式，请单独运行')
    print('统计脚本：' + str(Path(__file__).resolve()) + '（' + PROFILE_VERSION + '）', flush=True)
    if args.inventory:
        if args.cases or args.list_inputs or args.excel:
            parser.error('--inventory不能与cases/list-inputs/excel组合')
        for index, path in enumerate(find_files(str(args.inventory), Path.cwd())[:2]):
            capture = read_capture(path, 'trace' + str(index))
            print(json.dumps({key: value for key, value in capture.items() if key != 'tasks'}, ensure_ascii=False))
            print('device task records:', len(capture['tasks']))
        return 0
    if args.cases is None:
        parser.error('provide cases JSON or --inventory')
    if args.list_inputs and args.excel:
        parser.error('--list-inputs不能与--excel组合')
    if args.list_inputs:
        print('输入清单模式：只查找文件，不读取CSV内容、不生成报告。', flush=True)
        print('脚本：' + str(Path(__file__).absolute()), flush=True)
        print('配置：' + str(args.cases.absolute()), flush=True)
    config = json.loads(_io_path(args.cases).read_text(encoding='utf-8-sig'))
    bound_profile = validate_bound_profile(json.loads(_io_path(args.bound_profile).read_text(encoding='utf-8-sig'))) if args.bound_profile else None
    if type(config.get('schema_version')) is not int or config['schema_version'] != SCHEMA_VERSION:
        raise ValueError('Use the V2 example manifest (schema_version=2)')
    if not isinstance(config.get('cases'), list) or not config['cases']:
        raise ValueError('cases must be a nonempty list')
    defaults = config.get('defaults', {})
    if not isinstance(defaults, dict):
        raise ValueError('defaults must be an object')
    base = _source_path(args.cases).parent
    if args.list_inputs:
        return list_inputs(config, base)
    if args.u_overlap_rank:
        return _run_fixed_rank_u_overlap(config, base, args.u_overlap_rank, args.out)
    model = referenced_object(config['sample_model'], base, 'sample_model')
    target = referenced_object(config['target_model'], base, 'target_model') if config.get('target_model') is not None else None
    validate_models(model, target)
    reference_path = args.comm_reference
    if reference_path is None:
        configured_reference = config.get('communication_reference')
        candidate = Path(__file__).resolve().parent / 'ep_comm_reference_20261028/raw.csv'
        reference_path = base / configured_reference if configured_reference else candidate if candidate.is_file() else None
    reference_error = None
    try:
        reference_rows = read_reference(reference_path)
    except (OSError, ValueError, csv.Error) as error:
        reference_rows, reference_error = [], str(error)
        print('通信参考不可用，方法1继续：' + reference_error, flush=True)
    report = {'schema_version': SCHEMA_VERSION, 'generated_at': datetime.now(timezone.utc).isoformat(),
              'source_kind': 'offline_kernel_csv', 'profile_version': PROFILE_VERSION, 'cases': [], 'failures': [],
              'communication_reference': {'path': str(reference_path) if reference_path is not None else None,
                                          'unit': 'unknown; ratios cancel common units', 'rows': reference_rows,
                                          'error': reference_error},
              'contract': {'source_depth': '8 main + 3 draft', 'timestamps': 'integer ns', 'timings': 'ms',
                           'throughput': 'new output token/s/physical card',
                           'projection': 'select shared rank by retained source full-cycle mean before extrapolation; exclude main0 reference; per-rank per-round attention means'}}
    seen, jobs, failed = set(), [], {}
    for index, item in enumerate(config['cases']):
        name = item.get('name', 'unnamed') if isinstance(item, dict) else 'invalid'
        print('统计 ' + str(name), flush=True)
        try:
            if name in seen:
                raise ValueError('Duplicate case name: ' + name)
            seen.add(name)
            case = normalize_case(defaults, item, base)
            slug = re.sub(r'[^\w.-]+', '_', case['name'])[:48] or 'case'
            suffix = hashlib.sha256(case['name'].encode()).hexdigest()[:8]
            case['_step_residual_dir'] = str((args.out / 'step_residual_details' / (slug + '-' + suffix)).resolve())
            case_target = referenced_object(case['target_model'], base, 'case.target_model') if case.get('target_model') is not None else target
            validate_models(model, case_target)
            jobs.append((index, case, model, case_target, base, reference_rows))
        except (ValueError, KeyError, OSError, ArithmeticError, TypeError, re.error) as error:
            failed[index] = {'case': str(name), 'error': str(error)}
            print('  FAILED: ' + str(error), flush=True)
    if args.parallel == 'rank':
        outcomes = _cli_run_rank_jobs(jobs, args.workers)
    else:
        workers = _cli_case_workers(args.workers, len(jobs))
        outcomes = _cli_run_case_jobs(jobs, workers)
    for payload in outcomes:
        if 'failure' in payload:
            failed[payload['index']] = payload['failure']
        else:
            report['cases'].append(payload['result'])
            report['contract'].update(payload['contract'])
    report['failures'] = [failed[index] for index in sorted(failed)]
    if not report['cases']:
        # Keep the contract identical even when no case reached finalization.
        attach_layer_mean_report(report)
    report = refresh_report_operator_bounds(report, bound_profile)
    for result in report['cases']:
        print_case_result(result)
    export_report(report, args.out, reference_rows, progress=lambda message: print(message, flush=True),
                  u_top=args.u_top, u_rank=args.u_hotspots_rank)
    print('结果: ' + str((args.out / 'report.html').resolve()), flush=True)
    if args.excel:
        build_cli_excel(report, args.out, 'layer_mean_methods')
        print('Excel: ' + str((args.out / ESTIMATE_XLSX).resolve()), flush=True)
    return int(bool(report['failures']) or not layer_mean_complete(report))


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError) as error:
        print('ERROR: ' + str(error), file=sys.stderr)
        raise SystemExit(1)
