#!/usr/bin/env python3
"""Recover explicit AICPU/AICore evidence from existing fixed-rank captures.

Read original CSV/trace directly, or reuse saved swimlane rounds and submission
proof. No model, benchmark, accelerator package or new sample is required.
Direct mode checks the trace clock then reads its native device metadata;
saved mode verifies hashes and reuses its aligned clock. Unknown engine types
and clock failures remain explicit. Python 3.10+, standard library only.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, redirect_stdout
import csv
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import profile_ep128 as core
from ep128_json_stream import iter_case_index, read_json as stream_read_json
from ep128_device_engines import build_engine_summary
from ep128_device_engine_output import merge_case_csvs, save_case
from ep128_swimlane_links import export_device_catalog
from ep128_swimlane_trace import collect_host_events


VERSION = "20261130.3.direct_captures"
SCHEMA = "u_device_engine_export_v1"
_TASK_IDENTITY = ("source_kind", "csv_row_index", "trace_event_index", "name", "op_type",
                  "start_ns", "end_ns", "device_id", "stream_id", "task_id", "model_id",
                  "context_id", "batch_id", "subtask_id")


def read_json(path):
    return stream_read_json(path)


def stamp(path):
    info = core._io_path(path).stat()
    return info.st_size, info.st_mtime_ns


def saved_cases(source, rank, names=None, progress=None):
    """Index identities without materializing any saved case/proof tree."""
    source = core._source_path(source)
    index_paths = None
    status_rows = None
    if core._io_path(source).is_dir():
        status_path = source / ("u_swimlane_" + rank + "_status.csv")
        if names is not None and core._io_path(status_path).is_file():
            with core._io_path(status_path).open(encoding="utf-8-sig", newline="") as stream:
                status_rows = list(csv.DictReader(stream))
            for row in status_rows:
                if row.get("case") in names and row.get("rank") == rank and row.get("status") == "ERROR" and (
                        row.get("bs") in (None, "") or row.get("S") in (None, "")):
                    raise ValueError("Saved case " + row["case"] + " / " + rank +
                        " is ERROR and has no BS/S metadata. It cannot supply verified saved rounds. "
                        "Use --from-captures to read original CSV/trace offline; saved error=" + str(row.get("error", ""))[:300])
        progress_file = source / ("u_swimlane_" + rank + "_progress.json")
        if core._io_path(progress_file).is_file():
            paths = []
            root = source.resolve()
            for raw in read_json(progress_file).get("checkpoint_files", []):
                path = core._source_path(source / raw)
                if not path.is_relative_to(root):
                    raise ValueError("Checkpoint path escapes the saved output directory")
                paths.append(path)
            if not paths:
                raise ValueError("No completed case checkpoints in saved output")
            # A complete status table is a small ordered hint, not proof. The
            # selected checkpoint's own case/rank is always verified below.
            if status_rows is not None:
                rows = status_rows
                keys = [row.get("case") for row in rows]
                if (len(rows) == len(paths) and len(set(keys)) == len(keys)
                        and all(isinstance(key, str) and key for key in keys)
                        and all(row.get("rank") == rank for row in rows)):
                    index_paths = [path for path, row in zip(paths, rows) if row["case"] in names]
        else:
            paths = [source / ("u_swimlane_" + rank + ".json")]
    else:
        paths = [source]
    found = {}
    for path in paths if index_paths is None else index_paths:
        if progress:
            progress("Indexing saved case headers: " + str(path))
        indexed = iter_case_index(path, rank, names, progress=progress)
        if set(found).intersection(indexed):
            raise ValueError("Duplicate saved case identity across checkpoints")
        found.update(indexed)
    return found, paths


def load_case(reference, projection=False):
    selection = {key: None for key in ("case", "rank", "bs", "S", "status", "kernel_sha256", "rounds",
                 "trace", "host_events", "suggested_round_id")} if projection else None
    if projection:
        selection["device_task_links"] = {key: None for key in (
            "device_tasks", "links", "task_edges", "source_events", "task_round_bindings",
            "status", "trace_sha256", "clock_alignment_status")}
    if "stream_range" in reference:
        path = reference["path"]
        if list(stamp(path)) != reference["source_stamp"]:
            raise ValueError("Saved JSON changed after case indexing")
        start, end = reference["stream_range"]
        result = stream_read_json(path, start=start, end=end, select_fields=selection)
        if result.get("case") != reference["case_name"] or result.get("rank") != reference["rank"]:
            raise ValueError("Saved case/rank identity changed after indexing")
        return result
    # Small in-memory references remain supported by the public analysis API.
    if not reference["single_case"]:
        result = reference["inline"]
        return {key: result[key] for key in selection if key in result} if projection else result
    return stream_read_json(reference["path"], select_fields=selection)


def identity(task):
    return tuple(None if task.get(key) is None else str(task[key]) for key in _TASK_IDENTITY)


def device_rounds(rounds):
    return [{key: row[key] for key in ("round_id", "start_ns", "end_ns", "origin_ns", "duration_ns",
             "u_ns", "regions", "u_windows", "stage_status") if key in row} for row in rounds]


def reuse_sources(previous, fresh, round_ids):
    """Attach unchanged proofs only to identical task keys AND native identity.

    A new trace-only task has no saved source. Time containment does not fill
    that gap. Trace/CSV ambiguity can only downgrade the original confidence.
    """
    old = previous.get("device_task_links") or {}
    clock = previous.get("trace") or {}
    if (previous.get("status") == "ERROR" or clock.get("status") != "ALIGNED_X_EVENTS"
            or old.get("clock_alignment_status") != "ALIGNED_X_EVENTS"
            or not old.get("trace_sha256") or old.get("trace_sha256") != fresh.get("trace_sha256")
            or clock.get("sha256") != fresh.get("trace_sha256")):
        fresh["source_reuse"] = {"status": "UNAVAILABLE_UNVERIFIED_SAVED_PROOF", "reused_links": 0,
            "source_resolver_repeated": False, "reason": "Saved case/source clock or trace hash is not verified"}
        return fresh
    old_by_key = {task["task_key"]: task for task in old.get("device_tasks", [])}
    new_by_key = {task["task_key"]: task for task in fresh["device_tasks"]}
    if len(old_by_key) != len(old.get("device_tasks", [])):
        raise ValueError("Saved task keys are ambiguous; cannot reuse source proof")
    compatible = {key for key, task in new_by_key.items() if key in old_by_key
                  and identity(task) == identity(old_by_key[key])
                  and task.get("catalog_identity_status") == old_by_key[key].get("catalog_identity_status")}
    fresh["links"] = [link for link in old.get("links", []) if link.get("task_key") in compatible]
    fresh["task_edges"] = [edge for edge in old.get("task_edges", []) if edge.get("task_key") in compatible]
    fresh["source_events"] = old.get("source_events", [])
    fresh["task_round_bindings"].extend(binding for binding in old.get("task_round_bindings", [])
        if binding.get("task_key") in compatible and binding.get("round_id") in round_ids
        and binding.get("relation") != "DEVICE_CYCLE_OVERLAP")
    fresh["source_reuse"] = {"status": "REUSED_UNCHANGED_PROOF" if fresh["links"] else "NO_REUSABLE_TASK_PROOF",
        "saved_source_status": old.get("status"), "compatible_saved_tasks": len(compatible),
        "reused_links": len(fresh["links"]), "new_or_incompatible_tasks": len(new_by_key)-len(compatible),
        "source_resolver_repeated": False,
        "scope": "Original saved proof only; newly recovered tasks have no invented submitter"}
    return fresh


def analyze_case(item, config, base, rank, reference, round_ids=(), progress=print):
    result = {"case": item["name"], "rank": rank, "status": "ERROR", "error": None,
              "export_version": VERSION, "rounds": [], "trace_passes": 0}
    capture = previous = host = fresh = selected = rounds = None
    catalog_ready = False
    needs_csv_fallback = False
    try:
        previous = load_case(reference, projection=True)
        if previous.get("case") != item["name"] or previous.get("rank") != rank:
            raise ValueError("Saved case/rank differs from requested case/rank")
        case = core.normalize_case(config.get("defaults", {}), item, base, capture_purpose="host_stack_diagnostic")
        result.update(bs=case["bs"], S=case["draft_tokens"])
        if previous.get("bs") != case["bs"] or previous.get("S") != case["draft_tokens"]:
            def shown(value):
                text = repr(value)[:100] if value is None or type(value) in (str, int, float, bool) else "<non-scalar>"
                return text + " (" + type(value).__name__ + ")"
            raise ValueError("Saved BS/S differs from cases JSON: saved bs=" + shown(previous.get("bs")) +
                ", S=" + shown(previous.get("S")) + "; normalized cases bs=" + shown(case["bs"]) +
                ", S=" + shown(case["draft_tokens"]) + "; checkpoint=" + str(reference["path"]))
        kernel = core._source_path(core._fixed_overlap_input(case, rank, base))
        trace = core._source_path(core._case_trace_path(case, rank, base) or kernel.parent / "trace_view.json")
        before = {kernel: stamp(kernel)}
        progress("Reading existing CSV; verifying saved kernel SHA256")
        capture = core.read_capture(kernel, rank)
        if not previous.get("kernel_sha256") or capture["sha256"] != previous["kernel_sha256"]:
            raise ValueError("Kernel SHA256 differs from saved round/source evidence; use matching captures")
        rounds = previous.get("rounds") or []
        names = [row["round_id"] for row in rounds]
        if len(set(names)) != len(names) or not rounds:
            raise ValueError("Saved HC rounds missing or ambiguous")
        if set(round_ids)-set(names):
            raise ValueError("Requested round is not present in this saved case")
        selected = [row for row in rounds if not round_ids or row["round_id"] in round_ids]
        if any(int(row["end_ns"]) <= int(row["start_ns"]) for row in selected):
            raise ValueError("Invalid saved round interval")
        result.update(kernel_path=str(kernel), kernel_sha256=capture["sha256"], trace_path=str(trace),
                      saved_case_file=reference["path"], rounds=selected,
                      saved_round_count=len(rounds), selected_round_count=len(selected),
                      suggested_round_id=previous.get("suggested_round_id"))
        if "stream_range" in reference:
            result["saved_case_reference"] = {key: reference[key] for key in
                ("path", "stream_range", "case_name", "rank", "source_sha256", "source_stamp")}
        del names, rounds, case
        fresh = export_device_catalog(capture, selected)
        clock = previous.get("trace") or {}
        result["trace"] = clock
        result["device_task_links"] = fresh
        catalog_ready = True
        if clock.get("status") == "ALIGNED_X_EVENTS" and clock.get("sha256") and clock.get("clock_offset_ns") is not None:
            before[trace] = stamp(trace)
            # The parsed capture is enough for exception fallback. Do not keep
            # an entire redundant CSV-only catalog while collecting the trace.
            result.pop("device_task_links")
            fresh = None
            progress("Trace pass 1/1: restoring explicit engine fields and process/thread metadata")
            host = collect_host_events(core, trace, int(clock["clock_offset_ns"]), clock["sha256"], progress,
                                       retain_device_events=True, device_trace_metadata=clock)
            result["trace_passes"] = 1
            progress("Building device catalog: " + format(len(capture["tasks"]), ",") + " CSV tasks / " +
                     format(len(host["trace_device_events"]), ",") + " retained device observations")
            fresh = export_device_catalog(capture, selected, trace_device_events=host["trace_device_events"],
                                          trace_meta=clock, offset=int(clock["clock_offset_ns"]))
            fresh["device_event_scan"] = host.get("device_event_scan", {})
            result["host_scan"] = {key: value for key, value in host.items() if key not in ("events", "trace_device_events")}
            # export_device_catalog owns copies of its retained observations;
            # the original scan's task/Host lists are no longer needed.
            host = None
            host_reusable = previous.get("status") != "ERROR"
            result["host_events"] = previous.get("host_events", []) if host_reusable else []
            if not host_reusable:
                result["rounds"] = device_rounds(selected)
            result["device_task_links"] = reuse_sources(previous, fresh, {row["round_id"] for row in selected})
            result["status"] = "READY"
        else:
            # CSV engine labels and device cycles are still usable, but no old
            # Host/source coordinates are trusted under a failed trace clock.
            result["rounds"] = device_rounds(selected)
            result["status"] = "CSV_ONLY_CLOCK_UNALIGNED"
            result["error"] = "Original trace clock not aligned; CSV evidence retained without Host attribution"
        # Retained proof and selected rounds now belong to result. Old task
        # catalogs, unused source observations and unselected rounds do not.
        previous = fresh = selected = None
        if any(stamp(path) != info for path, info in before.items()):
            raise ValueError("A source input changed during engine export")
        progress("Classifying native engine evidence and unioning recorded task intervals")
        result["device_engines"] = build_engine_summary(result)
        capture = None
    except Exception as error:
        message = type(error).__name__ + ": " + str(error)
        # Source-parse tracebacks can retain large temporary decoder/scan trees.
        # Python 3.10 also retains the handler's saved traceback until except
        # exits, so only prepare the failure here; allocate fallback below.
        error.__traceback__ = None
        previous = host = fresh = selected = rounds = None
        result.update(status="ERROR", error=message)
        # A failed SHA/clock check must not expose inherited Host attribution.
        result.pop("host_events", None)
        result["rounds"] = device_rounds(result.get("rounds", []))
        result["trace"] = {"status": "REJECTED_REUSE", "original_status": (result.get("trace") or {}).get("status")}
        result.pop("device_task_links", None)
        result.pop("device_engines", None)
        needs_csv_fallback = catalog_ready
    if needs_csv_fallback:
        result["device_task_links"] = export_device_catalog(capture, result.get("rounds", []))
        result["device_engines"] = build_engine_summary(result)
    capture = None
    return result


def analyze_capture_case(item, config, base, rank, round_ids=(), expected_bs=None, expected_s=None, progress=print):
    from ep128_device_engine_capture import analyze_capture_case as direct_capture
    return direct_capture(item, config, base, rank, round_ids, expected_bs, expected_s, progress)


def union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return sum(b-a for a, b in merged)


def phases(entry):
    """Intersect recorded tasks with HC/U windows, never rename U as CPU work."""
    summary = entry.get("device_engines") or {}
    tasks = {task["task_key"]: task for task in summary.get("tasks", [])}
    rounds = {row["round_id"]: row for row in entry.get("rounds", [])}
    for group in summary.get("groups", []):
        row = rounds[group["round_id"]]
        regions = [{"phase": key, **region} for key, region in (row.get("regions") or {}).items()]
        regions += [{"phase": "U"+str(stage["stage_number"]), **stage}
                    for window in row.get("u_windows", []) for stage in window.get("stages", [])]
        for region in regions:
            left, right = int(region["start_ns"]), int(region["end_ns"])
            intervals, keys = [], []
            for key in group["task_keys"]:
                task = tasks[key]
                a, b = max(left, int(task["start_ns"])), min(right, int(task["end_ns"]))
                if b > a:
                    intervals.append((a, b))
                    keys.append(key)
            # This table is a positive interval-intersection index, not a
            # Cartesian product of every unresolved task with every U stage.
            # Empty rows would add millions of artificial zero measurements.
            if not intervals:
                continue
            yield {"case": entry["case"], "rank": entry["rank"], "round_id": row["round_id"],
                "device_id": group.get("device_id"), "device_partition": group.get("device_partition"),
                "engine_classification": group["engine_classification"],
                "physical_engine_classification": group.get("physical_engine_classification"),
                "activity_class": group.get("activity_class"), "phase": region["phase"],
                "record_scope": group.get("record_scope"), "physical_timing_eligible": group.get("physical_timing_eligible"),
                "phase_start_ns": str(left), "phase_end_ns": str(right), "phase_duration_ms": (right-left)/1e6,
                "observed_tasks": len(keys), "recorded_task_sum_ms": sum(b-a for a,b in intervals)/1e6,
                "recorded_task_union_ms": union(intervals)/1e6,
                "scope": "Task-interval overlap only; not core busy, utilization, CPU wait or critical-path saving"}


def write_tables(entries, out, rank, progress=None):
    fields = {
        "tasks": ("case", "rank", "task_key", "name", "source_kind", "csv_row_index", "trace_event_index",
                  "device_id", "resolved_device_id", "stream_id", "task_id", "engine_classification",
                  "physical_engine_classification", "activity_class", "engine_status", "aggregate_eligible",
                  "record_scope", "physical_timing_eligible", "trace_pid", "trace_tid",
                  "start_ns", "end_ns", "duration_ns", "duration_ms", "engine_evidence_json"),
        "rounds": ("case", "rank", "round_id", "device_id", "device_partition", "engine_classification",
                   "physical_engine_classification", "activity_class", "task_count", "zero_duration_task_count",
                   "record_scope", "physical_timing_eligible",
                   "task_duration_sum_ns", "interval_union_ns", "span_ns", "task_duration_sum_ms", "recorded_task_union_ms",
                   "round_duration_ms", "round_recorded_fraction", "scope"),
        "phases": ("case", "rank", "round_id", "device_id", "device_partition", "engine_classification",
                   "physical_engine_classification", "activity_class", "phase", "phase_start_ns", "phase_end_ns",
                   "record_scope", "physical_timing_eligible",
                   "phase_duration_ms", "observed_tasks", "recorded_task_sum_ms", "recorded_task_union_ms", "scope"),
        "status": ("case", "rank", "bs", "S", "status", "trace_status", "trace_passes", "task_count",
                   "AICPU", "AICORE", "AIVECTOR", "MIXED_AICORE", "COMMUNICATION", "DMA", "CONTROL", "UNKNOWN", "CONFLICT",
                   "physical_AICPU_tasks", "physical_AICORE_tasks", "physical_AIVECTOR_tasks", "physical_MIXED_AICORE_tasks",
                   "aicpu_observation", "source_reuse_status", "reused_source_links", "error"),
    }
    fields["communication_envelopes"] = fields["rounds"]
    paths = [out / ("u_device_engines_" + rank + "_" + kind + ".csv") for kind in fields]
    with ExitStack() as stack:
        writers = {}
        for (kind, columns), path in zip(fields.items(), paths):
            stream = stack.enter_context(core.atomic_writer(core._io_path(path), encoding="utf-8-sig"))
            writers[kind] = csv.DictWriter(stream, columns, extrasaction="ignore")
            writers[kind].writeheader()
        # Load each potentially large case JSON once for all five CSVs.
        for entry in entries:
            for kind, writer in writers.items():
                if progress:
                    progress(entry["case"] + ": writing " + kind + " CSV")
                common = {"case": entry["case"], "rank": entry["rank"]}
                summary = entry.get("device_engines") or {}
                if kind == "tasks":
                    for task in summary.get("tasks", []):
                        writer.writerow({**common, **task,
                            "duration_ms": int(task["duration_ns"])/1e6 if task.get("duration_ns") is not None else None,
                            "engine_evidence_json": json.dumps(task.get("engine_evidence", []), ensure_ascii=True, separators=(",", ":"))})
                elif kind in ("rounds", "communication_envelopes"):
                    lookup = {row["round_id"]: row for row in entry.get("rounds", [])}
                    for group in summary.get("groups" if kind == "rounds" else "communication_envelope_groups", []):
                        duration = int(lookup[group["round_id"]]["end_ns"])-int(lookup[group["round_id"]]["start_ns"])
                        writer.writerow({**common, **group, "round_duration_ms": duration/1e6,
                            "task_duration_sum_ms": int(group["task_duration_sum_ns"])/1e6,
                            "recorded_task_union_ms": int(group["interval_union_ns"])/1e6,
                            "round_recorded_fraction": int(group["interval_union_ns"])/duration,
                            "scope": "Union of recorded task intervals per engine/device; not utilization; engine unions are not additive"})
                elif kind == "phases":
                    writer.writerows(phases(entry))
                else:
                    counts = summary.get("classification_counts") or {}
                    physical = summary.get("physical_task_counts") or {}
                    reuse = (entry.get("device_task_links") or {}).get("source_reuse") or {}
                    writer.writerow({**entry, **counts, **{"physical_"+key+"_tasks": physical.get(key) for key in
                        ("AICPU", "AICORE", "AIVECTOR", "MIXED_AICORE")},
                        "trace_status": (entry.get("trace") or {}).get("status"),
                        "task_count": summary.get("task_count"),
                        "aicpu_observation": "OBSERVED_EXPLICIT_TYPE" if counts.get("AICPU", 0) else "NOT_OBSERVED_NOT_ZERO_HARDWARE_USAGE",
                        "source_reuse_status": reuse.get("status"), "reused_source_links": reuse.get("reused_links")})
    return paths


def worker(index, item, config, base, rank, reference, round_ids, out):
    with redirect_stdout(core._CaseProgressStream(sys.stdout, item["name"] + " / " + rank)):
        progress = lambda message: print(message, flush=True)
        if reference.get("mode") == "captures":
            entry = analyze_capture_case(item, config, base, rank, round_ids=round_ids,
                expected_bs=reference.get("expected_bs"), expected_s=reference.get("expected_s"), progress=progress)
        else:
            entry = analyze_case(item, config, base, rank, reference, round_ids, progress)
        metadata = save_case(entry, index, out, rank, write_tables, progress)
        del entry
        return index, metadata


def run_cases(items, config, base, rank, saved, round_ids, workers, out):
    if workers == 1:
        for index, item in enumerate(items):
            yield worker(index, item, config, base, rank, saved[item["name"]], round_ids, out)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(worker, index, item, config, base, rank, saved[item["name"]], round_ids, out): (index, item)
                   for index, item in enumerate(items)}
        for future in as_completed(pending):
            index, item = pending.pop(future)
            try:
                outcome = future.result()
            except Exception as error:
                entry = {"case": item["name"], "rank": rank, "status": "ERROR", "error": type(error).__name__+": "+str(error)}
                outcome = index, save_case(entry, index, out, rank, write_tables)
                del entry
            yield outcome
            del outcome, future


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="Existing schema_version=2 cases JSON, not trace_view.json")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--from-swimlane-dir", type=Path, help="Matching saved swimlane output directory or full JSON")
    inputs.add_argument("--from-captures", action="store_true", help="Read original case CSV/trace offline; no old swimlane JSON is opened")
    parser.add_argument("--rank", default="dp4")
    parser.add_argument("--case", dest="names", action="append")
    parser.add_argument("--round", dest="round_ids", action="append", default=[], help="Optional original round ID, e.g. hc-26; tasks are never pruned")
    parser.add_argument("--expected-cases", type=core._cli_positive_workers)
    parser.add_argument("--expected-bs", type=core._cli_positive_workers, help="Verify the selected case's declared BS before capture I/O")
    parser.add_argument("--expected-s", type=int, help="Verify the selected case's declared S before capture I/O")
    parser.add_argument("--workers", type=core._cli_positive_workers, default=4)
    parser.add_argument("--out", type=Path, default=Path("u_device_engines_dp4"))
    args = parser.parse_args(argv)
    if args.expected_s is not None and args.expected_s < 0:
        parser.error("--expected-s must be nonnegative")
    if not args.rank or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-" for c in args.rank):
        parser.error("--rank must be a simple rank identifier")
    manifest, out = map(core._source_path, (args.cases, args.out))
    source = core._source_path(args.from_swimlane_dir) if args.from_swimlane_dir is not None else None
    try:
        config = read_json(manifest)
        if not isinstance(config, dict) or config.get("schema_version") != core.SCHEMA_VERSION or not isinstance(config.get("cases"), list):
            raise ValueError("Provide the existing schema_version=2 cases JSON")
        names = [item.get("name") for item in config["cases"] if isinstance(item, dict)]
        if len(names) != len(config["cases"]) or not names or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
            raise ValueError("Cases must have unique nonempty names")
        if args.names and (len(set(args.names)) != len(args.names) or set(args.names)-set(names)):
            raise ValueError("--case names must be unique and present in cases JSON")
        selected = [item for item in config["cases"] if not args.names or item["name"] in args.names]
        if args.expected_cases is not None and len(selected) != args.expected_cases:
            raise ValueError("Selected case count differs from --expected-cases")
        if args.from_captures or args.expected_bs is not None or args.expected_s is not None:
            for item in selected:
                declared = core.normalize_case(config.get("defaults", {}), item, manifest.parent,
                                               capture_purpose="host_stack_diagnostic")
                print(f"Selected declaration: {item['name']} / {args.rank}; BS={declared['bs']}; S={declared['draft_tokens']}", flush=True)
                if ((args.expected_bs is not None and declared["bs"] != args.expected_bs)
                        or (args.expected_s is not None and declared["draft_tokens"] != args.expected_s)):
                    raise ValueError(f"Case declaration differs from requested BS/S: {item['name']}; "
                        f"cases BS={declared['bs']}, S={declared['draft_tokens']}; "
                        f"requested BS={args.expected_bs}, S={args.expected_s}; manifest={manifest}")
        if args.from_captures:
            print("Direct offline CSV/trace mode; old swimlane JSON is not opened", flush=True)
            saved = {item["name"]: {"mode": "captures", "expected_bs": args.expected_bs,
                     "expected_s": args.expected_s} for item in selected}
            source_files = []
        else:
            print("Reading saved case index (no trace scan)", flush=True)
            saved, source_files = saved_cases(source, args.rank, {item["name"] for item in selected},
                                              lambda message: print(message, flush=True))
            missing = {item["name"] for item in selected}-set(saved)
            if missing:
                raise ValueError("No saved matching case: " + ", ".join(sorted(missing)))
        protected = {manifest, *source_files}
        for field in ("sample_model", "target_model", "communication_reference"):
            if isinstance(config.get(field), str):
                path = Path(config[field]).expanduser()
                protected.add(core._source_path(path if path.is_absolute() else manifest.parent/path))
        for item in config["cases"]:
            case = {**config.get("defaults", {}), **item}
            for input_row in case.get("inputs") or []:
                if not isinstance(input_row, dict):
                    continue
                for key in ("path", "trace_path"):
                    raw = input_row.get(key)
                    if raw:
                        path = Path(raw).expanduser()
                        protected.add(core._source_path(path if path.is_absolute() else manifest.parent/path))
            try:
                kernel = core._source_path(core._fixed_overlap_input(case, args.rank, manifest.parent))
                protected.add(kernel)
                protected.add(core._source_path(core._case_trace_path(case, args.rank, manifest.parent) or kernel.parent/"trace_view.json"))
            except (ValueError, KeyError, OSError, TypeError):
                pass
        stem = "u_device_engines_" + args.rank
        for path in protected:
            if path == out or (path.is_relative_to(out) and path.relative_to(out).parts[0].casefold().startswith(stem.casefold())):
                raise ValueError("Output would overwrite a source input")
    except (OSError, ValueError, UnicodeError, KeyError, TypeError) as error:
        parser.error(str(error))
    core._io_path(out).mkdir(parents=True, exist_ok=True)
    workers = core._cli_case_workers(args.workers, len(selected), "device engine case (fixed " + args.rank + ")")
    completed, summaries = {}, {}
    for index, metadata in run_cases(selected, config, manifest.parent, args.rank, saved, args.round_ids, workers, out):
        completed[index] = metadata
        summaries[index] = metadata["summary"]
        core.atomic_json(core._io_path(out/(stem+"_summary.json")), {
            "schema": SCHEMA, "export_version": VERSION, "rank": args.rank,
            "manifest_sha256": hashlib.sha256(core._io_path(manifest).read_bytes()).hexdigest(),
            "planned_cases": len(selected), "completed_cases": len(completed),
            "input_mode": "DIRECT_CAPTURE" if args.from_captures else "SAVED_SWIMLANE",
            "execution": {"workers": workers, "parallelism": "case", "trace_passes_per_aligned_case": 2 if args.from_captures else 1},
            "cases": [summaries[key] for key in sorted(summaries)],
            "limitations": ["Native engine types only; no operator-name inference.",
                "Observed task interval union is not hardware busy time or utilization.",
                "No observed AICPU records does not establish zero AICPU usage.",
                "Communication envelopes and mixed-core records are not added to physical-core task time.",
                "Only unchanged SHA-verified source proof is reused. No sampling or model execution."]})
        summary = summaries[index]
        print(f"[{len(completed)}/{len(selected)}] {summary['case']} {summary['status']}; types={summary.get('classification_counts') or {}}", flush=True)
        del metadata
    print("Merging task, round, HC/U phase and status CSV parts (no case JSON reload)", flush=True)
    paths = merge_case_csvs((completed[key] for key in sorted(completed)), out, args.rank,
                            lambda message: print(message, flush=True))
    for path in paths:
        print(str(path), flush=True)
    print("Summary: " + str(out/(stem+"_summary.json")), flush=True)
    return int(any(row["status"] != "READY" for row in summaries.values()))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
