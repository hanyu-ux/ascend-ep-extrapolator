#!/usr/bin/env python3
"""Inspect existing BS2-S7 Worker RPC waits across all available DP ranks.

Reads one existing cases manifest, kernel CSVs and traces. No model process,
benchmark, sampling, package installation, old swimlane JSON or source resolver
is started. Per-rank checkpoints and full CSVs remain local. The console prints
progress and the small share-file path, never the share body.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import csv
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import profile_ep128 as core
from ep128_json_stream import read_json


SCHEMA = "u_worker_rpc_probe_v1"
SHARE_SCHEMA = "u_worker_rpc_share_v1"
SHARE_LIMIT = 40960
SUMMARY_FIELDS = (
    "case", "rank", "status", "clock_status", "rpc_wait_count", "rpc_wait_wall_ms",
    "measured_wall_ms", "outside_measured_window_ms",
    "hc_covered_ms", "device_execution_covered_ms", "outside_hc_ms",
    "not_covered_by_recorded_execution_ms", "rpc_dequeue_scope_only_count",
    "rpc_dequeue_count", "rpc_context_unverified_count", "worker_call_count", "worker_call_gap_count",
    "dp_scope_count", "dp_wait_wall_ms", "local_dp_context_count",
    "dp_entry_after_draft_hc_end_min_ms", "dp_entry_after_draft_hc_end_median_ms",
    "dp_entry_after_draft_hc_end_max_ms", "error",
)
_NS_FIELDS = (
    "rpc_wait_wall", "measured_wall", "outside_measured_window",
    "hc_covered", "device_execution_covered", "outside_hc",
    "not_covered_by_recorded_execution", "dp_wait_wall",
)


def _failure(job, error, stage):
    return {"case": job["case_name"], "rank": job["rank"], "status": "ERROR",
            "clock_status": "UNAVAILABLE", "summary": {}, "rpc_waits": [],
            "rpc_dequeue_scopes": [], "dp_scopes": [],
            "error": stage + ": " + type(error).__name__ + ": " + str(error)}


def discover_jobs(manifest, case_name, out, progress=print):
    """Resolve one case's entire rank set once; never silently select only dp4."""
    manifest = core._source_path(manifest)
    config = read_json(manifest)
    if (not isinstance(config, dict) or config.get("schema_version") != core.SCHEMA_VERSION
            or not isinstance(config.get("cases"), list)):
        raise ValueError("Use an existing schema_version=2 cases JSON, not trace_view.json")
    names = [item.get("name") if isinstance(item, dict) else None for item in config["cases"]]
    if any(not isinstance(name, str) or not name for name in names) or len(names) != len(set(names)):
        raise ValueError("Cases must have unique nonempty names")
    items = [item for item in config["cases"] if item["name"] == case_name]
    if len(items) != 1:
        raise ValueError("Requested case is not uniquely present: " + case_name)
    case = core.normalize_case(config.get("defaults", {}), items[0], manifest.parent,
                               capture_purpose="host_stack_diagnostic")
    if (case["bs"], case["draft_tokens"]) != (2, 7):
        raise ValueError("This command requires declared BS=2, S=7; normalized declaration is BS="
                         + str(case["bs"]) + ", S=" + str(case["draft_tokens"]))
    model = core.referenced_object(config.get("sample_model"), manifest.parent, "sample_model")
    core.validate_models(model, None)
    paths, ranks = core.case_inputs(case, manifest.parent, progress=progress)
    if any(not re.fullmatch(r"dp\d+", rank) for rank in ranks):
        raise ValueError("All inputs need unambiguous global dpN identities; use explicit inputs if paths do not contain them")
    coverage = core.rank_coverage_details(ranks, case)
    protected = {manifest}
    if isinstance(config.get("sample_model"), str):
        model_path = Path(config["sample_model"]).expanduser()
        protected.add(core._source_path(model_path if model_path.is_absolute() else manifest.parent/model_path))
    jobs = []
    for index, (kernel, rank) in enumerate(zip(paths, ranks)):
        kernel = core._source_path(kernel)
        trace = core._source_path(core._case_trace_path(case, rank, manifest.parent)
                                  or kernel.parent/"trace_view.json")
        protected.update((kernel, trace))
        jobs.append({"index": index, "case_name": case_name, "rank": rank,
                     "kernel_path": str(kernel), "trace_path": str(trace),
                     "case": case, "model": model, "base": str(manifest.parent), "out": str(out)})
    outputs = [out/name for name in ("u_worker_rpc_report.json", "u_worker_rpc_rank_summary.csv",
                "u_worker_rpc_waits.csv", "u_worker_rpc_dequeue_scopes.csv", "u_worker_rpc_dp_scopes.csv",
                "u_worker_rpc_share.json", "u_worker_rpc_progress.json", "u_worker_rpc_worker_call_gaps.csv",
                "u_worker_rpc_local_dp_round_context.csv")]
    outputs.extend(out/"ranks"/(rank+".json") for rank in ranks)
    if any(core._source_path(path) in protected for path in outputs):
        raise ValueError("An output path would overwrite an input")
    return jobs, coverage, manifest


def _checkpoint(job, result):
    if result.get("rank") != job["rank"] or result.get("case", job["case_name"]) != job["case_name"]:
        raise ValueError("Worker result case/rank differs from its submitted input")
    result["case"] = job["case_name"]
    path = Path(job["out"])/"ranks"/(job["rank"]+".json")
    core.atomic_json(core._io_path(path), result)
    return {"index": job["index"], "case": job["case_name"], "rank": job["rank"],
            "status": result.get("status"), "path": str(path), "summary": rank_summary(result)}


def implementation_fingerprint():
    directory = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), *(directory/name for name in (
        "ep128_worker_rpc_probe.py", "ep128_worker_rpc_trace.py", "ep128_worker_rpc_analysis.py"))]
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def resume_identity(job):
    """A documented file-stamp cache key, not a fresh input-content hash."""
    try:
        sources = {}
        for key in ("kernel_path", "trace_path"):
            path = core._source_path(job[key]); info = core._io_path(path).stat()
            sources[key] = {"path": str(path), "size": info.st_size, "mtime_ns": str(info.st_mtime_ns)}
        value = {"schema": SCHEMA, "case": job["case_name"], "rank": job["rank"],
                 "sources": sources, "configuration": job["case"], "model": job["model"],
                 "implementation": job.get("implementation") or implementation_fingerprint()}
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
            allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    except (OSError, TypeError, ValueError):
        return None


def cached_checkpoint(job, identity):
    if job.get("force") or identity is None:
        return None
    path = Path(job["out"])/"ranks"/(job["rank"]+".json")
    if not core._io_path(path).is_file():
        return None
    try:
        header = read_json(core._io_path(path), select_fields={key: None for key in (
            "case", "rank", "status", "error", "clock_status", "summary", "resume_identity", "trace_passes",
            "local_dp_round_context")})
    except (OSError, ValueError, TypeError, UnicodeError):
        return None
    if (header.get("case") != job["case_name"] or header.get("rank") != job["rank"]
            or header.get("status") == "ERROR" or header.get("error")
            or header.get("trace_passes") != 2 or header.get("resume_identity") != identity):
        return None
    print("Reusing completed rank: unchanged input stamps, case/model and implementation", flush=True)
    return {"index": job["index"], "case": job["case_name"], "rank": job["rank"],
            "status": header["status"], "path": str(path), "summary": rank_summary(header),
            "cache_status": "REUSED_INPUT_STAMPS_AND_CONFIG"}


def _worker(job):
    """Only small identities/status cross ProcessPool IPC; full evidence stays local."""
    with redirect_stdout(core._CaseProgressStream(sys.stdout, job["case_name"]+" / "+job["rank"])):
        identity = resume_identity(job)
        previous = cached_checkpoint(job, identity)
        if previous is not None:
            return previous
        try:
            from ep128_worker_rpc_probe import analyze_capture
            result = analyze_capture(job)
            if not isinstance(result, dict):
                raise ValueError("Rank analyzer must return a JSON object")
        except Exception as error:
            result = _failure(job, error, "rank analysis")
        if identity is not None:
            result["resume_identity"] = identity
        try:
            return _checkpoint(job, result)
        except Exception as error:
            return _checkpoint(job, _failure(job, error, "rank checkpoint"))


def run_jobs(jobs, workers):
    workers = min(workers, max(1, len(jobs)))
    if workers == 1:
        for job in jobs:
            print("["+str(job["index"]+1)+"/"+str(len(jobs))+"] "+job["rank"], flush=True)
            yield _worker(job)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {}
        for job in jobs:
            try:
                pending[pool.submit(_worker, job)] = job
            except Exception as error:
                yield _checkpoint(job, _failure(job, error, "worker submit"))
        for future in as_completed(pending):
            job = pending[future]
            try:
                value = future.result()
                expected = str(Path(job["out"])/"ranks"/(job["rank"]+".json"))
                if (not isinstance(value, dict) or value.get("index") != job["index"]
                        or value.get("case") != job["case_name"] or value.get("rank") != job["rank"]
                        or value.get("path") != expected):
                    raise ValueError("Worker checkpoint identity differs from submitted rank")
            except Exception as error:
                value = _checkpoint(job, _failure(job, error, "worker collect"))
            print("Completed "+job["rank"]+": "+str(value.get("status")), flush=True)
            yield value


def rank_summary(result):
    summary = result.get("summary") or {}
    output = {key: summary.get(key) for key in SUMMARY_FIELDS}
    output.update(case=result.get("case"), rank=result.get("rank"), status=result.get("status"),
                  clock_status=result.get("clock_status", (result.get("trace") or {}).get("status")),
                  error=result.get("error"))
    for field in _NS_FIELDS:
        value = summary.get(field+"_ns")
        output[field+"_ms"] = None if value is None else int(value)/1e6
    local = [int(item["dp_entry_after_draft_hc_end_ns"]) for item in result.get("local_dp_round_context") or []
             if item.get("dp_entry_after_draft_hc_end_ns") is not None]
    output["local_dp_context_count"] = len(local)
    for label, value in (("min", min(local) if local else None), ("median", statistics.median(local) if local else None),
                         ("max", max(local) if local else None)):
        output["dp_entry_after_draft_hc_end_"+label+"_ms"] = None if value is None else value/1e6
    return output


def _csv_value(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return value


def write_csv(path, rows, preferred=()):
    """Complete local table; nested evidence remains explicit JSON in its column."""
    fields = list(preferred)
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with core.atomic_writer(core._io_path(path), encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or ["case", "rank", "status"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(value) for key, value in row.items()})


def comparison_input(result):
    # Raw retained Python event inventories are not needed by cross-rank joins.
    keys = ("case", "rank", "status", "clock_status", "clock_evidence", "summary", "rpc_waits",
            "rpc_dequeue_scopes", "dp_scopes", "worker_call_gaps", "local_dp_round_context",
            "crossrank_evidence", "identity", "trace", "input_identity")
    return {key: result[key] for key in keys if key in result}


def make_share(report, summaries, examples=None):
    comparison = report["crossrank"]
    peers = {}
    for collective in comparison.get("comparisons", []):
        for entry in collective.get("entries", []):
            rank = entry.get("rank")
            if rank == report["target_rank"]:
                continue
            peer = peers.setdefault(rank, {"rank": rank, "compared_collectives": 0,
                "arrival_during_target_wait_count": 0, "preceding_rpc_wait_count": 0,
                "rpc_supply_delay_candidate_count": 0, "last_observed_arrival_count": 0})
            peer["compared_collectives"] += 1
            peer["arrival_during_target_wait_count"] += int(entry.get("arrival_during_target_wait") is True)
            peer["preceding_rpc_wait_count"] += int(entry.get("preceding_rpc_wait_count", 0) > 0)
            peer["rpc_supply_delay_candidate_count"] += int(entry.get("rpc_supply_delay_candidate") is True)
            peer["last_observed_arrival_count"] += int(collective.get("last_observed_arrival_rank") == rank)
    share = {"schema": SHARE_SCHEMA, "case": report["case"], "bs": 2, "S": 7,
             "target_rank": report["target_rank"], "rank_coverage": report["rank_coverage"],
             "completed_ranks": len(summaries), "ranks": summaries,
             "crossrank_summary": {key: value for key, value in comparison.items()
                 if value is None or type(value) in (str, bool, int, float)},
             "unavailable_reason_counts": comparison.get("unavailable_reason_counts", {}),
             "peer_supply_summary": sorted(peers.values(), key=lambda p: p["rank"]),
             "rpc_wait_examples": examples or [],
             "example_sampling": "At most two largest recorded-execution-complement waits per rank; all-rank counts and unions cover all observed waits. Full intervals/proof remain local.",
             "full_report": "u_worker_rpc_report.json", "full_rank_evidence": "ranks/<rank>.json",
             "scope": "Summary only; complete waits, original endpoints, proof and comparison candidates remain in the local report/checkpoints. "
                 "Outside recorded device execution is only an exposure candidate, not proven removable latency. "
                 "No RPC evidence does not establish no RPC waiting.", "end": True}
    # Error strings can contain long file paths. Explicitly shorten only this
    # display field; full rank diagnostics remain in the checkpoint and CSV.
    for row in share["ranks"]:
        if isinstance(row.get("error"), str) and len(row["error"]) > 500:
            row["error_original_characters"] = len(row["error"])
            row["error"] = row["error"][:500]
    text = json.dumps(share, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n"
    if len(text.encode("utf-8")) > SHARE_LIMIT:
        raise ValueError("Small summary exceeds 40 KiB; full report and all rank checkpoints remain saved")
    return text


def share_examples(result):
    waits = sorted(result.get("rpc_waits") or [], key=lambda row: (
        int(row.get("not_covered_by_recorded_execution_ns") or 0), int(row.get("duration_ns") or 0)), reverse=True)[:2]
    keys = ("queue_event_index", "consumer_event_index", "start_ns", "end_ns", "duration_ns", "wait_basis",
            "worker_context_status", "coverage_status", "hc_covered_ns", "outside_hc_ns",
            "device_execution_covered_ns", "not_covered_by_recorded_execution_ns", "critical_path_status")
    return [{"rank": result["rank"], **{key: (str(row[key]) if key in ("start_ns", "end_ns") else row[key])
             for key in keys if key in row}} for row in waits]


def save_outputs(out, case_name, target_rank, coverage, metadata, execution):
    from ep128_worker_rpc_analysis import compare_ranks
    summaries, compare, examples, tables = [], [], [], {key: [] for key in ("rpc_waits", "rpc_dequeue_scopes", "dp_scopes", "worker_call_gaps", "local_dp_round_context")}
    for item in sorted(metadata, key=lambda item: item["index"]):
        result = read_json(core._io_path(item["path"]))
        if result.get("rank") != item["rank"] or result.get("case") != case_name:
            raise ValueError("Rank checkpoint identity changed during final export")
        summaries.append(rank_summary(result))
        examples.extend(share_examples(result))
        compare.append(comparison_input(result))
        for key in tables:
            for record in result.get(key) or []:
                tables[key].append({"case": case_name, "rank": result["rank"], **record})
    crossrank = compare_ranks(compare, target_rank=target_rank)
    report = {"schema": SCHEMA, "case": case_name, "bs": 2, "S": 7,
              "target_rank": target_rank, "rank_coverage": coverage, "execution": execution,
              "rank_summary": summaries,
              "rank_files": [{"rank": item["rank"], "status": item["status"],
                              "file": "ranks/"+item["rank"]+".json"}
                             for item in sorted(metadata, key=lambda item: item["index"])],
              "crossrank": crossrank,
              "scope": "Offline existing captures only. Source HC ordinals and device Batch ID are not global logical iteration IDs. "
                  "Uncalibrated host clocks, ambiguous IPC parents and missing message identities cannot establish a late-rank cause."}
    core.atomic_json(core._io_path(out/"u_worker_rpc_report.json"), report)
    write_csv(out/"u_worker_rpc_rank_summary.csv", summaries, SUMMARY_FIELDS)
    for key, records in tables.items():
        filename = {"rpc_waits": "u_worker_rpc_waits.csv", "rpc_dequeue_scopes": "u_worker_rpc_dequeue_scopes.csv",
                    "dp_scopes": "u_worker_rpc_dp_scopes.csv", "worker_call_gaps": "u_worker_rpc_worker_call_gaps.csv",
                    "local_dp_round_context": "u_worker_rpc_local_dp_round_context.csv"}[key]
        write_csv(out/filename, records, ("case", "rank", "status", "start_ns", "end_ns"))
    text = make_share(report, [dict(summary) for summary in summaries], examples)
    with core.atomic_writer(core._io_path(out/"u_worker_rpc_share.json")) as stream:
        stream.write(text)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="Existing schema_version=2 cases JSON, not trace_view.json")
    parser.add_argument("--case", default="bs2-s7", dest="case_name")
    parser.add_argument("--target-rank", default="dp4")
    parser.add_argument("--workers", type=core._cli_positive_workers, default=4)
    parser.add_argument("--force", action="store_true", help="Ignore completed unchanged rank checkpoints and scan existing inputs again")
    parser.add_argument("--out", type=Path, default=Path("u_worker_rpc_bs2_s7"))
    args = parser.parse_args(argv)
    if not re.fullmatch(r"dp\d+", args.target_rank):
        parser.error("--target-rank must be an explicit global dpN identifier")
    out = core._source_path(args.out)
    try:
        jobs, coverage, manifest = discover_jobs(args.cases, args.case_name, out)
    except (OSError, ValueError, KeyError, TypeError, UnicodeError) as error:
        parser.error(type(error).__name__+": "+str(error))
    workers = min(args.workers, len(jobs))
    implementation = implementation_fingerprint()
    for item in jobs:
        item.update(force=args.force, implementation=implementation)
    execution = {"parallelism": "rank", "workers": workers, "requested_workers": args.workers,
                 "manifest": str(manifest), "sampling": False, "old_source_resolver": False,
                 "resume": "Unchanged source path/size/mtime, case/model and implementation fingerprints; not a fresh input hash",
                 "force": args.force}
    print("Selected "+args.case_name+": declared BS=2, S=7; ranks="+str(len(jobs))+"; workers="+str(workers), flush=True)
    print("Rank coverage: "+("COMPLETE" if coverage["complete"] else "INCOMPLETE")+
          "; missing="+",".join(coverage["missing"])+"; unexpected="+",".join(coverage["unexpected"]), flush=True)
    metadata = []
    for result in run_jobs(jobs, workers):
        metadata.append(result)
        core.atomic_json(core._io_path(out/"u_worker_rpc_progress.json"), {
            "schema": SCHEMA, "case": args.case_name, "planned_ranks": len(jobs),
            "completed_ranks": len(metadata), "rank_coverage": coverage,
            "checkpoints": sorted(metadata, key=lambda item: item["index"])})
    try:
        report = save_outputs(out, args.case_name, args.target_rank, coverage, metadata, execution)
    except (OSError, ValueError, KeyError, TypeError, UnicodeError) as error:
        print("Export error: "+type(error).__name__+": "+str(error), file=sys.stderr, flush=True)
        print("Per-rank checkpoints remain: "+str(out/"ranks"), flush=True)
        return 1
    print("Rank summary: "+str(out/"u_worker_rpc_rank_summary.csv"), flush=True)
    print("Full report: "+str(out/"u_worker_rpc_report.json"), flush=True)
    print("Share: "+str(out/"u_worker_rpc_share.json")+" ("+
          str(core._io_path(out/"u_worker_rpc_share.json").stat().st_size)+" bytes; contents not printed)", flush=True)
    if any(item.get("status") == "ERROR" for item in metadata):
        return 1
    if not coverage["complete"] or args.target_rank not in coverage["observed"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
