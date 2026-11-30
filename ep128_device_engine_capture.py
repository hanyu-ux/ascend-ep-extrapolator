"""Read engine/HC evidence directly from existing CSV and trace captures.

No previous swimlane JSON, model execution, sampling, or source-flow reanalysis
is needed. Native task IDs and aligned Host scopes remain distinct from a
confirmed Host-to-device submission chain.
"""

import re

import profile_ep128 as core
from ep128_device_engines import build_engine_summary
from ep128_swimlane_links import export_device_catalog
from ep128_swimlane_trace import collect_host_events, pair_rounds
from tools.u_swimlane_probe import HOST_LANE_KEYS, attach_host, round_coordinates


VERSION = "20261130.3.direct_captures"


def _stamp(path):
    info = core._io_path(path).stat()
    return info.st_size, info.st_mtime_ns


def _device_rounds(rounds):
    return [{key: row[key] for key in ("round_id", "start_ns", "end_ns", "origin_ns", "duration_ns",
             "u_ns", "regions", "u_windows", "stage_status") if key in row} for row in rounds]


def _no_source_reuse(catalog):
    catalog["source_reuse"] = {
        "status": "DIRECT_CAPTURE_NOT_REQUESTED", "reused_links": 0,
        "compatible_saved_tasks": 0, "new_or_incompatible_tasks": len(catalog["device_tasks"]),
        "source_resolver_repeated": False,
        "scope": "No saved case is read and no source-flow resolver is requested. Native IDs and Host "
                 "parent scopes are retained; no task submitter is invented from timing or function names."}
    return catalog


def _path_rank_validation(kernel, trace, rank):
    result = {}
    for label, path in (("kernel", kernel), ("trace", trace)):
        observed = core.rank_name(path, 0)
        if observed != "trace0" and observed != rank:
            raise ValueError(label + " path rank " + observed + " differs from requested " + rank)
        result[label + "_path_rank"] = {"rank": observed if observed != "trace0" else None,
                                         "status": "MATCHED" if observed != "trace0" else "NOT_EXPORTED"}
    result["scope"] = "Explicit DP/rank path markers only. Device ID is not interpreted as DP rank."
    return result


def _trace_dp_markers(records, rank):
    result = []
    for record in records:
        args = core.residual_args(record)
        for field in ("dprank", "dataparallelrank"):
            value = args.get(field)
            if value is None:
                continue
            match = re.fullmatch(r"(?:dp)?(\d+)", str(value).strip(), re.I)
            if not match:
                raise ValueError("Explicit trace DP rank marker has unsupported value: " + str(value))
            observed = "dp" + str(int(match.group(1)))
            result.append({"event_index": record["event_index"], "field": field,
                           "value": value, "rank": observed})
            if observed != rank:
                raise ValueError("Explicit trace DP rank " + observed + " differs from requested " + rank)
    return result


def analyze_capture_case(item, config, base, rank, round_ids=(), expected_bs=None, expected_s=None, progress=print):
    """Measure saved raw captures without loading any prior swimlane report.

    READY means the raw clock/catalog was verified, not that every Host family
    or task submitter is known. Explicit round selection changes ledger
    membership; the device catalog always keeps every captured task.
    """
    result = {"case": item.get("name", "invalid"), "rank": rank, "status": "ERROR", "error": None,
              "export_version": VERSION, "capture_mode": "DIRECT_CAPTURE", "rounds": [], "trace_passes": 0,
              "host_pairing_status": "UNAVAILABLE", "complete_host_rounds": 0,
              "actual_bs_status": "NOT_EXPORTED",
              "batch_identity_scope": "Expected BS/S validate the declared case configuration. Runtime request "
                  "counts are not inferred from padded graph dimensions or HC markers."}
    capture = measured = host = selected = None
    device_ready = False
    needs_csv_fallback = False
    try:
        case = core.normalize_case(config.get("defaults", {}), item, base,
                                   capture_purpose="host_stack_diagnostic")
        result.update(bs=case["bs"], S=case["draft_tokens"], declared_with_stack=case["with_stack"])
        result["declaration_validation"] = {"status": "NORMALIZED_DECLARATION",
            "declared_bs": case["bs"], "declared_s": case["draft_tokens"],
            "expected_bs": expected_bs, "expected_s": expected_s,
            "scope": "Configuration/expected-value agreement only; actual runtime BS is not exported or inferred from graph padding."}
        for expected, actual, label in ((expected_bs, case["bs"], "BS"), (expected_s, case["draft_tokens"], "S")):
            if expected is not None:
                core.positive_int(expected, "expected_" + label.lower(), zero=label == "S")
                if actual != expected:
                    raise ValueError("Declared " + label + "=" + str(actual) + " differs from expected " + str(expected))
        if expected_bs is not None or expected_s is not None:
            result["declaration_validation"]["status"] = "EXPECTED_DECLARATION_MATCHED"
        model = core.referenced_object(config["sample_model"], base, "sample_model")
        core.validate_models(model, None)
        result["source_model"] = {key: model.get(key) for key in
                                  ("hidden_size", "vocab_size", "num_hidden_layers", "compress_ratios")}
        result["diagnostic_config"] = {key: case.get(key) for key in ("draft_layers", "draft_passes")}
        kernel = core._source_path(core._fixed_overlap_input(case, rank, base))
        trace = core._source_path(core._case_trace_path(case, rank, base) or kernel.parent / "trace_view.json")
        result["input_identity_validation"] = _path_rank_validation(kernel, trace, rank)
        before = {path: _stamp(path) for path in (kernel, trace)}
        progress("Direct capture: reading kernel CSV and measuring all complete HC cycles")
        capture = core.read_capture(kernel, rank)
        diagnostic = {**case, "trim_rounds": 0}
        measured = core.measure_capture(capture, model, diagnostic, base)
        coordinates, anchors = round_coordinates(measured, capture, diagnostic)
        measured = model = diagnostic = None
        names = [row["round_id"] for row in coordinates]
        if not names or len(set(names)) != len(names):
            raise ValueError("Measured HC rounds missing or ambiguous")
        if set(round_ids) - set(names):
            raise ValueError("Requested round is not present in the measured capture")
        selected = [row for row in coordinates if not round_ids or row["round_id"] in round_ids]
        result.update(kernel_path=str(kernel), kernel_sha256=capture["sha256"], trace_path=str(trace),
                      rounds=selected, device_anchors=anchors, measured_round_count=len(coordinates),
                      selected_round_count=len(selected), declared_trim_rounds=case.get("trim_rounds", 2),
                      exported_trim_rounds=0)
        coordinates = case = names = None
        device_ready = True
        progress("Direct capture pass 1/2: verifying CSV/trace clock anchors")
        result["trace_passes"] = 1
        clock, offset = core.residual_trace_scan(trace, capture["tasks"], progress)
        result["trace"] = clock
        if clock.get("status") == "ALIGNED_X_EVENTS" and offset is not None:
            progress("Direct capture pass 2/2: retaining native engines and aligned Host/process/thread evidence")
            result["trace_passes"] = 2
            host = collect_host_events(core, trace, offset, clock["sha256"], progress,
                                       retain_device_events=True, device_trace_metadata=clock)
            result["input_identity_validation"]["trace_dp_rank_markers"] = _trace_dp_markers(
                host.get("device_trace_metadata_events", ()), rank)
            result["device_task_links"] = _no_source_reuse(export_device_catalog(
                capture, selected, trace_device_events=host["trace_device_events"], trace_meta=clock, offset=offset))
            result["device_task_links"]["device_event_scan"] = host.get("device_event_scan", {})
            result["host_events"] = host["events"]
            result["host_scan"] = {key: value for key, value in host.items() if key not in ("events", "trace_device_events")}
            host = None
            try:
                progress("Direct capture: pairing recorded Host functions with measured HC cycles")
                pairs = pair_rounds(core, selected, result["host_events"])
                result["rounds"] = attach_host(selected, pairs, result["host_events"])
                result["complete_host_rounds"] = sum(row["host_pairing"]["status"] == "MATCHED"
                    and set(HOST_LANE_KEYS).issubset(row["host_lanes"]) for row in result["rounds"])
                result["host_pairing_status"] = "MATCHED" if result["complete_host_rounds"] == len(selected) else "PARTIAL"
                pairs = None
            except Exception as pairing_error:
                result["host_pairing_status"] = "ERROR"
                result["host_pairing_error"] = type(pairing_error).__name__ + ": " + str(pairing_error)
                pairing_error.__traceback__ = None
                result["rounds"] = _device_rounds(selected)
            pairs = None
            result["status"] = "READY"
        else:
            result["device_task_links"] = _no_source_reuse(export_device_catalog(capture, selected))
            result["rounds"] = _device_rounds(selected)
            result["status"] = "CSV_ONLY_CLOCK_UNALIGNED"
            result["error"] = "Raw trace clock not aligned; CSV evidence retained without Host attribution"
        selected = None
        if any(_stamp(path) != original for path, original in before.items()):
            raise ValueError("A source input changed during direct capture analysis")
        progress("Direct capture: classifying native engine evidence and unioning recorded intervals")
        result["device_engines"] = build_engine_summary(result)
    except Exception as error:
        message = type(error).__name__ + ": " + str(error)
        error.__traceback__ = None
        measured = host = selected = None
        result.update(status="ERROR", error=message, host_pairing_status="UNAVAILABLE", complete_host_rounds=0)
        result.pop("host_events", None)
        result.pop("host_scan", None)
        result.pop("device_task_links", None)
        result.pop("device_engines", None)
        result["rounds"] = _device_rounds(result["rounds"])
        result["trace"] = {"status": "REJECTED_DIRECT_CAPTURE",
                           "original_status": (result.get("trace") or {}).get("status")}
        needs_csv_fallback = device_ready
    # Keep fallback outside except: Python 3.10 retains failed-frame locals
    # through the handler, even after clearing error.__traceback__.
    if needs_csv_fallback:
        result["device_task_links"] = _no_source_reuse(export_device_catalog(capture, result["rounds"]))
        result["device_engines"] = build_engine_summary(result)
    capture = None
    return result
