"""Offline orchestration for Worker RPC supply evidence, one rank at a time.

No model execution, source-flow resolver, or old report is needed. A trace is
streamed twice: existing device clock verification, then targeted IPC/Host
events. Device engine labels come from native CSV fields, not operator names.
"""

from collections import Counter
from pathlib import Path

import profile_ep128 as core
from ep128_device_engines import _classify_tasks
from ep128_device_engine_capture import _path_rank_validation
from ep128_swimlane_trace import pair_rounds
from tools.u_swimlane_probe import round_coordinates


VERSION = "20261130.1.worker_rpc_supply"


def stamp(path):
    value = core._io_path(core._source_path(path)).stat()
    return [value.st_size, value.st_mtime_ns]


def csv_execution(capture):
    """Native CSV compute/DMA only; control/wait envelopes are not execution.

    Existing classifier preserves conflicting engine fields and device IDs.
    Only merged intervals and small classification counts leave this function.
    """
    devices = {str(t.device_id) for t in capture["tasks"] if t.device_id not in (None, "")}
    if len(devices) > 1:
        raise ValueError("Worker execution coverage requires one physical device partition")
    records = [{"task_key": "csv:" + str(t.row_index), "source_kind": "KERNEL_CSV",
                "device_id": t.device_id, "task_type": t.task_type, "pmu": t.pmu,
                "start_ns": t.start_ns, "end_ns": t.end_ns}
               for t in capture["tasks"]]
    typed, errors = _classify_tasks({"device_tasks": records})
    compute = [(int(t["start_ns"]), int(t["end_ns"])) for t in typed if t["physical_timing_eligible"]]
    dma = [(int(t["start_ns"]), int(t["end_ns"])) for t in typed
           if t["aggregate_eligible"] and t["engine_classification"] == "DMA"
           and t["device_identity_status"] == "CONFIRMED_EXPLICIT_ID"]
    return core.a_union(compute + dma), {
        "classification_counts": dict(Counter(t["engine_classification"] for t in typed)),
        "csv_task_count": len(typed), "classifier_diagnostic_count": len(errors),
        "compute_union_ns": sum(b-a for a, b in core.a_union(compute)),
        "dma_union_ns": sum(b-a for a, b in core.a_union(dma)),
        "coverage_scope": "Native CSV confirmed physical compute and explicit DMA intervals only. "
            "CONTROL/UNKNOWN/communication views are not continuous execution. Missing trace-only "
            "work stays unknown; the complement is not proof of accelerator idle."}


def _clock_evidence(scan, clock):
    """Per-trace CSV alignment never proves synchronization across machines."""
    proposed = scan.get("clock_evidence") or []
    records = proposed if isinstance(proposed, list) else [proposed]
    result = {"recorded_clock_evidence": records,
            "verified": False, "cross_rank_clock_verified": False,
            "local_trace_alignment": clock.get("status"),
            "local_offset_ns": clock.get("clock_offset_ns"),
            "cross_rank_clock_status": "NOT_VERIFIED_BY_LOCAL_KERNEL_ANCHORS",
            "reason": "A trace-to-own-CSV offset, common epoch magnitude, or HC ordinal does not "
                      "establish a shared calibrated cross-rank clock domain."}
    calibrated = []
    for record in records:
        # Only a recorded calibration annotation with explicit timestamp-axis
        # semantics can supply an offset. Arbitrary args named 'clock' do not.
        if record.get("name") not in ("rpc.clock_calibration", "worker_rpc.clock_calibration"):
            continue
        args = record.get("args") or {}
        if (args.get("crossrankclockverified") is not True
                or not all(type(args.get(k)) is str and args[k] for k in
                           ("clockdomain", "clockcalibrationid", "clocksource"))
                or args.get("clocktimestampaxis") not in ("trace_ns", "csv_aligned_ns")):
            continue
        try:
            def integer(key):
                value = args[key]
                if type(value) not in (str, int) or str(int(value)) != str(value):
                    raise ValueError("Not an exact calibration integer")
                return int(value)
            offset, uncertainty = integer("crossrankclockoffsetns"), integer("crossrankclockuncertaintyns")
            if uncertainty < 0:
                continue
            if args["clocktimestampaxis"] == "trace_ns":
                offset -= int(clock["clock_offset_ns"])
        except (KeyError, TypeError, ValueError):
            continue
        calibrated.append((args["clockdomain"], args["clockcalibrationid"], offset, uncertainty,
                           args["clocksource"], record.get("event_index")))
    if calibrated and len({item[:5] for item in calibrated}) == 1 and clock.get("status") == "ALIGNED_X_EVENTS":
        domain, calibration, offset, uncertainty, source, _ = calibrated[0]
        result.update(verified=True, cross_rank_clock_verified=True, clock_domain=domain,
                      calibration_id=calibration, timestamp_to_common_offset_ns=offset,
                      uncertainty_ns=uncertainty, clock_source=source,
                      calibration_event_indexes=[item[5] for item in calibrated],
                      cross_rank_clock_status="EXPLICIT_RECORDED_CALIBRATION",
                      reason="Recorded calibration assertion with explicit axis, offset and uncertainty; "
                             "not inferred from same-looking timestamps.")
    elif calibrated:
        result["cross_rank_clock_status"] = "CONFLICTING_OR_UNALIGNED_RECORDED_CALIBRATION"
    return result


def _attach_local_dp_context(result, events, rounds, pairs):
    """Same-rank Host/device ordering context; never a global collective ID."""
    lookup = {event["event_index"]: event for event in events}
    pair_by_round = {pair["round_id"]: pair for pair in pairs}
    contexts = []
    for row in rounds:
        pair = pair_by_round.get(row["round_id"], {})
        number = (pair.get("functions") or {}).get("next_execute")
        owner = lookup.get(number)
        draft = (row.get("regions") or {}).get("draft_hc")
        if owner is None or draft is None:
            continue
        own_dp = [event for event in events
                  if (event.get("swimlane_kind") or event.get("kind")) == "dp_sync"
                  and (event.get("pid"), event.get("tid")) == (owner.get("pid"), owner.get("tid"))
                  and int(owner["start_ns"]) <= int(event["start_ns"]) <= int(event["end_ns"]) <= int(owner["end_ns"])]
        for event in own_dp:
            contexts.append({"round_id": row["round_id"], "event_index": event["event_index"],
                "next_execute_event_index": number,
                "start_ns": str(event["start_ns"]), "end_ns": str(event["end_ns"]),
                "draft_hc_end_ns": str(draft["end_ns"]),
                "dp_entry_after_draft_hc_end_ns": int(event["start_ns"])-int(draft["end_ns"]),
                "basis": "LOCAL_HOST_CALL_ORDER_AND_GRAPH_ENTRY_INFERRED",
                "global_round_confirmed": False})
    result["local_dp_round_context"] = contexts
    result["local_host_pairing"] = {
        "rounds": len(rounds), "paired_next_execute": sum(bool((p.get("functions") or {}).get("next_execute")) for p in pairs),
        "status_counts": dict(Counter(p.get("status", "UNKNOWN") for p in pairs)),
        "cross_rank_identity": "NOT_ESTABLISHED_BY_LOCAL_HC_NUMBER"}


def analyze_capture(job, progress=print):
    """Return merged rank analysis; failures preserve only verified evidence."""
    from ep128_worker_rpc_trace import scan_trace
    from ep128_worker_rpc_analysis import analyze_rank

    rank = job["rank"]
    result = {"schema": "u_worker_rpc_rank_v1", "export_version": VERSION,
              "case": job["case_name"], "rank": rank, "status": "ERROR", "error": None,
              "rounds": [], "rpc_waits": [], "dp_scopes": [], "worker_call_gaps": [],
              "trace_passes": 0, "sampling_started": False}
    try:
        case = job["case"]
        if (case.get("bs"), case.get("draft_tokens")) != (2, 7):
            raise ValueError("Worker RPC probe only accepts declared BS2-S7")
        kernel, trace = map(core._source_path, (job["kernel_path"], job["trace_path"]))
        _path_rank_validation(kernel, trace, rank)
        before = {kernel: stamp(kernel), trace: stamp(trace)}
        result.update(kernel_path=str(kernel), trace_path=str(trace), bs=2, S=7,
                      input_stamps={str(p): value for p, value in before.items()})
        progress("CSV: measuring existing HC cycles and native execution intervals")
        capture = core.read_capture(kernel, rank)
        result["kernel_sha256"] = capture["sha256"]
        execution, device = csv_execution(capture)
        result["device_coverage"] = device
        result["capture_interval"] = {"start_ns": str(min(t.start_ns for t in capture["tasks"])),
                                      "end_ns": str(max(t.end_ns for t in capture["tasks"]))}
        try:
            diagnostic = {**case, "trim_rounds": 0}
            measured = core.measure_capture(capture, job["model"], diagnostic, Path(job["base"]))
            rounds, _ = round_coordinates(measured, capture, diagnostic)
            result["rounds"] = rounds
            result["hc_status"] = "MATCHED" if rounds else "NO_COMPLETE_ROUNDS"
        except (ValueError, KeyError, TypeError) as error:
            result.update(hc_status="UNAVAILABLE", hc_error=type(error).__name__ + ": " + str(error))
            rounds = []
        progress("Trace pass 1/2: verifying own CSV/trace clock")
        result["trace_passes"] = 1
        clock, offset = core.residual_trace_scan(trace, capture["tasks"], progress)
        result["trace"] = clock
        capture = None
        # Unaligned traces still reveal which IPC scopes were recorded, but
        # their timestamps must never be intersected with the device clock.
        progress("Trace pass 2/2: scanning Worker RPC/DP scopes and wait ancestry")
        result["trace_passes"] = 2
        scan = scan_trace(core, trace, offset if offset is not None else 0, clock["sha256"], progress)
        result["scan"] = {key: value for key, value in scan.items() if key != "events"}
        result["events"] = events = scan["events"]
        evidence = _clock_evidence(scan, clock)
        analysis = analyze_rank(events, rounds, execution, rank=rank,
                                clock_status=clock["status"], clock_evidence=evidence)
        result.update(analysis)
        result["clock_evidence"] = evidence
        if clock["status"] == "ALIGNED_X_EVENTS":
            swimlane_events = [{**event, "kind": event.get("swimlane_kind") or event.get("kind")}
                               for event in events]
            try:
                pairs = pair_rounds(core, rounds, swimlane_events)
                _attach_local_dp_context(result, events, rounds, pairs)
            except (ValueError, TypeError, KeyError) as error:
                result["local_host_pairing"] = {"status": "UNAVAILABLE", "reason": str(error)}
        if any(stamp(p) != value for p, value in before.items()):
            raise ValueError("Input changed during RPC export; completed captures are required")
        result["scope"] = ("Offline existing BS2-S7 captures. Local HC and device overlaps are timing "
            "context, not a proven EngineCore source, cross-rank round ID, critical path, or recoverable latency.")
    except Exception as error:
        error.__traceback__ = None
        result.update(status="ERROR", error=type(error).__name__ + ": " + str(error),
                      clock_status="REJECTED_INPUT", clock_evidence={"verified": False})
        for key in ("events", "rpc_waits", "rpc_dequeue_scopes", "dp_scopes", "worker_call_gaps",
                    "worker_calls", "local_dp_round_context", "local_host_pairing"):
            result.pop(key, None)
        result["summary"] = {"rpc_wait_status": "ERROR", "verified_rpc_wait_count": None}
    return result
