"""One exact saved round for copy/paste; no capture or trace I/O.

Original function/task spans are never clipped. Event references canonicalize
duplicate CPU descriptions, while task classification and ambiguity remain as
recorded. The full local run remains the authoritative unselected history.
"""

from collections import Counter, defaultdict, deque
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import profile_ep128 as core
from ep128_swimlane_share import (
    _EventReferences, _available, _device_rows, _events, _refs, _round_refs,
    _task_link_subset, _task_reference_status,
)
from ep128_device_engine_share_codec import encode_packet, decode_packet
from ep128_device_engine_share_io import load_existing_case


SCHEMA = "u_device_engine_round_v1"


def _canonical_refs(value, events):
    """Keep each original CPU record once; differing inline data stays inline."""
    if isinstance(value, dict):
        event = events.get(value.get("event_index"))
        if event:
            for key in list(value):
                if key != "event_index" and key in event and value[key] == event[key]:
                    del value[key]
        for item in value.values():
            _canonical_refs(item, events)
    elif isinstance(value, list):
        for item in value:
            _canonical_refs(item, events)


def _boundary_times(row):
    result = {int(row[side]) for side in ("start_ns", "end_ns")}
    for region in (row.get("regions") or {}).values():
        result.update(int(region[side]) for side in ("start_ns", "end_ns"))
    for window in row.get("u_windows") or []:
        result.update(int(window[side]) for side in ("start_ns", "end_ns"))
        for stage in window.get("stages") or []:
            result.update(int(stage[side]) for side in ("start_ns", "end_ns"))
    return result


def _metadata_refs(value):
    result = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("metadata_event_indexes", "process_metadata_event_indexes", "thread_metadata_event_indexes"):
                result.update(int(index) for index in item or [])
            else:
                result.update(_metadata_refs(item))
    elif isinstance(value, list):
        for item in value:
            result.update(_metadata_refs(item))
    return result


def _descendants(row, available):
    """Expand only selected business roots, never their whole-run ancestors."""
    pair = row.get("host_pairing") or {}
    roots = {int(i) for field in ("functions", "context") for i in (pair.get(field) or {}).values() if i is not None}
    for values in (pair.get("candidates") or {}).values():
        if isinstance(values, list):
            roots.update(int(i) for i in values if isinstance(i, (int, str)))
    for lane in (row.get("host_lanes") or {}).values():
        roots.update(int(lane[key]) for key in ("event_index", "start_event_index", "end_event_index")
                     if lane.get(key) is not None)
    children = defaultdict(list)
    for event in available.values():
        if event.get("python_parent_id") is not None:
            children[(str(event.get("pid")), str(event.get("tid")), str(event["python_parent_id"]))].append(event)
    wanted, pending = set(roots), deque(roots)
    while pending:
        parent = available.get(pending.popleft())
        if parent is None or parent.get("python_id") is None:
            continue
        key = str(parent.get("pid")), str(parent.get("tid")), str(parent["python_id"])
        for child in children[key]:
            number = child["event_index"]
            if (number not in wanted and int(parent["start_ns"]) <= int(child["start_ns"])
                    and int(parent["end_ns"]) >= int(child["end_ns"])):
                wanted.add(number)
                pending.append(number)
    return wanted


def build_share(case, *, case_name="bs2-s7", rank="dp4", round_id="hc-26"):
    if case.get("case") != case_name or case.get("rank") != rank:
        raise ValueError("Saved case/rank differs from requested share")
    if case_name == "bs2-s7" and (case.get("bs") != 2 or case.get("S") != 7):
        raise ValueError("Saved BS2-S7 declaration does not contain BS=2, S=7")
    rounds = case.get("rounds") or []
    identities = [row.get("round_id") for row in rounds]
    if len(identities) != len(set(identities)):
        raise ValueError("Ambiguous duplicate saved round identity")
    matches = [row for row in rounds if row.get("round_id") == round_id]
    if len(matches) != 1:
        raise ValueError("Requested round missing: " + round_id + "; available=" + ",".join(str(i) for i in identities))
    row = deepcopy(matches[0])
    left, right = int(row["start_ns"]), int(row["end_ns"])
    if right <= left:
        raise ValueError("Invalid selected round interval")
    trusted = (case.get("trace") or {}).get("status") == "ALIGNED_X_EVENTS" and case.get("status") != "ERROR"
    old = case.get("device_task_links") or {}
    if old.get("trace_sha256") and (case.get("trace") or {}).get("sha256") and old["trace_sha256"] != case["trace"]["sha256"]:
        raise ValueError("Saved device task evidence belongs to a different trace SHA256")
    typed_all = (case.get("device_engines") or {}).get("tasks") or []
    typed_by_key = {task["task_key"]: task for task in typed_all}
    if len(typed_by_key) != len(typed_all):
        raise ValueError("Ambiguous duplicate classified device task key")
    # The proven subsetting helper retains links, raw observations, ambiguity
    # candidates and late explicitly owned work, without upgrading confidence.
    device, seeds, selected_keys = _task_link_subset(old, round_id, trusted=trusted)
    if device is None:
        raise ValueError("No saved device catalog; share needs the existing engine result")
    catalog = old.get("device_tasks") or []
    keys = [task.get("task_key") for task in catalog]
    if None in keys or len(set(keys)) != len(keys):
        raise ValueError("Ambiguous/missing saved device task keys")
    bounds = _boundary_times(row)
    anchor_rows = _device_rows(row)
    additions, boundary_keys = [], set()
    for task in catalog:
        a, b = int(task["start_ns"]), int(task["end_ns"])
        overlap = left < b and a < right if a != b else left <= a < right
        boundary = a in bounds or b in bounds or task.get("row_index") in anchor_rows
        if boundary:
            boundary_keys.add(task["task_key"])
        if task["task_key"] not in selected_keys and (overlap or boundary):
            selected_keys.add(task["task_key"])
            additions.append(deepcopy(task))
            device["task_round_bindings"].append({"task_key": task["task_key"], "round_id": round_id,
                "relation": "DEVICE_INTERVAL_CONTEXT" if overlap else "BOUNDARY_TIME_CONTEXT",
                "runtime_submission_confirmed": False,
                "scope": "Saved exact task interval/boundary context only; not source ownership"})
    if additions:
        # Re-run only the saved-record subset so newly retained observations
        # and ambiguous counterparts accompany the additional task identities.
        augmented = dict(old)
        augmented["task_round_bindings"] = [*(old.get("task_round_bindings") or []),
            *[b for b in device["task_round_bindings"] if b.get("relation") in
              ("DEVICE_INTERVAL_CONTEXT", "BOUNDARY_TIME_CONTEXT")]]
        device, seeds, selected_keys = _task_link_subset(augmented, round_id, trusted=trusted)
        if not trusted:
            # Original untrusted source ownership is excluded, but these new
            # exact device-only boundary observations remain valid context.
            device["device_tasks"].extend(additions)
            device["task_round_bindings"].extend(b for b in augmented["task_round_bindings"]
                if b.get("round_id") == round_id and b.get("relation") in
                   ("DEVICE_INTERVAL_CONTEXT", "BOUNDARY_TIME_CONTEXT"))
            selected_keys.update(task["task_key"] for task in additions)
    device["boundary_context_task_keys"] = sorted(boundary_keys & selected_keys)
    selected_typed = [deepcopy(task) for task in typed_all if task["task_key"] in selected_keys]
    missing_types = sorted(selected_keys - {task["task_key"] for task in selected_typed})

    host_list, hosts = _events(case.get("host_events") or [])
    source_list, sources = _events(old.get("source_events") or [])
    available = _available(hosts, sources)
    wanted = set()
    if trusted:
        # Keep the saved pairing and its ambiguity. Filtering first and pairing
        # again could manufacture a unique family from conflicting parents.
        references = _EventReferences(available)
        wanted = references.closure(_round_refs(row) | seeds | _descendants(row, available))
        device["source_events"] = [deepcopy(available[i]) for i in sorted(wanted) if i in sources]
        missing = _task_reference_status(device, available, seeds, references)
    else:
        for key in ("host_lanes", "host_pairing", "host_children", "coordination_breakdown"):
            row.pop(key, None)
        missing = set()
    selected_hosts = [deepcopy(available[event["event_index"]]) for event in host_list if event["event_index"] in wanted]
    selected_sources = [deepcopy(available[i]) for i in sorted(wanted) if i in available and i not in hosts]
    # Keep parent/source events that are not device-link leaves, too.
    device["source_events"] = selected_sources
    canonical = {event["event_index"]: event for event in [*selected_hosts, *selected_sources]}
    _canonical_refs(row, canonical)
    _canonical_refs(device.get("links", []), canonical)
    _canonical_refs(device.get("task_edges", []), canonical)
    metadata_ids = _metadata_refs(device) | _metadata_refs(selected_typed)
    all_metadata = (case.get("host_scan") or {}).get("device_trace_metadata_events") or []
    metadata = [deepcopy(event) for event in all_metadata if int(event["event_index"]) in metadata_ids]
    metadata_missing = sorted(metadata_ids - {int(event["event_index"]) for event in metadata})
    copy_fields = ("case", "rank", "bs", "S", "status", "error", "export_version", "capture_mode",
        "actual_bs_status", "batch_identity_scope", "declared_with_stack", "declaration_validation",
        "input_identity_validation", "source_model", "diagnostic_config", "kernel_path", "kernel_sha256", "trace_path")
    output = {key: deepcopy(case[key]) for key in copy_fields if key in case}
    clock = case.get("trace") or {}
    output.update(rounds=[row], selected_round_id=round_id, host_events=selected_hosts,
        device_task_links=device, device_engines={"schema": "u_device_engines_v1", "tasks": selected_typed,
            "classification_counts": dict(Counter(task["engine_classification"] for task in selected_typed)),
            "missing_classification_task_keys": missing_types},
        device_anchors=[deepcopy(task) for task in case.get("device_anchors") or [] if
            task.get("row_index") in {t.get("row_index") for t in device["device_tasks"]}],
        host_scan={"device_trace_metadata_events": metadata},
        trace={key: deepcopy(clock[key]) for key in ("status", "sha256", "clock_offset_ns", "max_clock_residual_ns",
               "clock_tolerance_ns", "anchor_count", "rejected_id_conflicts") if key in clock},
        missing_host_event_indexes=sorted((wanted - set(available)) | missing),
        missing_metadata_event_indexes=metadata_missing,
        selection_counts={"source_rounds": len(rounds), "selected_rounds": 1,
            "source_device_tasks": len(catalog), "selected_device_tasks": len(device["device_tasks"]),
            "source_host_events": len(host_list), "selected_host_events": len(selected_hosts),
            "boundary_context_tasks": len(boundary_keys & selected_keys)})
    return {"schema": SCHEMA, "case": case_name, "rank": rank, "round_id": round_id, "cases": [output],
        "truncated": False, "intervals_clipped": False, "not_full_history": True,
        "reference_contract": "Inline CPU fields equal to host_events/source_events[event_index] are omitted; "
            "resolve absent fields from that canonical event. Different inline values remain recorded.",
        "scope": "One exact original round. Native task spans are not engine busy/utilization. Boundary context "
            "is not current-cycle execution. No nearby timestamp becomes a submission proof."}


def export_existing(source, out, *, case_name="bs2-s7", rank="dp4", round_id="hc-26", max_packet_bytes=61440):
    case, info, protected = load_existing_case(source, case_name=case_name, rank=rank)
    payload = build_share(case, case_name=case_name, rank=rank, round_id=round_id)
    payload["source_json"] = info
    out = core._source_path(out)
    stem = "u_device_round_" + case_name + "_" + rank + "_" + round_id
    raw_path, part_path, manifest_path = [out / (stem + suffix) for suffix in (".json", ".txt", "_package.json")]
    if any(core._source_path(path) in protected for path in (raw_path, part_path, manifest_path)):
        raise ValueError("Share output would overwrite an input source")
    # This complete selected evidence is durable even when no single text
    # packet can fit. Never drop a function/task to satisfy a byte budget.
    core.atomic_json(core._io_path(raw_path), payload)
    packet = encode_packet(payload, max_packet_bytes=max_packet_bytes)
    with core.atomic_writer(core._io_path(part_path), encoding="ascii") as stream:
        stream.write(packet.decode("ascii"))
    envelope = json.loads(packet)
    manifest = {"schema": "u_device_round_package_v1", "part_count": 1, "parts": [part_path.name],
        "raw_bytes": envelope["raw_bytes"], "raw_sha256": envelope["raw_sha256"],
        "gzip_sha256": envelope["gzip_sha256"], "packet_bytes": len(packet), "one_copy": True,
        "truncated": False, "case": case_name, "rank": rank, "round_id": round_id,
        "complete_json": raw_path.name}
    core.atomic_json(core._io_path(manifest_path), manifest)
    return payload, manifest
