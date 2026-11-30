"""Explicit device-engine evidence and recorded interval accounting.

Operator/function names never select an engine. Task spans describe profiler
records, not continuous hardware activity, utilization, or time spent computing.
Host overlap is context; only the saved source resolver can confirm submission.
"""

from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal
import math
import re


SCHEMA = "u_device_engines_v1"
ENGINES = ("AICPU", "AICORE", "AIVECTOR", "MIXED_AICORE", "COMMUNICATION", "DMA", "CONTROL", "UNKNOWN", "CONFLICT")
_FIELDS = {"tasktype", "coretype", "coretypes", "acceleratorcore", "engine", "enginetype",
           "executionengine", "processor", "processortype", "devicetype", "kerneltype"}
_KINDS = {
    "AICPU": {"AICPU", "AICPUKERNEL"},
    "AICORE": {"AICORE", "AIC", "CUBE", "AICUBECORE", "AICOREKERNEL"},
    "AIVECTOR": {"AIVECTOR", "AIVECTORCORE", "AIV", "AIVEC", "VECTOR", "AIVECTORKERNEL"},
    "MIXED_AICORE": {"MIXAIC", "MIXAIV", "MIXAICORE", "MIXEDAICORE", "MIXEDCORE"},
    "COMMUNICATION": {"HCCL", "HCCLTASK", "COMMUNICATION", "COMM", "CCL"},
    "DMA": {"DMA", "SDMA", "SDMASQE", "UBDMA", "PCIEDMASQE", "MEMCPY", "MEMCPYASYNC", "MEMCPY2D", "MEMCPY2DASYNC",
            "MEMCPYADDRASYNC", "MEMSET", "MEMSETASYNC", "MEMSETSQE"},
    "CONTROL": {"CONTROL", "EVENTRECORD", "EVENTWAIT", "STREAMWAIT", "STREAMWAITEVENT",
                "EVENT", "EVENTSQE", "EVENTRECORDSQE", "EVENTWAITSQE", "NOTIFY", "NOTIFYSQE",
                "NOTIFYRECORD", "NOTIFYWAIT", "NOTIFYRECORDSQE", "NOTIFYWAITSQE", "CONDITION", "CONDITIONSQE"},
}
_CLASS = {value: kind for kind, values in _KINDS.items() for value in values}
_PHYSICAL = {"AICPU", "AICORE", "AIVECTOR", "MIXED_AICORE"}
_ACTIVITIES = {"COMMUNICATION", "DMA", "CONTROL"}
_IDENTITY = ("task_key", "row_index", "row_indices", "csv_row_index", "source_kind", "trace_event_index",
             "trace_event_indexes", "name", "op_type", "device_id", "stream_id", "task_id", "model_id",
             "context_id", "batch_id", "subtask_id", "catalog_identity_status", "counts_as_independent_task",
             "trace_pid", "trace_tid")


def _normalized(value):
    return re.sub(r"[^A-Z0-9]", "", value.upper()) if isinstance(value, str) else ""


def _wire(value):
    if value is None or type(value) in (bool, str, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {"non_finite_float": True}
    if isinstance(value, Decimal):
        return {"decimal_exact": str(value)}
    if isinstance(value, (tuple, list)):
        return [_wire(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _wire(item) for key, item in value.items()}
    return {"unavailable_type": type(value).__name__}


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("Expected an exact integer timestamp/index")
    return int(value)


def _values(value):
    return value if isinstance(value, (tuple, list)) else [value]


def _field_evidence(record, origin, **identity):
    result = []
    if not isinstance(record, dict):
        return result
    for field, raw in record.items():
        if _normalized(field).lower() not in _FIELDS or raw is None or raw == "":
            continue
        for value in _values(raw):
            result.append({"source": origin, "field": field, "raw_value": _wire(value),
                           "normalized_value": _normalized(value),
                           "classification": _CLASS.get(_normalized(value), "UNKNOWN"), **identity})
    return result


def _explicit_evidence(record, origin, **identity):
    result = _field_evidence(record, origin, **identity)
    containers = [(origin, record)]
    for container in ("args", "raw_engine_fields", "engine_fields", "raw_fields", "pmu"):
        child = record.get(container)
        result.extend(_field_evidence(child, origin + "." + container, **identity))
        if isinstance(child, dict):
            containers.append((origin + "." + container, child))
    for source, child in containers:
        for hint in child.get("native_engine_hints") or []:
            if not isinstance(hint, dict):
                continue
            field = hint.get("field", hint.get("normalized_field", ""))
            if _normalized(field).lower() not in _FIELDS:
                continue
            result.extend(_field_evidence({field: hint.get("value")},
                source + ".native_engine_hints." + str(hint.get("location", "unknown")), **identity))
    return result


def _observation_keys(event):
    result = set(event.get("candidate_task_keys") or [])
    for field in ("represented_by_task_key", "task_key"):
        value = event.get(field)
        if isinstance(value, str) and value:
            result.add(value)
    return result


def _trace_index(event):
    value = event.get("trace_event_index", event.get("event_index"))
    try:
        return _integer(value)
    except (TypeError, ValueError):
        return None


def _record_scope(event):
    if isinstance(event.get("record_scope"), str) and event["record_scope"]:
        return event["record_scope"]
    names = event.get("process_metadata_names") or [event.get("process_name")]
    # A verified M record can identify a communication *view* even though
    # that process is not a physical-device track. This does not grant engine
    # evidence or physical timing eligibility to its duplicated envelopes.
    if "Communication" in names and event.get("process_metadata_event_indexes"):
        return "COMMUNICATION_VIEW"
    if event.get("device_process_verified") is True:
        if "Communication" in names:
            return "COMMUNICATION_VIEW"
        if "Ascend Hardware" in names:
            return "ASCEND_HARDWARE"
    return "UNKNOWN_VIEW"


def _track_evidence(event):
    # A native hint can identify a device event without proving its process or
    # track. Track names are engine evidence only after that separate check.
    if event.get("device_process_verified") is not True:
        return []
    result = []
    for role in ("thread", "process"):
        names = event.get(role + "_metadata_names")
        if names is None:
            names = [event[role + "_name"]] if event.get(role + "_name") is not None else []
        indexes = deepcopy(event.get(role + "_metadata_event_indexes") or [])
        for name in names:
            classification = _CLASS.get(_normalized(name), "UNKNOWN")
            result.append({"source": "VERIFIED_DEVICE_TRACK", "field": role + "_name",
                "raw_value": _wire(name), "normalized_value": _normalized(name),
                "classification": classification, "trace_event_index": _trace_index(event),
                "pid": event.get("pid"), "tid": event.get("tid"), "metadata_event_indexes": indexes})
    return result


def _classify_tasks(task_links, trace_observations=None):
    observations = list(task_links.get("trace_device_observations") or []) if trace_observations is None else list(trace_observations)
    by_index, by_key = defaultdict(list), defaultdict(list)
    for event in observations:
        number = _trace_index(event)
        if number is not None:
            by_index[number].append(event)
        for key in _observation_keys(event):
            by_key[key].append(event)
    key_counts = Counter(task.get("task_key") for task in task_links.get("device_tasks") or [])
    tasks, diagnostics = [], []
    for task in task_links.get("device_tasks") or []:
        key = task.get("task_key")
        evidence = _explicit_evidence(task, "CATALOG_TASK")
        linked = {}
        indexes = list(task.get("trace_event_indexes") or [])
        if task.get("trace_event_index") is not None:
            indexes.append(task["trace_event_index"])
        for number in indexes:
            try:
                matches = by_index.get(_integer(number), ())
            except (TypeError, ValueError):
                diagnostics.append({"task_key": key, "status": "INVALID_TRACE_EVENT_INDEX", "value": _wire(number)})
                continue
            for event in matches:
                linked[id(event)] = event
        for event in by_key.get(key, ()):
            linked[id(event)] = event
        ambiguous_observations = []
        device_values = set()
        record_scopes = set()
        trace_lanes = []
        if task.get("device_id") not in (None, ""):
            device_values.add(str(task["device_id"]))
        for event in linked.values():
            candidates = set(event.get("candidate_task_keys") or [])
            ambiguous = len(candidates) > 1 or event.get("catalog_match_status") == "AMBIGUOUS_CSV_MATCH"
            # Keep ambiguous candidate raw fields for audit, without applying
            # one observation's engine/device to several unproven tasks.
            if ambiguous:
                ambiguous_observations.append({"trace_event_index": _trace_index(event),
                    "candidate_task_keys": deepcopy(event.get("candidate_task_keys") or []),
                    "engine_evidence": _explicit_evidence(event, "AMBIGUOUS_TRACE_OBSERVATION",
                                                          trace_event_index=_trace_index(event)) + _track_evidence(event)})
                continue
            if _observation_keys(event) and key not in _observation_keys(event):
                diagnostics.append({"task_key": key, "status": "TRACE_TASK_IDENTITY_MISMATCH",
                                    "trace_event_index": _trace_index(event)})
                continue
            evidence.extend(_explicit_evidence(event, "TRACE_DEVICE_EVENT", trace_event_index=_trace_index(event)))
            evidence.extend(_track_evidence(event))
            record_scopes.add(_record_scope(event))
            trace_lanes.append({"trace_event_index": _trace_index(event), "pid": event.get("pid"),
                                "tid": event.get("tid"), "record_scope": _record_scope(event)})
            if event.get("device_id") not in (None, ""):
                device_values.add(str(event["device_id"]))
        classified = sorted({item["classification"] for item in evidence if item["classification"] != "UNKNOWN"})
        physical = sorted(set(classified).intersection(_PHYSICAL))
        activities = sorted(set(classified).intersection(_ACTIVITIES))
        physical_class = physical[0] if len(physical) == 1 else "CONFLICT" if physical else "UNKNOWN"
        activity = activities[0] if len(activities) == 1 else "CONFLICT" if activities else "UNKNOWN"
        # HCCL is communication evidence, not a physical AICPU/AICore vote.
        # Explicit core and activity fields may legitimately describe both.
        engine = "CONFLICT" if "CONFLICT" in (physical_class, activity) else (
            physical_class if physical else activity)
        scope = task.get("record_scope")
        if not scope:
            scope = "KERNEL_CSV" if task.get("source_kind") in ("CSV", "KERNEL_CSV") else (
                next(iter(record_scopes)) if len(record_scopes) == 1 else
                "MULTIPLE_RECORDED_VIEWS" if record_scopes else "UNKNOWN_VIEW")
        item = {field: _wire(task[field]) for field in _IDENTITY if field in task}
        item.update(engine_classification=engine, physical_engine_classification=physical_class,
                    activity_class=activity, engine_evidence=evidence,
                    recognized_engine_candidates=classified, physical_engine_candidates=physical,
                    activity_candidates=activities, record_scope=scope, record_scope_candidates=sorted(record_scopes),
                    physical_timing_eligible=scope in ("KERNEL_CSV", "ASCEND_HARDWARE") and physical_class in _PHYSICAL,
                    trace_lanes=trace_lanes,
                    engine_status="CONFLICTING_EXPLICIT_EVIDENCE" if engine == "CONFLICT" else
                                  "CLASSIFIED_EXPLICIT_EVIDENCE" if classified else "NO_RECOGNIZED_EXPLICIT_ENGINE",
                    ambiguous_trace_observations=ambiguous_observations,
                    device_id_candidates=sorted(device_values),
                    device_identity_status="CONFIRMED_EXPLICIT_ID" if len(device_values) == 1 else
                                           "CONFLICTING_DEVICE_IDS" if device_values else "MISSING_DEVICE_ID",
                    resolved_device_id=next(iter(device_values)) if len(device_values) == 1 else None)
        try:
            a, b = _integer(task.get("start_ns")), _integer(task.get("end_ns"))
            if b < a:
                raise ValueError("Reversed task interval")
            item.update(start_ns=str(a), end_ns=str(b), duration_ns=str(b-a),
                        interval_status="ZERO_DURATION_OBSERVATION" if a == b else "RECORDED_INTERVAL")
        except (TypeError, ValueError):
            item.update(start_ns=_wire(task.get("start_ns")), end_ns=_wire(task.get("end_ns")),
                        duration_ns=None, interval_status="INVALID_OR_MISSING_INTERVAL")
        item["aggregate_eligible"] = (isinstance(key, str) and bool(key) and key_counts[key] == 1
                                      and task.get("counts_as_independent_task", True) is not False
                                      and item["interval_status"] != "INVALID_OR_MISSING_INTERVAL")
        item["physical_timing_eligible"] &= (item["aggregate_eligible"] and len(device_values) == 1 and engine != "CONFLICT")
        preferred = [lane for lane in trace_lanes if lane["record_scope"] == "ASCEND_HARDWARE"] or trace_lanes
        for field, lane_key in (("trace_pid", "pid"), ("trace_tid", "tid")):
            if field not in item:
                values = {str(lane[lane_key]) for lane in preferred if lane.get(lane_key) is not None}
                item[field] = next(iter(values)) if len(values) == 1 else None
        if key_counts[key] != 1:
            diagnostics.append({"task_key": key, "status": "DUPLICATE_TASK_KEY", "count": key_counts[key]})
        tasks.append(item)
    return tasks, diagnostics


def enrich_device_engines(task_links, *, trace_observations=None):
    """Return a new complete catalog annotated with explicit engine evidence."""
    output = deepcopy(task_links)
    classified, diagnostics = _classify_tasks(task_links, trace_observations)
    for original, additions in zip(output.get("device_tasks") or [], classified):
        original.update(additions)
    output["engine_classification_schema"] = SCHEMA
    output["engine_diagnostics"] = diagnostics
    return output


def _union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end == start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def _groups(tasks, task_links, rounds, diagnostics):
    by_key = {task["task_key"]: task for task in tasks if task.get("aggregate_eligible")}
    by_round = {row.get("round_id"): row for row in rounds}
    groups = {}
    for binding in task_links.get("task_round_bindings") or []:
        if binding.get("relation") != "DEVICE_CYCLE_OVERLAP":
            continue
        key, round_id = binding.get("task_key"), binding.get("round_id")
        task = by_key.get(key)
        if task is None:
            diagnostics.append({"task_key": key, "round_id": round_id, "status": "TASK_EXCLUDED_OR_MISSING_FROM_INTERVAL_ACCOUNTING"})
            continue
        a, b = int(task["start_ns"]), int(task["end_ns"])
        row = by_round.get(round_id)
        try:
            if row is not None:
                left, right = _integer(row.get("start_ns")), _integer(row.get("end_ns"))
                if right < left:
                    raise ValueError("Reversed cycle")
                if (a == b and not left <= a < right) or (a < b and not (a < right and b > left)):
                    raise ValueError("Task does not overlap the half-open cycle")
                a, b = max(a, left), min(b, right)
            else:
                a = max(a, _integer(binding.get("overlap_start_ns")))
                b = min(b, _integer(binding.get("overlap_end_ns")))
            if b < a:
                raise ValueError("Binding and task do not overlap")
        except (TypeError, ValueError):
            diagnostics.append({"task_key": key, "round_id": round_id, "status": "INVALID_DEVICE_CYCLE_BINDING"})
            continue
        device = task["resolved_device_id"]
        partition = "device:" + device if device is not None else "unresolved-task:" + key
        group_key = (str(round_id), partition, task["engine_classification"], task["activity_class"], task["record_scope"])
        group = groups.setdefault(group_key, {"round_id": round_id, "device_id": device,
            "device_partition": partition, "device_identity_status": task["device_identity_status"],
            "engine_classification": task["engine_classification"], "activity_class": task["activity_class"],
            "physical_engine_classification": task["physical_engine_classification"], "record_scope": task["record_scope"],
            "physical_timing_eligible": task["physical_timing_eligible"], "members": defaultdict(list)})
        group["members"][key].append((a, b))
    output = []
    for key in sorted(groups):
        group = groups[key]
        members = group.pop("members")
        # Repeated bindings must not multiply one task's duration. Streams are
        # also not added together to obtain a wall-clock measurement.
        per_task = {key: _union(intervals) for key, intervals in members.items()}
        intervals = [item for values in per_task.values() for item in values]
        merged = _union(intervals)
        total = sum(end-start for start, end in intervals)
        union = sum(end-start for start, end in merged)
        points = [value for intervals in members.values() for interval in intervals for value in interval]
        minimum, maximum = min(points), max(points)
        group.update(task_keys=sorted(members), task_count=len(members),
            zero_duration_task_count=sum(int(by_key[key]["duration_ns"]) == 0 for key in members),
            task_duration_sum_ns=str(total), interval_union_ns=str(union),
            min_start_ns=str(minimum), max_end_ns=str(maximum), span_ns=str(maximum-minimum),
            overlapping_task_time_ns=str(total-union), recorded_gap_inside_span_ns=str(maximum-minimum-union),
            union_intervals=[{"start_ns": str(a), "end_ns": str(b)} for a, b in merged],
            accounting_scope="DEVICE_CYCLE_OVERLAP; original task intervals clipped to the recorded device cycle",
            interpretation="Recorded interval union, not continuous engine activity or utilization; sum/span are not busy time")
        output.append(group)
    return output


def build_engine_summary(case):
    """Summarize saved device evidence without trace I/O or Host-clock guesses.

    Clock-failed device-only exports remain classifiable on their CSV axis.
    Unknown device identities are kept in separate task partitions, so they
    cannot manufacture cross-device overlap. Missing data stays unavailable.
    """
    task_links = case.get("device_task_links") or {}
    tasks, diagnostics = _classify_tasks(task_links)
    all_groups = _groups(tasks, task_links, case.get("rounds") or [], diagnostics)
    envelopes, groups = [], []
    for group in all_groups:
        target = envelopes if (group["record_scope"] == "COMMUNICATION_VIEW"
                               or group["engine_classification"] == "COMMUNICATION") else groups
        target.append(group)
    host_scope, source = [], []
    clock_status = task_links.get("clock_alignment_status", (case.get("trace") or {}).get("status"))
    host_trusted = clock_status == "ALIGNED_X_EVENTS" and case.get("status") != "ERROR"
    for binding in task_links.get("task_round_bindings") or []:
        if host_trusted and binding.get("relation") != "DEVICE_CYCLE_OVERLAP":
            host_scope.append(deepcopy(binding))
    for link in task_links.get("links") or []:
        if host_trusted and link.get("host_associations"):
            source.append({"task_key": link.get("task_key"), "source_link_status": link.get("status"),
                "source_event_indexes": deepcopy(link.get("source_event_indexes") or []),
                "missing_source_event_indexes": deepcopy(link.get("missing_source_event_indexes") or []),
                "host_associations": deepcopy(link["host_associations"])})
    return {"schema": SCHEMA, "case": case.get("case"), "rank": case.get("rank"),
        "clock_alignment_status": clock_status, "host_evidence_status": "SAVED_EVIDENCE" if host_trusted else "UNAVAILABLE",
        "task_count": len(tasks), "classification_counts": dict(Counter(t["engine_classification"] for t in tasks)),
        "physical_task_counts": dict(Counter(t["physical_engine_classification"] for t in tasks if t["physical_timing_eligible"])),
        "classification_count_scope": "Catalog records, including retained communication-view observations; not an independent physical-task count",
        "tasks": tasks, "groups": groups, "communication_envelope_groups": envelopes, "diagnostics": diagnostics,
        "host_scope_relations": host_scope, "host_source_evidence": source,
        "classification_policy": "Only explicit Task Type/Accelerator Core/engine fields and verified exact device-track metadata; no operator or function-name inference",
        "timing_policy": "All original task spans retained. Per-round/device engine unions use device-cycle bindings only; Host scopes and source proof remain separate",
        "limitations": ["A task's recorded duration/span does not prove its engine was continuously computing.",
            "Overlapping streams require interval union; task duration sum and enclosing span are separate quantities.",
            "COMMUNICATION/DMA/CONTROL require explicit exported type evidence; names alone remain UNKNOWN.",
            "Communication-view envelopes are grouped separately and are not physical-core task timing.",
            "No Host-time overlap or function name is promoted to submission proof.",
            "Unclassified and conflicting records are retained; zero duration is not invented for unknown markers."]}
