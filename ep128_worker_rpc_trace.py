"""One streaming pass for recorded Worker RPC/DP Host evidence.

The returned ``events`` preserve original trace indexes and complete intervals.
``rpc_dequeue`` is an enqueue-consumer *wall scope*, never automatically a pure
blocking wait. Generic waits retain ``CANDIDATE_ONLY`` proof. Their compact
``ancestor_event_indexes`` and ``ancestor_kinds`` are usable only when
``parent_chain_status`` is ``PYTHON_PARENT_CHAIN_VERIFIED`` (or the separately
reported ``BEGIN_END_STACK_VERIFIED``). Neither CANN queue names nor native
device Batch ID fields establish application RPC ownership.

The parser streams the trace once. Compact Python-ID nodes are retained only
for validating relevant ancestors; unrelated Python call trees are not emitted.
"""

from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
import re
import time

from ep128_swimlane_trace import _kind as _swimlane_kind


_SOURCE = re.compile(r"(?:^|/)(?P<path>[^:]+\.py)\(\d+\): (?P<function>[A-Za-z_]\w*)$")
_LOGICAL_FIELDS = frozenset((
    "runid", "captureid", "host", "hostname", "rank", "dprank", "dataparallelrank",
    "rpcid", "rpcseq", "rpcsequence", "rpcmethod", "method", "logicalbatchid",
    "applicationbatchid", "schedulerbatchid", "rpcbatchid", "requestbatchid",
    "collectiveid", "collectiveseq", "collectivesequence", "collectivegroupid",
    "groupid", "processgroupid", "processgroupname", "sequenceid", "sequencenumber",
    "clockdomain", "clockid", "monotonicns", "walltimens", "profilerstartns",
    "sessionid", "traceid", "dependencyid", "resultbatchid", "parentrpcid",
    "crossrankclockverified", "crossrankclockuncertaintyns", "crossrankclockoffsetns",
    "clocksource", "clockcalibrationid", "clockreferencens", "referencehost", "referenceclock",
))
_CLOCK_FIELDS = frozenset(("clockdomain", "clockid", "monotonicns", "walltimens", "profilerstartns",
    "crossrankclockverified", "crossrankclockuncertaintyns", "crossrankclockoffsetns",
    "clocksource", "clockcalibrationid", "clockreferencens", "referencehost", "referenceclock"))


def _scalar(value):
    if value is None or type(value) in (str, int, bool):
        return value
    if isinstance(value, (Decimal, float)):
        return str(value)
    return None


def _fields(core, raw):
    args = raw.get("args")
    args = args if isinstance(args, dict) else {}
    native = {str(k): _scalar(v) for k, v in args.items()
              if v is None or isinstance(v, (str, int, bool, float, Decimal))}
    normalized = {core.residual_arg_key(k): v for k, v in native.items()}
    logical = {key: value for key, value in normalized.items() if key in _LOGICAL_FIELDS}
    # Unqualified profiler Batch ID is preserved, not promoted to logical ID.
    return native, normalized, logical


def classify_name(name, args=None):
    """Return (kind, proof); names alone never prove a generic wait is IPC."""
    return _classify_name(str(name).replace("\\", "/"), str((args or {}).get("stage", "")).lower())


@lru_cache(maxsize=16384)
def _classify_name(name, stage):
    lower = name.lower()
    if not stage:
        stage_match = re.search(r"(?:^|\s)stage=([^\s]+)", lower)
        stage = stage_match[1] if stage_match else ""
    marker = stage + " " + lower
    if (re.search(r"(?:^|[ /])rpc[./:_-].*(?:dequeue|receive|recv)(?:\b|[ =])", marker)
            or marker in ("rpc.dequeue", "rpc.broadcast.dequeue", "rpc.receive", "rpc.recv")):
        return "rpc_dequeue", "EXPLICIT_RPC_SCOPE_ONLY"
    if (re.search(r"(?:^|[ /])rpc[./:_-].*(?:wait)(?:\b|[ =])", marker)
            or marker in ("rpc.wait", "rpc.broadcast.wait")):
        return "rpc_wait", "EXPLICIT_RPC_WAIT_SCOPE"
    explicit = {
        "schedule": "engine_schedule", "execute_model.submit": "engine_submit",
        "sample_tokens.submit": "engine_submit", "output.wait": "engine_output_wait",
        "update_from_output": "engine_update", "rpc.execute": "worker_execute",
        "rpc.sample": "worker_sample", "rpc.output.materialize": "output_materialize",
        "rpc.output.send": "output_send",
    }
    if stage in explicit:
        return explicit[stage], "EXPLICIT_STAGE_SCOPE"
    for key, kind in explicit.items():
        if re.search(r"(?:^|\s)stage=" + re.escape(key) + r"(?:\s|$)", lower):
            return kind, "EXPLICIT_STAGE_SCOPE"
    source = _SOURCE.search(name)
    if source:
        path, function = source["path"].lower(), source["function"]
        if path.endswith("shm_broadcast.py") and function == "dequeue":
            return "rpc_dequeue", "SOURCE_RPC_DEQUEUE_SCOPE"
        if path.endswith("shm_broadcast.py"):
            return "rpc_queue_wrapper", "CANDIDATE_ONLY"
        if ("multiproc_executor.py" in path or "multiproc_worker_utils.py" in path) and function in (
                "worker_busy_loop", "run_worker_execution_loop", "worker_loop"):
            return "worker_loop", "SOURCE_FUNCTION"
        worker = any(part in path for part in ("/worker/", "/worker_v2/"))
        if worker and function in ("execute_model", "sample_tokens"):
            return "worker_execute" if function == "execute_model" else "worker_sample", "SOURCE_FUNCTION"
        if path.endswith("dp_utils.py") and function == "sync_cudagraph_and_dp_padding":
            return "dp_sync", "SOURCE_FUNCTION"
        if path.endswith("distributed_c10d.py") and function in ("all_reduce", "all_gather", "all_gather_into_tensor"):
            return "all_reduce" if function == "all_reduce" else "collective", "SOURCE_FUNCTION"
        if ("/engine/" in path or "scheduler" in path) and function == "schedule":
            return "engine_schedule", "SOURCE_FUNCTION"
        if "scheduler" in path and function == "update_from_output":
            return "engine_update", "SOURCE_FUNCTION"
        if "/engine/" in path and function in ("step", "step_with_batch_queue", "_process_engine_step"):
            return "engine_step", "SOURCE_FUNCTION"
        if function in ("collective_rpc", "_run_workers", "execute_model", "sample_tokens") and (
                "/executor/" in path or "multiproc_executor.py" in path):
            return "rpc_submit", "SOURCE_FUNCTION"
        if (any(part in path for part in ("/queue.py", "/queues.py", "/zmq/", "shm_broadcast.py"))
                and function in ("get", "recv", "recv_multipart", "poll", "acquire_read", "wait", "dequeue")):
            return "ipc_candidate", "CANDIDATE_ONLY"
        if path.endswith("streams.py") and function in ("wait_stream", "wait_event"):
            return "stream_dependency", "NOT_HOST_BLOCKING_WAIT"
        if function == "synchronize" and ("torch_npu/" in path or "torch/" in path):
            return "cpu_sync", "CANDIDATE_ONLY"
    if lower.startswith(("enqueue@", "dequeue@")) or "ascendcl@aclrtstreamwaitevent" in lower:
        return None, None
    if re.search(r"^<built-in method (?:wait|poll|recv|recv_multipart|select|acquire|read)\b", lower):
        return "cpu_wait", "CANDIDATE_ONLY"
    if re.search(r"^<method ['\"](?:wait|poll|recv|recv_multipart|select|acquire|read)['\"]", lower):
        return "cpu_wait", "CANDIDATE_ONLY"
    if re.search(r"(?:^|[ .:])(?:zmq|socket).*\b(?:recv|poll)\b", lower):
        return "ipc_candidate", "CANDIDATE_ONLY"
    if re.search(r"^<built-in method synchronize\b|^(?:event|stream)::synchronize$|^ascendcl@aclrtsynchronize", lower):
        return "cpu_sync", "CANDIDATE_ONLY"
    existing = _swimlane_kind(name)
    if existing:
        return existing, "SOURCE_FUNCTION"
    return None, None


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino


def _device_process(name):
    normalized = re.sub(r"[^a-z0-9]", "", str(name).lower())
    return (normalized in ("ascendhardware", "aicpu", "aicore", "aivectorcore", "device", "kernel")
            or normalized.startswith(("ascendhardware", "devicememory")))


def scan_trace(core, trace_path, offset, expected_sha256, progress=None):
    """Read one trace pass, preserving supported Host scopes and exact ancestry.

    Caller supplies a CSV-verified clock offset. This function verifies source
    hash/stability, but never upgrades an unaligned offset to an aligned clock.
    ``events[*].args`` uses normalized keys; ``native_args`` keeps source names.
    ``logical_ids`` excludes unqualified ``batchid`` / device Batch ID.
    ``parent_chain_status`` can be PYTHON_PARENT_CHAIN_VERIFIED,
    BEGIN_END_STACK_VERIFIED, NO_PARENT_RECORDED, MISSING_PARENT,
    AMBIGUOUS_PARENT, PARENT_CYCLE, or DEPTH_LIMIT; only the two VERIFIED values
    represent a fully traversed, same-lane, contained chain. Independently,
    ``verified_ancestor_event_indexes`` contains only each successfully checked
    prefix edge, even if traversal later stops at a missing root. It must not
    be interpreted as a verified entire chain.
    """
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("A verified expected trace SHA256 is required")
    offset = int(offset)
    path = core._io_path(trace_path)
    before = _stamp(path)
    processes, threads = {}, {}
    counts, names, inventory, scan = Counter(), Counter(), Counter(), {}
    events, nodes, python_nodes, stacks = [], {}, defaultdict(list), defaultdict(list)
    clock_evidence = []
    last = time.monotonic()

    def node(raw, number, start, end, be_parent=None, force=False):
        args = core.residual_args(raw)
        pid, tid = core.residual_id(raw.get("pid")), core.residual_id(raw.get("tid"))
        pyid, parent = core.residual_id(args.get("pythonid")), core.residual_id(args.get("pythonparentid"))
        kind, proof = classify_name(raw.get("name", ""), args)
        value = {"event_index": number, "pid": pid, "tid": tid, "python_id": pyid,
                 "python_parent_id": parent, "start_ns": start, "end_ns": end,
                 "kind": kind, "begin_end_parent_event_index": be_parent}
        # Only IDs/coordinates are retained for unrelated Python ancestors.
        if pyid is not None or be_parent is not None or kind or force:
            nodes[number] = value
        if pyid is not None:
            python_nodes[(pid, tid, pyid)].append(value)
        return value, kind, proof

    def keep(raw, number, start, end, phase="X", end_number=None, be_parent=None):
        value, kind, proof = node(raw, number, start, end, be_parent, phase == "BE")
        if not kind:
            return
        native, args, logical = _fields(core, raw)
        item = {**value, "name": str(raw.get("name", "")), "cat": str(raw.get("cat", "")),
                "role": kind, "proof": proof, "duration_ns": end-start, "ph": phase,
                "ts": str(raw.get("ts", "")), "native_args": native, "args": args,
                "logical_ids": logical, "device_hint": core.residual_device_hint(raw, args),
                "rpc_wait_confirmed": kind == "rpc_wait", "event_type": "python" if "python_function" in str(raw.get("cat", "")) else "scope"}
        item["swimlane_kind"] = _swimlane_kind(raw.get("name", ""))
        if "dur" in raw:
            item["dur"] = str(raw["dur"])
        if end_number is not None:
            item["end_event_index"] = end_number
        events.append(item)

    for number, raw in enumerate(core.residual_iter_trace_events(path, stats=scan), 1):
        counts["trace_events"] += 1
        phase, name = raw.get("ph"), str(raw.get("name", ""))
        pid, tid = core.residual_id(raw.get("pid")), core.residual_id(raw.get("tid"))
        normalized_args = core.residual_args(raw)
        if _CLOCK_FIELDS.intersection(normalized_args):
            native, normalized, logical = _fields(core, raw)
            clock_evidence.append({"event_index":number,"name":name,"pid":pid,"tid":tid,"ph":phase,
                                   "ts":str(raw["ts"]) if "ts" in raw else None,
                                   "native_args":native,"args":normalized,"logical_ids":logical})
        if phase == "M":
            if name == "process_name":
                processes[pid] = str(core.residual_args(raw).get("name", ""))
            elif name == "thread_name":
                threads[(pid, tid)] = str(core.residual_args(raw).get("name", ""))
            continue
        kind, _ = classify_name(name, core.residual_args(raw))
        if kind:
            inventory[(kind, name)] += 1
        if phase not in ("X", "B", "E"):
            continue
        try:
            start = core.a_ns(raw["ts"]) + offset
        except (KeyError, TypeError, ValueError, ArithmeticError):
            counts["invalid_timed_events"] += 1
            continue
        lane = pid, tid
        if phase == "B":
            stacks[lane].append((number, raw, start, stacks[lane][-1][0] if stacks[lane] else None))
        elif phase == "E":
            if not stacks[lane]:
                counts["unmatched_end_events"] += 1
                continue
            begin, opened, left, parent = stacks[lane].pop()
            if name and name != str(opened.get("name", "")):
                counts["mismatched_end_events"] += 1
                continue
            if start < left:
                counts["negative_duration_events"] += 1
                continue
            keep(opened, begin, left, start, "BE", number, parent)
            counts["matched_begin_end_events"] += 1
        else:
            try:
                duration = core.a_ns(raw["dur"])
            except (KeyError, TypeError, ValueError, ArithmeticError):
                counts["invalid_timed_events"] += 1
                continue
            if duration < 0:
                counts["negative_duration_events"] += 1
                continue
            # Python IDs on unrelated complete functions are ancestry nodes,
            # not emitted function trees. B/E containment also stays explicit.
            keep(raw, number, start, start+duration, be_parent=stacks[lane][-1][0] if stacks[lane] else None)
            counts["zero_duration_events"] += int(duration == 0)
        now = time.monotonic()
        if progress and (number % 100000 == 0 or now-last >= 5):
            progress("Worker RPC evidence: " + format(number, ",") + " trace events")
            last = now
    counts["unmatched_begin_events"] = sum(len(stack) for stack in stacks.values())
    if _stamp(path) != before or scan.get("sha256", "").lower() != expected_sha256.lower():
        raise ValueError("Trace changed or SHA256 differs during Worker RPC scan")

    def ancestry(event):
        current, ancestors, seen, mode = event, [], {event["event_index"]}, None
        for _ in range(512):
            pyparent = current.get("python_parent_id")
            beparent = current.get("begin_end_parent_event_index")
            if pyparent is not None:
                candidates = [p for p in python_nodes.get((current["pid"], current["tid"], pyparent), ())
                              if p["start_ns"] <= current["start_ns"] <= current["end_ns"] <= p["end_ns"]]
                if len(candidates) != 1:
                    return ancestors, "MISSING_PARENT" if not candidates else "AMBIGUOUS_PARENT"
                parent = candidates[0]
                mode = mode or "PYTHON_PARENT_CHAIN_VERIFIED"
            elif beparent is not None:
                parent = nodes.get(beparent)
                if parent is None or (parent["pid"],parent["tid"]) != (current["pid"],current["tid"]) or not (
                        parent["start_ns"] <= current["start_ns"] <= current["end_ns"] <= parent["end_ns"]):
                    return ancestors, "MISSING_PARENT"
                mode = mode or "BEGIN_END_STACK_VERIFIED"
            else:
                return ancestors, mode or "NO_PARENT_RECORDED"
            if parent["event_index"] in seen:
                return ancestors, "PARENT_CYCLE"
            seen.add(parent["event_index"])
            ancestors.append(parent)
            current = parent
        return ancestors, "DEPTH_LIMIT"

    retained = []
    for event in events:
        process = processes.get(event["pid"], "")
        if event["device_hint"] or _device_process(process):
            counts["device_events_rejected"] += 1
            continue
        event["process_name"] = process
        event["thread_name"] = threads.get((event["pid"], event["tid"]), "")
        ancestors, status = ancestry(event)
        event["parent_chain_status"] = status
        event["ancestor_event_indexes"] = [item["event_index"] for item in ancestors]
        event["verified_ancestor_event_indexes"] = [item["event_index"] for item in ancestors]
        event["ancestor_kinds"] = [item["kind"] for item in ancestors if item.get("kind")]
        counts[event["kind"]] += 1
        names[event["name"]] += 1
        retained.append(event)
    retained.sort(key=lambda e:(e["start_ns"], e["end_ns"], e["event_index"]))
    counts["retained_events"] = len(retained)
    counts["compact_parent_nodes"] = len(nodes)
    rpc_scopes = sum(counts[k] for k in ("rpc_dequeue", "rpc_wait"))
    return {"schema":"worker_rpc_trace_scan_v1", "events":retained,
            "process_names":processes,
            "thread_names":[{"pid":pid,"tid":tid,"name":name} for (pid,tid),name in threads.items()],
            "sha256":scan["sha256"], "clock_offset_ns":offset, "trace_passes":1,
            "clock_evidence":clock_evidence,
            "counts":dict(counts), "event_name_counts":dict(names),
            "candidate_inventory":[{"kind":kind,"name":name,"count":count}
                                   for (kind,name),count in sorted(inventory.items())],
            "coverage":{"rpc_scope_status":"RECORDED" if rpc_scopes else "NOT_RECORDED",
                        "rpc_scopes":rpc_scopes,
                        "explicit_rpc_wait_scopes":counts["rpc_wait"],
                        "worker_methods":counts["worker_execute"]+counts["worker_sample"],
                        "dp_sync_scopes":counts["dp_sync"],
                        "absence_is_not_zero_wait":True,
                        "scope":"Recorded Host evidence only. Dequeue wall includes non-wait work. "
                                "Generic waits need verified Worker/RPC context; native Batch ID and CANN queues are not application RPC IDs."}}
