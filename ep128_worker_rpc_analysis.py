"""Conservative, offline Worker RPC waiting and DP arrival analysis.

Queue-call wall time is not automatically a blocking wait. Native device Batch
ID, local HC numbers, and uncalibrated epoch-looking clocks never establish a
cross-rank logical collective. This module performs no IO or model execution.
"""

from collections import Counter, defaultdict
import re


_VERIFIED = {"VERIFIED", "PYTHON_PARENT_CHAIN_VERIFIED", "VERIFIED_PYTHON_PARENT_CHAIN", "BEGIN_END_STACK_VERIFIED"}
_EXECUTION = {"AICPU", "AICORE", "AIVECTOR", "MIXED_AICORE", "DMA"}
_LIMITS = [
    "Host durations are wall intervals, including descheduling and call overhead, not CPU busy time.",
    "A queue dequeue scope alone is not a measured RPC blocking wait.",
    "Overlap with recorded device execution or HC is temporal coverage, not proof that all dependencies are ready.",
    "Outside recorded execution is a candidate gap, not proven device idle or recoverable EngineCore latency.",
    "Worker method gaps are unclassified upper bounds, not measured RPC waiting.",
    "Local HC numbers and native device Batch ID do not identify the same logical collective across ranks.",
]


def _key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _kind(event):
    return event.get("kind", event.get("role", ""))


def _lane(event):
    return str(event.get("pid")), str(event.get("tid"))


def _span(event):
    return int(event["start_ns"]), int(event["end_ns"])


def _union(items):
    result = []
    for a, b in sorted((int(a), int(b)) for a, b in items if int(b) > int(a)):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


def _intersection(left, right):
    a, b, result = _union(left), _union(right), []
    i = j = 0
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if start < end:
            result.append((start, end))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return result


def _subtract(items, mask):
    mask, result = _union(mask), []
    for left, right in _union(items):
        current = left
        for a, b in mask:
            if b <= current:
                continue
            if a >= right:
                break
            if current < a:
                result.append((current, min(a, right)))
            current = max(current, b)
            if current >= right:
                break
        if current < right:
            result.append((current, right))
    return result


def _amount(items):
    return sum(b-a for a, b in _union(items))


def _record(event):
    return {key: event.get(key) for key in ("event_index", "name", "pid", "tid", "kind")}


def _bounds(record):
    a, b = _span(record)
    return {"start_ns": a, "end_ns": b, "duration_ns": b-a}


class _Parents:
    def __init__(self, events):
        self.events = {int(e["event_index"]): e for e in events}
        self.ids = defaultdict(list)
        for event in events:
            if event.get("python_id") is not None:
                self.ids[(*_lane(event), str(event["python_id"]))].append(event)

    def ancestor_ids(self, event):
        result, visited = set(), {event["event_index"]}
        current = event
        # The trace scanner can verify a complete parent path while retaining
        # only relevant nodes. Never substitute mere time containment.
        proven = list(event.get("verified_ancestor_event_indexes") or [])
        if event.get("parent_chain_status") in _VERIFIED:
            proven.extend(event.get("ancestor_event_indexes") or [])
        if proven:
            for number in proven:
                parent = self.events.get(int(number))
                if parent is not None and _lane(parent) == _lane(event):
                    a, b = _span(parent)
                    c, d = _span(event)
                    if a <= c <= d <= b:
                        result.add(int(number))
        while True:
            direct = current.get("parent_event_index", current.get("begin_end_parent_event_index"))
            if direct is not None:
                candidates = [self.events[int(direct)]] if int(direct) in self.events else []
            elif current.get("python_parent_id") is not None:
                candidates = self.ids.get((*_lane(current), str(current["python_parent_id"])), [])
            else:
                break
            candidates = [p for p in candidates if _lane(p) == _lane(current)
                          and _span(p)[0] <= _span(current)[0] <= _span(current)[1] <= _span(p)[1]]
            if len(candidates) != 1:
                break
            parent = candidates[0]
            number = int(parent["event_index"])
            if number in visited:
                break
            result.add(number)
            visited.add(number)
            current = parent
        return result


def _is_worker(event):
    if _kind(event) in ("worker_execute", "worker_sample"):
        return True
    name = str(event.get("name", "")).replace("\\", "/")
    return bool(re.search(r"(?:vllm|vllm_ascend)/.*worker/.*(?:model_runner|worker)[^/]*\.py\(\d+\): (?:execute_model|sample_tokens)$", name))


def _is_loop(event):
    if _kind(event) == "worker_loop":
        return True
    name = str(event.get("name", "")).replace("\\", "/")
    return bool(re.search(r"(?:vllm|vllm_ascend)/.*(?:multiproc|worker).*\.py\(\d+\): (?:worker_busy_loop|run_worker_execution_loop)$", name))


def _is_queue(event):
    name = str(event.get("name", "")).replace("\\", "/")
    if re.search(r"(?:output|response|materialize)", name, re.I):
        return False
    if name.startswith(("Enqueue@", "Dequeue@", "AscendCL@")):
        return False
    return (_kind(event) in ("rpc_dequeue", "rpc_wait")
            or bool(re.search(r"(?:vllm|vllm_ascend)/.*shm_broadcast\.py\(\d+\): dequeue$", name))
            or bool(re.search(r"(?:^|[ ;])(?:stage=)?rpc\.(?:broadcast\.)?(?:dequeue|wait)(?:[ ;]|$)", name, re.I)))


def _explicit_wait(event):
    if _kind(event) == "rpc_wait":
        return True
    name = str(event.get("name", ""))
    return bool(re.search(r"(?:^|[ ;])(?:stage=)?rpc\.(?:broadcast\.)?wait(?:[ ;]|$)", name, re.I))


def _blocking(event):
    if _kind(event) in ("stream_dependency", "cpu_sync", "output_materialize", "engine_output_wait"):
        return False
    if _kind(event) == "cpu_wait":
        return True
    name = str(event.get("name", ""))
    return bool(re.search(r"^<built-in method (?:wait|poll|recv|recv_into|acquire)\b|(?:^|[.: ])(?:poll|recv|wait)(?:\(.*\))?$", name))


def _dp(event):
    if _kind(event) == "dp_sync":
        return True
    name = str(event.get("name", "")).replace("\\", "/")
    return bool(re.search(r"(?:vllm|vllm_ascend)/.*dp_utils\.py\(\d+\): sync_cudagraph_and_dp_padding$", name))


def _outermost(events):
    result = []
    for event in events:
        a, b = _span(event)
        if not any(_lane(other) == _lane(event) and _span(other)[0] <= a <= b <= _span(other)[1]
                   and (_span(other) != (a, b) or int(other["event_index"]) < int(event["event_index"]))
                   for other in events if other is not event):
            result.append(event)
    return sorted(result, key=lambda e: (*_lane(e), *_span(e), int(e["event_index"])))


def _logical(event):
    merged = {}
    for field in ("args", "normalized_args", "logical_ids"):
        values = event.get(field) or {}
        if isinstance(values, dict):
            merged.update({_key(k): v for k, v in values.items() if type(v) in (str, int)})
    aliases = {"run_id": ("runid", "profilerrunid"),
               "group_id": ("dpgroupid", "processgroupid", "logicalgroupid", "groupid"),
               "collective_id": ("logicalcollectiveid", "collectiveid"),
               "rpc_id": ("logicalrpcid", "rpcid", "rpcseq"),
               "logical_batch_id": ("logicalbatchid", "schedulerbatchid")}
    # Deliberately exclude generic Batch ID, Sequence Number and HC ordinal.
    return {key: str(merged[alias]) for key, names in aliases.items()
            for alias in names if alias in merged and merged[alias] != ""
            and alias == next(a for a in names if a in merged and merged[a] != "")}


def _coverage(intervals, windows, hc, device, aligned):
    wall = _amount(intervals)
    if not aligned or not windows:
        return {"wall_ns": wall, "coverage_status": "CLOCK_UNALIGNED" if not aligned else "NO_MEASUREMENT_WINDOWS",
                "measured_wall_ns": None, "outside_measured_window_ns": None,
                "hc_covered_ns": None, "outside_hc_ns": None,
                "device_execution_covered_ns": None, "not_covered_by_recorded_execution_ns": None,
                "coverage_pieces": []}
    measured = _intersection(intervals, windows)
    dev = _intersection(measured, device)
    host_hc = _intersection(measured, hc) if hc is not None else None
    uncovered = _subtract(measured, device)
    outside = _subtract(intervals, windows)
    pieces = [(a,b,"RECORDED_EXECUTION_OVERLAP") for a,b in dev]
    pieces += [(a,b,"NO_RECORDED_EXECUTION_CANDIDATE") for a,b in uncovered]
    pieces += [(a,b,"OUTSIDE_MEASURED_CAPTURE") for a,b in outside]
    assert sum(b-a for a,b,_ in pieces) == wall
    return {"wall_ns": wall, "coverage_status": "MEASURED_INTERVAL_PARTITION",
            "measured_wall_ns": _amount(measured), "outside_measured_window_ns": _amount(outside),
            "hc_covered_ns": _amount(host_hc) if host_hc is not None else None,
            "outside_hc_ns": _amount(_subtract(measured,hc)) if hc is not None else None,
            "hc_reference_status":"COMPLETE" if hc is not None else "MISSING_OR_PARTIAL",
            "device_execution_covered_ns": _amount(dev),
            "not_covered_by_recorded_execution_ns": _amount(uncovered),
            "coverage_pieces": [{"start_ns":a,"end_ns":b,"duration_ns":b-a,"status":label}
                                for a,b,label in sorted(pieces)]}


def analyze_rank(events, rounds, device_intervals, *, rank, clock_status, clock_evidence=None):
    """Analyze one Worker capture. No absence of events becomes zero RPC cost.

    device_intervals accepts caller-certified (start,end) tuples, or native
    classified task dictionaries. Only explicit eligible compute/DMA records
    contribute to coverage. The RPC wait outside that union remains a candidate
    interval, not verified critical-path EngineCore latency.
    """
    events = [dict(event) for event in events if "start_ns" in event and "end_ns" in event]
    numbers = [int(event["event_index"]) for event in events]
    if len(numbers) != len(set(numbers)):
        raise ValueError("Duplicate Host event identity in Worker RPC analysis")
    if any(_span(e)[1] < _span(e)[0] for e in events):
        raise ValueError("Negative Host interval in Worker RPC analysis")
    parents = _Parents(events)
    ancestry = {int(e["event_index"]): parents.ancestor_ids(e) for e in events}
    workers = _outermost([e for e in events if _is_worker(e)])
    queues = _outermost([e for e in events if _is_queue(e)])
    loops = {int(e["event_index"]) for e in events if _is_loop(e)}
    windows = _union([_span(r) for r in rounds])
    hc = (_union([_span(region) for r in rounds for region in (r.get("regions") or {}).values()])
          if rounds and all({"main_hc","draft_hc"}.issubset(r.get("regions") or {}) for r in rounds) else None)
    device = []
    for item in device_intervals:
        if isinstance(item, dict):
            if (item.get("physical_timing_eligible") is False or item.get("aggregate_eligible") is False
                    or item.get("engine_classification") not in _EXECUTION):
                continue
            device.append(_span(item))
        else:
            device.append((int(item[0]), int(item[1])))
    device = _union(device)
    aligned = clock_status == "ALIGNED_X_EVENTS"
    cover = lambda items: _coverage(items, windows, hc, device, aligned)
    queue_rows, wait_rows = [], []
    for queue in queues:
        qid, (a,b) = int(queue["event_index"]), _span(queue)
        following = [e for e in workers if _lane(e) == _lane(queue) and _span(e)[0] >= b]
        consumer = min(following,key=lambda e:(_span(e)[0],int(e["event_index"]))) if following else None
        if consumer is not None:
            # Another dequeue before the selected call could have consumed a
            # different command. Local temporal adjacency is not sufficient.
            competing = [e for e in queues if e is not queue and _lane(e)==_lane(queue)
                         and b <= _span(e)[0] < _span(consumer)[0]]
            tied = [e for e in following if _span(e)[0]==_span(consumer)[0]]
            if competing or len(tied) != 1:
                consumer = None
        loop_proof = bool(ancestry[qid] & loops)
        worker_context = loop_proof or consumer is not None
        basis = "VERIFIED_WORKER_LOOP_PARENT" if loop_proof else "WORKER_CALL_SEQUENCE" if consumer else "WORKER_CONTEXT_UNVERIFIED"
        blocking = _outermost([e for e in events if _blocking(e) and qid in ancestry[int(e["event_index"])]] )
        if _explicit_wait(queue) and worker_context:
            selected, wait_basis = [queue], "EXPLICIT_RPC_WAIT_SCOPE"
        elif worker_context and blocking:
            selected, wait_basis = blocking, "VERIFIED_NESTED_BLOCKING_CALL"
        else:
            selected, wait_basis = [], None
        qrow = {**_record(queue), **_bounds(queue), "worker_context_status":basis,
                "consumer_event_index": consumer.get("event_index") if consumer else None,
                "consumer_name": consumer.get("name") if consumer else None,
                "logical_ids": _logical(queue),
                "status": "RPC_WAIT_RECORDED" if selected else "RPC_DEQUEUE_SCOPE_ONLY" if worker_context else "RPC_CONTEXT_UNVERIFIED",
                "blocking_event_indexes":[e["event_index"] for e in selected],
                "scope": "Dequeue call wall includes delivery/copy/deserialization and must not all be called waiting."}
        queue_rows.append(qrow)
        if selected:
            spans = _union([_span(e) for e in selected])
            points=sorted({_span(e) for e in selected if _span(e)[0]==_span(e)[1]})
            for left,right in sorted(spans+points):
                contributing=[e for e in selected if (_span(e)[0] < right and left < _span(e)[1])
                              or (_span(e)==(left,right))]
                wait_rows.append({"queue_event_index":qid,"queue_name":queue.get("name"),
                    "pid":queue.get("pid"),"tid":queue.get("tid"),
                    "start_ns":left,"end_ns":right,"duration_ns":right-left,
                    "wait_intervals":[{"start_ns":left,"end_ns":right}],
                    "blocking_event_indexes":[e["event_index"] for e in contributing],
                    "blocking_events":[{**_record(e),**_bounds(e)} for e in contributing],
                    "wait_basis":wait_basis,"worker_context_status":basis,
                    "consumer_event_index":qrow["consumer_event_index"],"logical_ids":qrow["logical_ids"],
                    **cover([(left,right)]), "critical_path_status":"NOT_PROVEN_FROM_TEMPORAL_OVERLAP"})
    gaps=[]
    lanes=defaultdict(list)
    for e in workers: lanes[_lane(e)].append(e)
    for lane, calls in lanes.items():
        calls.sort(key=lambda e:(_span(e)[0],_span(e)[1],int(e["event_index"])))
        for previous, following in zip(calls,calls[1:]):
            a,b=_span(previous)[1],_span(following)[0]
            if a >= b: continue
            gaps.append({"pid":previous.get("pid"),"tid":previous.get("tid"),
                "previous_event_index":previous["event_index"],"next_event_index":following["event_index"],
                "previous_name":previous.get("name"),"next_name":following.get("name"),
                "start_ns":a,"end_ns":b,"duration_ns":b-a,**cover([(a,b)]),
                "status":"UNCLASSIFIED_WORKER_CALL_GAP","rpc_wait_confirmed":False,
                "scope":"May include bookkeeping, IPC, deserialization, scheduling or unrecorded work; not measured RPC waiting."})
    dp_rows=[]
    for scope in _outermost([e for e in events if _dp(e)]):
        sid=int(scope["event_index"])
        waits=_outermost([e for e in events if _blocking(e) and sid in ancestry[int(e["event_index"])]] )
        collective=_outermost([e for e in events if _kind(e)=="all_reduce" and sid in ancestry[int(e["event_index"])]] )
        owners=[e for e in workers if int(e["event_index"]) in ancestry[sid]]
        owner=min(owners,key=lambda e:_span(e)[1]-_span(e)[0]) if owners else None
        round_ids=[r["round_id"] for r in rounds if
                   ((r.get("host_pairing") or {}).get("functions") or {}).get("next_execute") in ancestry[sid]]
        ids=_logical(scope)
        if len(collective)==1:
            ids={**ids,**_logical(collective[0])}
        wait_spans=_union([_span(e) for e in waits])
        dp_rows.append({**_record(scope),**_bounds(scope),"logical_ids":ids,
            "owner_worker_event_index":owner.get("event_index") if owner else None,
            "owner_worker_status":"PYTHON_PARENT_CHAIN_VERIFIED" if owner else "NOT_VERIFIED",
            "local_hc_round_context":round_ids,
            "collective_entry_ns":_span(collective[0])[0] if len(collective)==1 else None,
            "collective_entry_status":"VERIFIED_ALL_REDUCE_SCOPE" if len(collective)==1 else "MISSING_OR_AMBIGUOUS_COLLECTIVE_ENTRY",
            "collective_event_index":collective[0]["event_index"] if len(collective)==1 else None,
            "wait_event_indexes":[e["event_index"] for e in waits],
            "wait_intervals":[{"start_ns":a,"end_ns":b} for a,b in wait_spans],
            "wait_wall_ns":_amount(wait_spans) if waits else None,
            "wait_status":"VERIFIED_NESTED_BLOCKING_CALL" if waits else "WAIT_NOT_RECORDED",
            "source_scope":"CPU DP coordination wall, not pure network latency and not Worker input RPC waiting."})
    rpc_union=_union([_span(i) for wait in wait_rows for i in wait["wait_intervals"]])
    coverage=cover(rpc_union) if wait_rows else {key:None for key in
        ("wall_ns","measured_wall_ns","outside_measured_window_ns","hc_covered_ns","outside_hc_ns",
         "device_execution_covered_ns","not_covered_by_recorded_execution_ns")}
    summary={"worker_call_count":len(workers),"worker_call_gap_count":len(gaps),
        "rpc_dequeue_count":len(queue_rows),"rpc_wait_count":len(wait_rows),
        "rpc_dequeue_scope_only_count":sum(q["status"]=="RPC_DEQUEUE_SCOPE_ONLY" for q in queue_rows),
        "rpc_context_unverified_count":sum(q["status"]=="RPC_CONTEXT_UNVERIFIED" for q in queue_rows),
        "rpc_wait_wall_ns":coverage["wall_ns"],
        **{key:coverage[key] for key in ("measured_wall_ns","outside_measured_window_ns","hc_covered_ns","outside_hc_ns","device_execution_covered_ns","not_covered_by_recorded_execution_ns")},
        "rpc_dequeue_wall_ns":_amount([_span(q) for q in queue_rows]) if queue_rows else None,
        "worker_call_gap_wall_ns":_amount([_span(g) for g in gaps]) if gaps else None,
        "dp_scope_count":len(dp_rows),"dp_wait_wall_ns":_amount([_span(w) for d in dp_rows for w in d["wait_intervals"]]) if any(d["wait_intervals"] for d in dp_rows) else None}
    return {"schema":"worker_rpc_rank_v1","rank":rank,"clock_status":clock_status,
        "clock_evidence":dict(clock_evidence or {}),
        "status":"RPC_WAIT_EVIDENCE" if wait_rows else "RPC_DEQUEUE_SCOPE_ONLY" if queue_rows else "NO_RPC_EVIDENCE",
        "rpc_waits":wait_rows,"rpc_dequeue_scopes":queue_rows,"worker_call_gaps":gaps,
        "worker_calls":[{**_record(e),**_bounds(e),"logical_ids":_logical(e)} for e in workers],
        "dp_scopes":dp_rows,"summary":summary,"limitations":list(_LIMITS)}


def compare_ranks(results, *, target_rank="dp4"):
    """Compare only identified collectives in an explicitly shared clock.

    Late arrival with a preceding measured RPC wait is supporting temporal
    evidence. It does not by itself prove EngineCore, IPC, or collective causal
    latency. Missing identity/clock never falls back to local HC ordinals.
    """
    results=list(results)
    identities=[r["rank"] for r in results]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate rank in Worker RPC comparison")
    groups=defaultdict(list); reasons=Counter()
    for rank in results:
        ce=rank.get("clock_evidence") or {}
        shared=ce.get("cross_rank_clock_verified") is True and bool(ce.get("clock_domain"))
        for scope in rank.get("dp_scopes",[]):
            ids=scope.get("logical_ids") or {}
            if any(not ids.get(k) for k in ("run_id","group_id","collective_id")):
                reasons["MISSING_GLOBAL_COLLECTIVE_IDENTITY"]+=1;continue
            if not shared or rank.get("clock_status")!="ALIGNED_X_EVENTS":
                reasons["CROSS_RANK_CLOCK_NOT_VERIFIED"]+=1;continue
            if scope.get("collective_entry_status")!="VERIFIED_ALL_REDUCE_SCOPE":
                reasons["COLLECTIVE_ENTRY_NOT_VERIFIED"]+=1;continue
            key=tuple(ids[k] for k in ("run_id","group_id","collective_id"))+(str(ce["clock_domain"]),)
            groups[key].append((rank,scope))
    comparisons=[]
    for key, members in sorted(groups.items()):
        ranks=[r["rank"] for r,s in members]
        if len(ranks)!=len(set(ranks)):
            reasons["DUPLICATE_COLLECTIVE_ID_WITHIN_RANK"]+=1;continue
        target=next(((r,s) for r,s in members if r["rank"]==target_rank),None)
        if target is None or len(members)<2:
            reasons["TARGET_OR_PEER_COLLECTIVE_NOT_PRESENT"]+=1;continue
        tr,ts=target
        target_offset=int((tr.get("clock_evidence") or {}).get("timestamp_to_common_offset_ns",0))
        target_wait=[(a+target_offset,b+target_offset) for a,b in
                     (_span(w) for w in ts.get("wait_intervals",[]))]
        entries=[]
        def common_entry(member):
            rank,scope=member
            return int(scope["collective_entry_ns"])+int((rank.get("clock_evidence") or {}).get("timestamp_to_common_offset_ns",0))
        for rank,scope in sorted(members,key=common_entry):
            local_arrival=int(scope["collective_entry_ns"])
            offset=int((rank.get("clock_evidence") or {}).get("timestamp_to_common_offset_ns",0))
            arrival=local_arrival+offset
            uncertainty=max(0,int((tr.get("clock_evidence") or {}).get("uncertainty_ns",0)))+max(0,int((rank.get("clock_evidence") or {}).get("uncertainty_ns",0)))
            late_inside_target_wait=any(a+uncertainty<arrival<=b-uncertainty for a,b in target_wait)
            boundary_uncertain=not late_inside_target_wait and any(a-uncertainty<arrival<=b+uncertainty for a,b in target_wait)
            rpc=[w for w in rank.get("rpc_waits",[]) if w.get("consumer_event_index") is not None
                 and w.get("consumer_event_index")==scope.get("owner_worker_event_index")]
            entries.append({"rank":rank["rank"],"collective_entry_ns":local_arrival,
                "collective_entry_local_ns":local_arrival,"collective_entry_common_ns":arrival,
                "timestamp_to_common_offset_ns":offset,
                "dp_scope_event_index":scope.get("event_index"),
                "arrival_during_target_wait":late_inside_target_wait,
                "combined_clock_uncertainty_ns":uncertainty,
                "clock_boundary_status":"UNCERTAIN" if boundary_uncertain else "SEPARATED_WITHIN_RECORDED_UNCERTAINTY",
                "preceding_rpc_wait_count":len(rpc),
                "preceding_rpc_wait_wall_ns":_amount([_span(w) for q in rpc for w in q["wait_intervals"]]) if rpc else None,
                "rpc_supply_delay_candidate":late_inside_target_wait and bool(rpc),
                "status":"TEMPORALLY_CONSISTENT_RPC_SUPPLY_DELAY" if late_inside_target_wait and rpc else "NO_VERIFIED_RPC_SUPPLY_CHAIN"})
        comparisons.append({"run_id":key[0],"group_id":key[1],"collective_id":key[2],"clock_domain":key[3],
            "target_rank":target_rank,"participating_observed_ranks":ranks,"entries":entries,
            "last_observed_arrival_rank":entries[-1]["rank"],
            "status":"CALIBRATED_LOGICAL_COLLECTIVE_TEMPORAL_COMPARISON",
            "causal_status":"NOT_PROVEN_ENGINECORE_CAUSAL_LATENCY",
            "target_wait_common_intervals":[{"start_ns":a,"end_ns":b} for a,b in target_wait],
            "scope":"Observed participants only; entry_local_ns and entry_common_ns are distinct. A missing rank or other prerequisite may be the actual gate."})
    return {"schema":"worker_rpc_cross_rank_v1","target_rank":target_rank,
        "status":"IDENTIFIED_TEMPORAL_COMPARISONS" if comparisons else "INSUFFICIENT_IDENTITY_OR_CLOCK_EVIDENCE",
        "comparisons":comparisons,"unavailable_reason_counts":dict(reasons),
        "rank_count":len(results),"target_present":target_rank in identities,
        "limitations":list(_LIMITS)}
