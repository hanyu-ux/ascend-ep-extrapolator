import unittest

from ep128_worker_rpc_analysis import analyze_rank, compare_ranks


def event(index, kind, start, end, parent=None, **extras):
    return {"event_index":index,"kind":kind,"name":kind,"pid":"10","tid":"11",
            "start_ns":start,"end_ns":end,"python_id":str(index),
            "python_parent_id":str(parent) if parent is not None else None,**extras}


def fixture(*, peer=False, logical=False):
    ids={"run_id":"run-1","group_id":"dp-world","collective_id":"coord-27"} if logical else {}
    qend=90 if peer else 60
    dpstart=99 if peer else 80
    centry=100 if peer else 82
    events=[event(1,"worker_loop",0,150),event(2,"rpc_dequeue",10,qend,1),
        event(3,"cpu_wait",20,qend-10,2,name="<built-in method poll of object>"),
        event(4,"worker_execute",qend,130,1),event(5,"dp_sync",dpstart,120,4,logical_ids=ids),
        event(6,"all_reduce",centry,118,5),event(7,"cpu_wait",centry+3,117,6)]
    rounds=[{"round_id":"hc-26","start_ns":0,"end_ns":150,"regions":{
        "main_hc":{"start_ns":0,"end_ns":30},"draft_hc":{"start_ns":40,"end_ns":60}},
        "host_pairing":{"functions":{"next_execute":4}}}]
    return events,rounds,[(0,25),(40,45),(60,100)]


def analyze(events=None, rounds=None, device=None, **kwargs):
    defaults=fixture()
    return analyze_rank(events if events is not None else defaults[0],
        rounds if rounds is not None else defaults[1],device if device is not None else defaults[2],
        **{"rank":"dp4","clock_status":"ALIGNED_X_EVENTS",**kwargs})


class WorkerRpcAnalysisTests(unittest.TestCase):
    def test_nested_poll_is_rpc_but_dp_wait_is_not_and_partitions_close(self):
        result=analyze()
        self.assertEqual(result["status"],"RPC_WAIT_EVIDENCE")
        self.assertEqual(result["summary"]["rpc_wait_count"],1)
        w,=result["rpc_waits"]
        self.assertEqual(w["blocking_event_indexes"],[3])
        self.assertEqual((w["start_ns"],w["end_ns"],w["duration_ns"]),(20,50,30))
        self.assertEqual(w["hc_covered_ns"],20)
        self.assertEqual(w["outside_hc_ns"],10)
        self.assertEqual(w["device_execution_covered_ns"],10)
        self.assertEqual(w["not_covered_by_recorded_execution_ns"],20)
        self.assertEqual(sum(p["duration_ns"] for p in w["coverage_pieces"]),30)
        self.assertEqual(result["dp_scopes"][0]["wait_event_indexes"],[7])
        self.assertEqual(result["dp_scopes"][0]["owner_worker_event_index"],4)
        self.assertEqual(result["dp_scopes"][0]["local_hc_round_context"],["hc-26"])

    def test_dequeue_wall_without_recorded_blocking_child_is_not_rpc_wait(self):
        events,rounds,device=fixture()
        result=analyze([e for e in events if e["event_index"]!=3],rounds,device)
        self.assertEqual(result["status"],"RPC_DEQUEUE_SCOPE_ONLY")
        self.assertEqual(result["rpc_waits"],[])
        self.assertEqual(result["summary"]["rpc_dequeue_wall_ns"],50)
        self.assertIsNone(result["summary"]["rpc_wait_wall_ns"])
        self.assertIsNone(result["summary"]["not_covered_by_recorded_execution_ns"])

    def test_generic_wait_cann_dequeue_and_output_wait_do_not_become_rpc(self):
        events=[event(1,"worker_loop",0,150),event(2,"cpu_wait",20,70,1),
                event(3,"rpc_dequeue",21,60,1,name="Dequeue@Device"),
                event(4,"rpc_wait",22,59,1,name="rpc.output.wait"),
                event(5,"worker_execute",80,100,1)]
        result=analyze(events)
        self.assertEqual(result["status"],"NO_RPC_EVIDENCE")
        self.assertEqual(result["rpc_waits"],[])
        self.assertIsNone(result["summary"]["rpc_wait_wall_ns"])

    def test_verified_prefix_can_link_wait_to_queue_when_root_was_not_recorded(self):
        events=[event(2,"rpc_dequeue",10,60,999),
            event(3,"cpu_wait",20,50,888,parent_chain_status="MISSING_PARENT",
                  verified_ancestor_event_indexes=[888,2]),event(4,"worker_execute",60,100,999)]
        result=analyze(events)
        w,=result["rpc_waits"]
        self.assertEqual(w["wait_basis"],"VERIFIED_NESTED_BLOCKING_CALL")
        self.assertEqual(w["worker_context_status"],"WORKER_CALL_SEQUENCE")

    def test_time_containment_and_mismatching_thread_do_not_establish_parent_proof(self):
        events=[event(1,"worker_loop",0,150),event(2,"rpc_dequeue",10,60,1),
                event(3,"cpu_wait",20,50,None),event(4,"worker_execute",60,100,1)]
        self.assertEqual(analyze(events)["rpc_waits"],[])
        events[2].update(parent_chain_status="PYTHON_PARENT_CHAIN_VERIFIED",ancestor_event_indexes=[2],tid="another")
        self.assertEqual(analyze(events)["rpc_waits"],[])

    def test_explicit_rpc_wait_requires_worker_context_and_keeps_original_endpoints(self):
        events=[event(1,"worker_loop",-50,200),event(2,"rpc_wait",-10,20,1)]
        result=analyze(events)
        w,=result["rpc_waits"]
        self.assertEqual((w["start_ns"],w["end_ns"]),(-10,20))
        self.assertEqual(w["wall_ns"],30)
        self.assertEqual(w["measured_wall_ns"],20)
        self.assertEqual(w["outside_measured_window_ns"],10)
        self.assertEqual(sum(p["duration_ns"] for p in w["coverage_pieces"]),30)
        self.assertEqual(analyze([event(2,"rpc_wait",-10,20,None)])["rpc_waits"],[])

    def test_unaligned_clock_keeps_wait_wall_but_coverage_is_unavailable(self):
        result=analyze(clock_status="CLOCK_MISMATCH")
        self.assertEqual(result["summary"]["rpc_wait_wall_ns"],30)
        self.assertIsNone(result["summary"]["hc_covered_ns"])
        self.assertIsNone(result["summary"]["not_covered_by_recorded_execution_ns"])
        self.assertEqual(result["rpc_waits"][0]["coverage_status"],"CLOCK_UNALIGNED")

    def test_disjoint_polls_keep_holes_and_zero_duration_wait_is_retained(self):
        events=[event(1,"worker_loop",0,150),event(2,"rpc_dequeue",10,60,1),
                event(3,"cpu_wait",20,30,2),event(4,"cpu_wait",40,50,2),
                event(5,"worker_execute",60,120,1),event(6,"rpc_wait",130,130,1)]
        result=analyze(events)
        self.assertEqual([(w["start_ns"],w["end_ns"],w["duration_ns"]) for w in result["rpc_waits"]],
                         [(20,30,10),(40,50,10),(130,130,0)])
        self.assertEqual(result["summary"]["rpc_wait_wall_ns"],20)
        self.assertEqual(result["summary"]["rpc_wait_count"],3)

    def test_missing_hc_regions_does_not_report_all_wait_as_uncovered_hc(self):
        result=analyze(rounds=[{"round_id":"hc-26","start_ns":0,"end_ns":150}])
        self.assertIsNone(result["summary"]["hc_covered_ns"])
        self.assertIsNone(result["summary"]["outside_hc_ns"])
        self.assertEqual(result["summary"]["device_execution_covered_ns"],10)

    def test_device_control_unknown_and_unverified_trace_do_not_cover_wait(self):
        tasks=[{"start_ns":20,"end_ns":50,"engine_classification":"UNKNOWN"},
               {"start_ns":20,"end_ns":50,"engine_classification":"CONTROL"},
               {"start_ns":20,"end_ns":50,"engine_classification":"AICPU","physical_timing_eligible":False},
               {"start_ns":20,"end_ns":25,"engine_classification":"AIVECTOR","physical_timing_eligible":True}]
        result=analyze(device=tasks)
        self.assertEqual(result["summary"]["device_execution_covered_ns"],5)
        self.assertEqual(result["summary"]["not_covered_by_recorded_execution_ns"],25)

    def test_device_stream_dependency_or_gpu_sync_inside_queue_is_not_rpc_receive_wait(self):
        events,rounds,device=fixture()
        events=[e for e in events if e["event_index"]!=3]
        events.extend([event(8,"stream_dependency",20,50,2,name="Stream::wait"),
                       event(9,"cpu_sync",20,50,2,name="<built-in method synchronize of object>")])
        result=analyze(events,rounds,device)
        self.assertEqual(result["rpc_waits"],[])
        self.assertEqual(result["summary"]["rpc_dequeue_scope_only_count"],1)

    def test_worker_wrapper_owner_preserves_inner_runner_round_context(self):
        events,rounds,device=fixture()
        events.append(event(8,"worker_execute",61,125,4))
        next(e for e in events if e["event_index"]==5)["python_parent_id"]="8"
        rounds[0]["host_pairing"]["functions"]["next_execute"]=8
        result=analyze(events,rounds,device)
        scope,=result["dp_scopes"]
        self.assertEqual(scope["owner_worker_event_index"],4)
        self.assertEqual(scope["local_hc_round_context"],["hc-26"])

    def test_outermost_worker_call_gaps_are_not_named_rpc_wait(self):
        events=[event(1,"worker_sample",0,50),event(2,"worker_execute",10,25,1),
                event(3,"worker_execute",70,100)]
        result=analyze(events)
        gap,=result["worker_call_gaps"]
        self.assertEqual((gap["start_ns"],gap["end_ns"]),(50,70))
        self.assertFalse(gap["rpc_wait_confirmed"])
        self.assertEqual(result["summary"]["worker_call_count"],2)
        self.assertIsNone(result["summary"]["rpc_wait_wall_ns"])

    def test_ambiguous_or_competing_queue_does_not_prove_next_call_consumer(self):
        events=[event(1,"rpc_wait",0,20),event(2,"rpc_wait",21,30),event(3,"worker_execute",35,50)]
        result=analyze(events)
        self.assertEqual(result["rpc_dequeue_scopes"][0]["status"],"RPC_CONTEXT_UNVERIFIED")
        self.assertEqual(result["rpc_dequeue_scopes"][1]["consumer_event_index"],3)

    def test_no_cross_rank_pairing_from_local_hc_ordinal_or_native_batch_id(self):
        a=analyze(rank="dp4");b=analyze(rank="dp5")
        for r in (a,b):
            r["dp_scopes"][0]["logical_ids"]={"batchid":"0","round_id":"hc-26"}
        result=compare_ranks([a,b])
        self.assertEqual(result["comparisons"],[])
        self.assertEqual(result["unavailable_reason_counts"]["MISSING_GLOBAL_COLLECTIVE_IDENTITY"],2)

    def test_logical_collective_requires_independent_cross_rank_clock_verification(self):
        e,r,d=fixture(logical=True)
        a=analyze(e,r,d,rank="dp4")
        e,r,d=fixture(peer=True,logical=True)
        b=analyze(e,r,d,rank="dp5")
        result=compare_ranks([a,b])
        self.assertEqual(result["comparisons"],[])
        self.assertEqual(result["unavailable_reason_counts"]["CROSS_RANK_CLOCK_NOT_VERIFIED"],2)

    def test_identified_calibrated_late_peer_is_candidate_not_enginecore_causal_claim(self):
        clock={"cross_rank_clock_verified":True,"clock_domain":"ptp-verified-1","uncertainty_ns":1}
        e,r,d=fixture(logical=True)
        a=analyze(e,r,d,rank="dp4",clock_evidence=clock)
        e,r,d=fixture(peer=True,logical=True)
        b=analyze(e,r,d,rank="dp5",clock_evidence=clock)
        result=compare_ranks([a,b]);comparison,=result["comparisons"]
        self.assertEqual(comparison["last_observed_arrival_rank"],"dp5")
        peer=comparison["entries"][-1]
        self.assertTrue(peer["rpc_supply_delay_candidate"])
        self.assertEqual(comparison["causal_status"],"NOT_PROVEN_ENGINECORE_CAUSAL_LATENCY")
        self.assertEqual(peer["combined_clock_uncertainty_ns"],2)

    def test_clock_uncertainty_prevents_boundary_arrival_claim(self):
        clock={"cross_rank_clock_verified":True,"clock_domain":"ptp-verified-1","uncertainty_ns":10}
        e,r,d=fixture(logical=True);a=analyze(e,r,d,rank="dp4",clock_evidence=clock)
        e,r,d=fixture(peer=True,logical=True);b=analyze(e,r,d,rank="dp5",clock_evidence=clock)
        peer=compare_ranks([a,b])["comparisons"][0]["entries"][-1]
        self.assertFalse(peer["rpc_supply_delay_candidate"])
        self.assertEqual(peer["clock_boundary_status"],"UNCERTAIN")

    def test_explicit_common_clock_offset_transforms_entries_and_target_wait(self):
        clock={"cross_rank_clock_verified":True,"clock_domain":"calibrated-domain","uncertainty_ns":0,
               "timestamp_to_common_offset_ns":1000}
        e,r,d=fixture(logical=True);a=analyze(e,r,d,rank="dp4",clock_evidence=clock)
        e,r,d=fixture(peer=True,logical=True)
        shift=1000000000
        for item in e:
            item["start_ns"]+=shift;item["end_ns"]+=shift
        for item in r:
            item["start_ns"]+=shift;item["end_ns"]+=shift
            for region in item["regions"].values():
                region["start_ns"]+=shift;region["end_ns"]+=shift
        d=[(a+shift,b+shift) for a,b in d]
        peerclock={**clock,"timestamp_to_common_offset_ns":1000-shift}
        b=analyze(e,r,d,rank="dp5",clock_evidence=peerclock)
        comparison,=compare_ranks([a,b])["comparisons"]
        peer=comparison["entries"][-1]
        self.assertEqual(peer["collective_entry_local_ns"],100+shift)
        self.assertEqual(peer["collective_entry_common_ns"],1100)
        self.assertEqual(comparison["target_wait_common_intervals"],[{"start_ns":1085,"end_ns":1117}])
        self.assertTrue(peer["rpc_supply_delay_candidate"])

    def test_invalid_duplicate_negative_and_duplicate_ranks_fail(self):
        e,r,d=fixture()
        with self.assertRaises(ValueError):analyze(e+[e[0]],r,d)
        with self.assertRaises(ValueError):analyze([event(1,"rpc_wait",20,10)])
        with self.assertRaises(ValueError):compare_ranks([analyze(),analyze()])


if __name__=="__main__":
    unittest.main()
