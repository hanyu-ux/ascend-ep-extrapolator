"""Native engine evidence is separate from Host ownership and busy-time claims."""

from copy import deepcopy
import json
import unittest

import ep128_device_engines as engines


def task(index, kind=None, start=0, end=100, **values):
    return {"task_key": "csv:" + str(index), "csv_row_index": index, "row_index": index,
            "source_kind": "KERNEL_CSV", "device_id": "4", "stream_id": "1", "task_id": str(index),
            "name": "unlisted", "start_ns": str(start), "end_ns": str(end), "task_type": kind, **values}


def payload(tasks, **extra):
    links = {"device_tasks": tasks, "clock_alignment_status": "ALIGNED_X_EVENTS",
             "task_round_bindings": [{"round_id": "hc-17", "task_key": t["task_key"],
                 "relation": "DEVICE_CYCLE_OVERLAP", "overlap_start_ns": t["start_ns"], "overlap_end_ns": t["end_ns"]}
                 for t in tasks], **extra}
    return {"case": "bs16-s15", "rank": "dp4", "status": "READY",
            "rounds": [{"round_id": "hc-17", "start_ns": "0", "end_ns": "100"}], "device_task_links": links}


class DeviceEngineTests(unittest.TestCase):
    def test_exact_native_types_cover_all_supported_classes(self):
        kinds = {"AI_CPU": "AICPU", "AI_CORE": "AICORE", "AI_VECTOR_CORE": "AIVECTOR",
                 "MIX_AIC": "MIXED_AICORE", "MIX_AIV": "MIXED_AICORE", "HCCL": "COMMUNICATION",
                 "MEMCPY_ASYNC": "DMA", "EVENT_RECORD": "CONTROL", "new future marker": "UNKNOWN"}
        case = payload([task(i, kind) for i, kind in enumerate(kinds)])
        result = engines.build_engine_summary(case)
        self.assertEqual([item["engine_classification"] for item in result["tasks"]], list(kinds.values()))
        self.assertEqual(len(result["tasks"]), len(kinds))
        json.dumps(result, allow_nan=False)

    def test_operator_function_category_names_never_identify_an_engine(self):
        result = engines.build_engine_summary(payload([task(1, name="hcom_allReduce_AicpuKernel",
            op_type="AI_CPU", category="aicpu", function="metadata_builder", task_type=None)]))
        self.assertEqual(result["tasks"][0]["engine_classification"], "UNKNOWN")
        self.assertEqual(result["tasks"][0]["duration_ns"], "100")

    def test_native_SQE_types_are_recognized_only_in_explicit_type_fields(self):
        values = ["SDMA_SQE", "UBDMA", "PCIE_DMA_SQE", "EVENT", "NOTIFY WAIT",
                  "NOTIFY RECORD_SQE", "EVENT WAIT_SQE", "CONDITION_SQE"]
        items = [task(i, value) for i, value in enumerate(values)]
        items.append(task(99, name="SDMA_SQE"))
        result = engines.build_engine_summary(payload(items))
        self.assertEqual([item["engine_classification"] for item in result["tasks"]],
                         ["DMA"] * 3 + ["CONTROL"] * 5 + ["UNKNOWN"])

    def test_CSV_original_hints_survive_generic_task_type_and_conflict(self):
        raw = [{"location": "csv", "field": "Task Type", "value": "KERNEL"},
               {"location": "csv", "field": "Accelerator Core", "value": "AI_CPU"}]
        case = payload([task(1, "KERNEL", pmu={"native_engine_hints": raw}),
                        task(2, "AI_CORE", pmu={"native_engine_hints": raw})])
        a, b = engines.build_engine_summary(case)["tasks"]
        self.assertEqual(a["engine_classification"], "AICPU")
        self.assertEqual(b["engine_classification"], "CONFLICT")
        evidence = next(item for item in a["engine_evidence"] if item["field"] == "Accelerator Core")
        self.assertEqual(evidence["raw_value"], "AI_CPU")
        self.assertEqual(evidence["source"], "CATALOG_TASK.pmu.native_engine_hints.csv")

    def test_verified_track_metadata_keeps_all_conflicting_names_and_refs(self):
        observation = {"trace_event_index": 12, "represented_by_task_key": "csv:1",
            "device_process_verified": True, "pid": "30", "tid": "7",
            "process_metadata_names": ["Ascend Hardware"], "process_metadata_event_indexes": [1],
            "thread_metadata_names": ["AI_CPU", "AI_CORE"], "thread_metadata_event_indexes": [2, 3]}
        item = engines.build_engine_summary(payload([task(1)], trace_device_observations=[observation]))["tasks"][0]
        self.assertEqual(item["engine_classification"], "CONFLICT")
        self.assertEqual(item["physical_engine_candidates"], ["AICORE", "AICPU"])
        self.assertTrue(all(entry["metadata_event_indexes"] == [2, 3]
                            for entry in item["engine_evidence"] if entry["field"] == "thread_name"))
        observation["device_process_verified"] = False
        item = engines.build_engine_summary(payload([task(1)], trace_device_observations=[observation]))["tasks"][0]
        self.assertEqual(item["engine_classification"], "UNKNOWN")

    def test_ambiguous_trace_match_retains_raw_candidates_without_applying_engine(self):
        observation = {"trace_event_index": 12, "task_type": "AI_CPU", "candidate_task_keys": ["csv:1", "csv:2"],
                       "catalog_match_status": "AMBIGUOUS_CSV_MATCH"}
        result = engines.build_engine_summary(payload([task(1), task(2)], trace_device_observations=[observation]))
        self.assertTrue(all(item["engine_classification"] == "UNKNOWN" for item in result["tasks"]))
        self.assertEqual(result["tasks"][0]["ambiguous_trace_observations"][0]["candidate_task_keys"], ["csv:1", "csv:2"])

    def test_communication_activity_does_not_claim_a_physical_core(self):
        result = engines.build_engine_summary(payload([task(1, "COMMUNICATION"),
            task(2, "HCCL", accelerator_core="AI_CPU")]))
        a, b = result["tasks"]
        self.assertEqual((a["engine_classification"], a["physical_engine_classification"], a["activity_class"]),
                         ("COMMUNICATION", "UNKNOWN", "COMMUNICATION"))
        self.assertEqual((b["engine_classification"], b["physical_engine_classification"], b["activity_class"]),
                         ("AICPU", "AICPU", "COMMUNICATION"))
        self.assertEqual(len(result["communication_envelope_groups"]), 1)
        self.assertEqual(result["groups"][0]["task_keys"], ["csv:2"])

    def test_communication_view_duplicate_never_enters_physical_engine_group(self):
        items = [task(1, "AI_CORE", end=50), task(2, "AI_CORE", end=50, source_kind="TRACE_ONLY", record_scope="COMMUNICATION_VIEW")]
        result = engines.build_engine_summary(payload(items))
        self.assertEqual(len(result["tasks"]), 2)
        self.assertEqual(result["groups"][0]["interval_union_ns"], "50")
        self.assertEqual(result["groups"][0]["task_keys"], ["csv:1"])
        self.assertFalse(result["communication_envelope_groups"][0]["physical_timing_eligible"])
        self.assertEqual(result["physical_task_counts"], {"AICORE": 1})

    def test_Communication_M_record_identifies_view_without_claiming_physical_device_process(self):
        item = task(1, "NOTIFY WAIT", source_kind="TRACE_ONLY")
        observation = {"trace_event_index": 12, "represented_by_task_key": item["task_key"],
            "device_process_verified": False, "process_name": "Communication",
            "process_metadata_names": ["Communication"], "process_metadata_event_indexes": [2],
            "thread_metadata_names": ["AI_CPU"], "thread_metadata_event_indexes": [3]}
        result = engines.build_engine_summary(payload([item], trace_device_observations=[observation]))
        self.assertEqual(result["tasks"][0]["record_scope"], "COMMUNICATION_VIEW")
        self.assertEqual(result["tasks"][0]["physical_engine_classification"], "UNKNOWN")
        self.assertEqual(result["groups"], [])
        self.assertEqual(len(result["communication_envelope_groups"]), 1)
        self.assertEqual(result["physical_task_counts"], {})

    def test_trace_lane_identity_prefers_verified_hardware_and_retains_all_views(self):
        observations = [{"trace_event_index": 12, "represented_by_task_key": "csv:1", "pid": 30, "tid": 7,
                         "device_process_verified": True, "process_name": "Ascend Hardware"},
                        {"trace_event_index": 13, "represented_by_task_key": "csv:1", "pid": 31, "tid": 53,
                         "device_process_verified": True, "process_name": "Communication"}]
        item = engines.build_engine_summary(payload([task(1, "AI_CPU")], trace_device_observations=observations))["tasks"][0]
        self.assertEqual(item["trace_pid"], "30")
        self.assertEqual(item["trace_tid"], "7")
        self.assertEqual({lane["trace_event_index"] for lane in item["trace_lanes"]}, {12, 13})

    def test_explicit_core_values_on_two_axes_do_not_infer_activity_or_PMU_busy(self):
        case = payload([task(1, "MIX_AIC", pmu={"metrics": {"aic_mac_ratio": 1}}),
                        task(2, pmu={"metrics": {"aic_mac_ratio": 1}})])
        result = engines.build_engine_summary(case)
        self.assertEqual(result["tasks"][0]["activity_class"], "UNKNOWN")
        self.assertEqual(result["tasks"][1]["engine_classification"], "UNKNOWN")
        self.assertEqual(result["physical_task_counts"], {"MIXED_AICORE": 1})

    def test_stream_sums_union_and_span_are_distinct_and_duplicate_bindings_do_not_inflate(self):
        case = payload([task(1, "AI_CPU", 0, 70), task(2, "AI_CPU", 50, 100, stream_id="2"),
                        task(3, "AI_CPU", 30, 30)])
        case["device_task_links"]["task_round_bindings"].append(deepcopy(case["device_task_links"]["task_round_bindings"][0]))
        group, = engines.build_engine_summary(case)["groups"]
        self.assertEqual(group["task_duration_sum_ns"], "120")
        self.assertEqual(group["interval_union_ns"], "100")
        self.assertEqual(group["span_ns"], "100")
        self.assertEqual(group["overlapping_task_time_ns"], "20")
        self.assertEqual(group["task_count"], 3)
        self.assertEqual(group["zero_duration_task_count"], 1)

    def test_recorded_gaps_are_not_treated_as_engine_activity(self):
        group, = engines.build_engine_summary(payload([task(1, "AI_CORE", 0, 10), task(2, "AI_CORE", 90, 100)]))["groups"]
        self.assertEqual(group["task_duration_sum_ns"], "20")
        self.assertEqual(group["interval_union_ns"], "20")
        self.assertEqual(group["span_ns"], "100")
        self.assertEqual(group["recorded_gap_inside_span_ns"], "80")

    def test_unknown_devices_are_not_combined_on_one_physical_axis(self):
        result = engines.build_engine_summary(payload([task(1, "AI_CPU", device_id=None), task(2, "AI_CPU", device_id=None)]))
        self.assertEqual(len(result["groups"]), 2)
        self.assertTrue(all(item["device_id"] is None for item in result["groups"]))
        self.assertEqual(result["physical_task_counts"], {})

    def test_conflicting_explicit_device_ids_preserve_evidence_but_disable_physical_ledger(self):
        observation = {"trace_event_index": 12, "represented_by_task_key": "csv:1", "device_id": "5"}
        result = engines.build_engine_summary(payload([task(1, "AI_CPU")], trace_device_observations=[observation]))
        item, = result["tasks"]
        self.assertEqual(item["device_id_candidates"], ["4", "5"])
        self.assertIsNone(item["resolved_device_id"])
        self.assertFalse(item["physical_timing_eligible"])

    def test_full_epoch_identity_and_cross_cycle_original_span_are_exact(self):
        epoch = 1790000000000000000
        case = payload([task(1, "AI_CPU", epoch-10, epoch+200, device_id="9007199254740993123")])
        case["rounds"][0].update(start_ns=str(epoch), end_ns=str(epoch+100))
        before = deepcopy(case)
        result = engines.build_engine_summary(case)
        self.assertEqual(case, before)
        self.assertEqual(result["tasks"][0]["start_ns"], str(epoch-10))
        self.assertEqual(result["tasks"][0]["duration_ns"], "210")
        self.assertEqual(result["groups"][0]["interval_union_ns"], "100")
        self.assertEqual(result["groups"][0]["device_id"], "9007199254740993123")

    def test_unknown_marker_without_duration_does_not_become_zero(self):
        result = engines.build_engine_summary(payload([task(1, end=None)]))
        self.assertEqual(result["tasks"][0]["engine_classification"], "UNKNOWN")
        self.assertIsNone(result["tasks"][0]["duration_ns"])
        self.assertEqual(result["groups"], [])
        self.assertTrue(result["diagnostics"])

    def test_point_at_next_cycle_boundary_is_not_counted_in_previous_half_open_cycle(self):
        result = engines.build_engine_summary(payload([task(1, "EVENT_RECORD", 100, 100)]))
        self.assertEqual(result["tasks"][0]["duration_ns"], "0")
        self.assertEqual(result["groups"], [])

    def test_delayed_source_owner_is_retained_without_becoming_cycle_activity(self):
        delayed = task(1, "AI_CPU", 200, 300)
        case = payload([delayed], task_round_bindings=[{"round_id": "hc-17", "task_key": delayed["task_key"],
            "relation": "EXPLICIT_SOURCE_OWNER", "runtime_submission_confirmed": True, "host_event_index": 7}],
            links=[{"task_key": delayed["task_key"], "status": "LINKED", "host_associations": [
                {"host_event_index": 7, "runtime_submission_confirmed": True, "relation": "EXPLICIT_PYTHON_PARENT_ID"}]}])
        result = engines.build_engine_summary(case)
        self.assertEqual(result["tasks"][0]["duration_ns"], "100")
        self.assertEqual(result["groups"], [])
        self.assertTrue(result["host_scope_relations"][0]["runtime_submission_confirmed"])
        self.assertTrue(result["host_source_evidence"][0]["host_associations"][0]["runtime_submission_confirmed"])

    def test_clock_failed_CSV_classification_remains_available_but_Host_proof_does_not(self):
        case = payload([task(1, "AI_CPU")], clock_alignment_status="CLOCK_MISMATCH", links=[{
            "task_key": "csv:1", "host_associations": [{"runtime_submission_confirmed": True}]}])
        result = engines.build_engine_summary(case)
        self.assertEqual(result["tasks"][0]["engine_classification"], "AICPU")
        self.assertEqual(result["groups"][0]["interval_union_ns"], "100")
        self.assertEqual(result["host_source_evidence"], [])
        self.assertEqual(result["host_evidence_status"], "UNAVAILABLE")

    def test_enrichment_keeps_all_original_catalog_and_does_not_mutate(self):
        case = payload([task(1, "MIX_AIC", custom={"raw": [1, 2, 3]})])
        before = deepcopy(case)
        enriched = engines.enrich_device_engines(case["device_task_links"])
        self.assertEqual(case, before)
        self.assertEqual(enriched["device_tasks"][0]["custom"], {"raw": [1, 2, 3]})
        self.assertEqual(enriched["device_tasks"][0]["engine_classification"], "MIXED_AICORE")
        self.assertEqual(len(enriched["device_tasks"]), 1)


if __name__ == "__main__":
    unittest.main()
