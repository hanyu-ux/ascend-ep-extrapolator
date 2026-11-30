"""Native engine declarations survive unchanged; names never choose an engine."""

from copy import deepcopy
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import profile_ep128 as core
import ep128_swimlane_links as links
import ep128_swimlane_trace as trace
import test_ep128_swimlane_links as source_fixture


def task_event(**updates):
    event = {"ph":"X","name":"unknown op","cat":"kernel","pid":30,"tid":7,
             "ts":"1790000000000000.017","dur":"0.023","args":{}}
    event.update(updates)
    return event


def metadata(kind,pid,tid=None,**args):
    return {"ph":"M","name":kind,"pid":pid,"tid":tid,"args":args}


def collect(records,enabled=True):
    with tempfile.TemporaryDirectory() as temporary:
        path=Path(temporary)/"trace.json"
        path.write_text(json.dumps(records),encoding="utf-8")
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        return trace.collect_host_events(core,path,0,digest,retain_device_events=enabled)


class EngineEvidenceTests(unittest.TestCase):
    def test_raw_conflicting_native_fields_and_original_spellings_are_preserved(self):
        args={"Task Type":"KERNEL","Accelerator Core":"AI_CPU","Core Type":"AI_CORE",
              "core_types":["AI_CPU","AI_CORE"],"Engine":"vector","Engine Type":"AiVec",
              "Execution Engine":"AIC","Processor Type":"AI_CPU","Kernel Type":"native",
              "Device Type":"Ascend","Tensor Content":[1234]}
        event=task_event(args=args,Engine="AI_CPU")
        saved=collect([event,metadata("process_name",30,name="Ascend Hardware")])["trace_device_events"][0]
        raw={(h["location"],h["field"]):h["value"] for h in saved["native_engine_hints"]}
        for key,value in args.items():
            if key!="Tensor Content":self.assertEqual(raw[("args",key)],value)
        self.assertEqual(raw[("event","Engine")],"AI_CPU")
        self.assertEqual(saved["core_type"],"AI_CORE")
        self.assertEqual(saved["task_type"],"KERNEL")
        self.assertNotIn("Tensor Content",json.dumps(saved))
        self.assertNotIn("engine_class",saved)

    def test_late_thread_metadata_and_all_conflicting_names_retain_original_indexes(self):
        records=[task_event(),metadata("thread_name",30,7,name="AI CPU"),
                 metadata("process_name",30,name="Ascend Hardware"),
                 metadata("thread_sort_index",30,7,sort_index=1),
                 metadata("thread_name",30,8,name="unrelated"),
                 metadata("thread_name",30,7,name="AI Core"),
                 metadata("process_labels",30,labels="device-4")]
        result=collect(records);event=result["trace_device_events"][0]
        self.assertEqual(event["thread_name"],"AI Core")
        self.assertEqual(event["thread_metadata_names"],["AI CPU","AI Core"])
        self.assertEqual(event["thread_metadata_event_indexes"],[2,4,6])
        self.assertEqual(event["process_metadata_event_indexes"],[3,7])
        self.assertEqual(event["process_metadata_names"],["Ascend Hardware"])
        raw={r["event_index"]:r for r in result["device_trace_metadata_events"]}
        self.assertEqual(raw[2]["args"],{"name":"AI CPU"})
        self.assertEqual(raw[6]["args"],{"name":"AI Core"})
        self.assertEqual(raw[4]["args"],{"sort_index":1})
        self.assertEqual(raw[5]["tid"],"8")

    def test_function_and_operator_names_never_create_native_engine_evidence(self):
        event=collect([task_event(name="AiCPU_MixedQuant_Metadata_AiCore"),
                       metadata("process_name",30,name="Ascend Hardware")])["trace_device_events"][0]
        self.assertEqual(event["native_engine_hints"],[])
        self.assertIsNone(event["core_type"])
        self.assertIsNone(event["engine"])
        self.assertEqual(event["thread_name"],"")

    def test_exact_native_process_engine_tracks_are_opt_in_evidence_not_name_substrings(self):
        for name in ("AICPU","AI CPU","AI Core","AI Vector Core"):
            with self.subTest(name=name):
                result=collect([task_event(cat=""),metadata("process_name",30,name=name)])
                event=result["trace_device_events"][0]
                self.assertTrue(event["device_process_verified"])
                self.assertEqual(event["device_classification"],"TRACE_PROCESS_METADATA")
                self.assertEqual(event["process_metadata_names"],[name])
                self.assertEqual(event["native_engine_hints"],[])
        for name in ("AI Core Freq","CPU Scheduler","Vector worker","MIX_AIC"):
            with self.subTest(name=name):
                self.assertEqual(collect([task_event(cat=""),metadata("process_name",30,name=name)])["trace_device_events"],[])

    def test_default_collector_contract_and_host_records_do_not_change(self):
        records=[task_event(name="vllm_ascend/worker/v2/model_runner.py(789): prepare_inputs",
                    cat="python_function",pid=10,args={"Python id":1}),
                 task_event(),metadata("process_name",10,name="Python"),
                 metadata("thread_name",10,7,name="CPU thread"),
                 metadata("process_name",30,name="Ascend Hardware"),metadata("thread_name",30,7,name="AI CPU")]
        legacy=collect(records,False);enabled=collect(records)
        self.assertEqual(set(legacy),{"events","sha256","process_names","counts"})
        self.assertEqual(legacy,{key:enabled[key] for key in legacy})
        self.assertNotIn("thread_name",legacy["events"][0])

    def test_metadata_and_native_hints_use_one_scan_and_keep_exact_ids_and_times(self):
        huge=9007199254740993123
        args={"Task Type":"AI_CPU","Device ID":4,"Model ID":12,"Context ID":huge,
              "Stream ID":3,"Physic Stream ID":61,"Task ID":huge+1,"Batch ID":1,"Subtask ID":0}
        records=[task_event(args=args),metadata("thread_name",30,7,name="AI CPU"),
                 metadata("process_name",30,name="Ascend Hardware")]
        with patch.object(core,"residual_iter_trace_events",wraps=core.residual_iter_trace_events) as scanner:
            result=collect(records)
        self.assertEqual(scanner.call_count,1)
        event=result["trace_device_events"][0]
        self.assertEqual((event["start_ns"],event["end_ns"]),(1790000000000000017,1790000000000000040))
        self.assertEqual((event["stream_id"],event["task_id"],event["context_id"]),("61",str(huge+1),str(huge)))
        json.dumps(result,allow_nan=False)

    def test_decimal_engine_metadata_serializes_exactly_without_arbitrary_repr(self):
        raw=task_event(args={"Core Type":["AI_CPU",Decimal("1.0000000000000000001")]})
        hints=trace._native_engine_hints(core,raw)
        self.assertEqual(hints[0]["value"],["AI_CPU","1.0000000000000000001"])
        json.dumps(hints,allow_nan=False)

    def test_csv_pmu_engine_evidence_survives_without_changing_dedup_or_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary)
            capture,rounds,hosts,path,clock=source_fixture.fixture(directory)
            task=capture["tasks"][0]
            task.pmu={"core_type":"AI_CPU","core_types":["AI_CPU","AI_CORE"],"metrics":{"ignored_counter":0.5}}
            original=deepcopy(task.pmu)
            scan=trace.collect_host_events(core,path,0,clock["sha256"],retain_device_events=True,device_trace_metadata=clock)
            result=links.export_device_task_links(core,capture,rounds,hosts,path,clock,0,directory/"out",
                                                   trace_device_events=scan["trace_device_events"])
            self.assertEqual(len(result["device_tasks"]),1)
            record=result["device_tasks"][0]
            self.assertEqual(record["pmu"],{"core_type":"AI_CPU","core_types":["AI_CPU","AI_CORE"]})
            self.assertEqual(record["task_key"],"csv:1")
            self.assertEqual(result["links"][0]["status"],"LINKED")
            self.assertEqual(task.pmu,original)
            self.assertEqual(result["trace_device_observations"][0]["native_engine_hints"][0]["value"],"AI_CORE")

    def test_trace_only_catalog_keeps_native_hints_and_metadata_source_references(self):
        scan=collect([task_event(args={"Core Type":"AI_CPU"}),metadata("thread_name",30,7,name="AI CPU"),
                      metadata("process_name",30,name="Ascend Hardware")])
        catalog,_,observations,_,_=links._catalog({"tasks":[]},scan["trace_device_events"])
        self.assertEqual(len(catalog),1)
        task=catalog[0]
        for key in links._TRACE_ENGINE_FIELDS:self.assertEqual(task[key],observations[0][key])
        self.assertEqual(task["task_key"],"trace:1")
        self.assertIsNone(task["csv_row_index"])
        self.assertEqual(task["thread_metadata_event_indexes"],[2])
        task["native_engine_hints"][0]["value"]="mutated"
        self.assertEqual(observations[0]["native_engine_hints"][0]["value"],"AI_CPU")

    def test_csv_native_fields_keep_raw_conflicts_and_are_independent_of_task_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            capture,*_=source_fixture.fixture(Path(temporary))
            hints=[{"location":"csv","field":"Accelerator Core","normalized_field":"acceleratorcore","value":"AI_CPU"},
                   {"location":"csv","field":"Task Type","normalized_field":"tasktype","value":"KERNEL"}]
            capture["tasks"][0].pmu={"core_type":"AI_CPU","native_engine_hints":hints}
            catalog,*_=links._catalog(capture)
            self.assertEqual(catalog[0]["pmu"]["native_engine_hints"],hints)
            self.assertEqual(catalog[0]["task_type"],"AI_CORE")
            catalog[0]["pmu"]["native_engine_hints"][0]["value"]="mutated"
            self.assertEqual(hints[0]["value"],"AI_CPU")

    def test_counter_free_csv_preserves_accelerator_core_beside_generic_task_type(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/"kernel.csv"
            path.write_text("Name,Start Time(us),Duration(us),Task Type,Accelerator Core\n"
                            "misleading_AIC_name,1.001,0.023,KERNEL,AI_CPU\n",encoding="utf-8")
            capture=core.read_capture(path,"dp4")
            catalog,*_=links._catalog(capture)
            task=catalog[0]
            self.assertEqual(task["task_type"],"KERNEL")
            self.assertEqual(task["pmu"]["core_type"],"AI_CPU")
            hints={h["field"]:h["value"] for h in task["pmu"]["native_engine_hints"]}
            self.assertEqual(hints,{"Task Type":"KERNEL","Accelerator Core":"AI_CPU"})


if __name__=="__main__":
    unittest.main()
