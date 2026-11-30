"""The fast engine CLI reuses saved proof and scans each existing trace once."""

from copy import deepcopy
import csv
from decimal import Decimal
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import profile_ep128 as core
import ep128_swimlane_links as links
import test_ep128_swimlane_links as base


ROOT=Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools/u_device_engine_probe.py"
spec=importlib.util.spec_from_file_location("device_engine_probe_tests",TOOL)
probe=importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
EPOCH=base.EPOCH


def fixture(directory,name="bs2-s7",bs=2,s=7,shift=0,*,extra_round=False,late_task=False):
    directory.mkdir(parents=True,exist_ok=True)
    _,_,hosts,trace,clock=base.fixture(directory)
    records=json.loads(trace.read_text(encoding="utf-8"))
    tasks=[("Kernel",210000+shift,210050+shift,"KERNEL","AI_CPU",1,"1"),
           ("other metadata",210025+shift,210090+shift,"AI_CPU","AI_CPU",2,"2"),
           ("conflicting native types",210100+shift,210120+shift,"AI_CORE","AI_CPU",3,"3"),
           ("native cube",210130+shift,210160+shift,"AI_CORE","AI_CORE",4,"4")]
    original=next(event for event in records if event.get("cat")=="kernel")
    records.remove(original)
    for op,start,end,tasktype,accelerator,index,stream in tasks:
        records.append(base.xevent(op,start,end,900,int(stream),"kernel",{
            "Task Type":accelerator if tasktype=="KERNEL" else tasktype,"Physic Stream Id":stream,
            "Task Id":str(index),"Model Id":"12","Device Id":"4","Context Id":"7",
            "Batch Id":"8","Subtask Id":"0","connection_id":base.CONNECTION}))
    records.append(base.xevent("copy only in trace",210140+shift,210180+shift,900,8,"kernel",{
        "Task Type":"SDMA_SQE","Physic Stream Id":"8","Task Id":"88","Model Id":"12","Device Id":"4"}))
    if late_task:
        records.append(base.xevent("late copy outside selected round",500000,500050,900,9,"kernel",{
            "Task Type":"SDMA_SQE","Physic Stream Id":"9","Task Id":"89","Model Id":"12","Device Id":"4"}))
    trace.write_text(json.dumps(records),encoding="utf-8")
    clock["sha256"]=hashlib.sha256(trace.read_bytes()).hexdigest()
    kernel=directory/"kernel.csv"
    fields=("Name","Type","Start Time(us)","Duration(us)","Task Type","Accelerator Core", "Device ID",
            "Model ID","Stream ID","Task ID","Context ID","Batch ID","Subtask ID")
    with kernel.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fields);writer.writeheader()
        for op,start,end,tasktype,accelerator,index,lane in tasks:
            writer.writerow({"Name":op,"Type":op,"Start Time(us)":str(Decimal(EPOCH+start)/1000),
                "Duration(us)":str(Decimal(end-start)/1000),"Task Type":tasktype,"Accelerator Core":accelerator,
                "Device ID":"4","Model ID":"12","Stream ID":lane,"Task ID":index,
                "Context ID":"7","Batch ID":"8","Subtask ID":"0"})
    capture=core.read_capture(kernel,"dp4")
    rounds=[{"round_id":"hc-26","start_ns":str(EPOCH+100000),"end_ns":str(EPOCH+400000),
             "origin_ns":str(EPOCH+100000),"duration_ns":300000,"u_ns":100000,"stage_status":"MATCHED",
             "regions":{"main_hc":{"start_ns":str(EPOCH+100000),"end_ns":str(EPOCH+200000)},
                        "draft_hc":{"start_ns":str(EPOCH+300000),"end_ns":str(EPOCH+400000)}},
             "u_windows":[{"window_key":"main_to_draft","start_ns":str(EPOCH+200000),
                 "end_ns":str(EPOCH+300000),"stages":[{"stage_number":14,"stage_key":"metadata",
                     "start_ns":str(EPOCH+200000),"end_ns":str(EPOCH+300000),"status":"MATCHED",
                     "start_anchor":{"row_index":1,"name":"Kernel"},"end_anchor":{}}]}],
             "host_pairing":{"functions":{"state_attn":hosts[0]["event_index"]}},
             "host_lanes":{"state_attn":{"start_ns":str(EPOCH),"end_ns":str(EPOCH+90000)}}}]
    if extra_round:
        rounds.append({"round_id":"hc-27","start_ns":str(EPOCH+400000),"end_ns":str(EPOCH+600000),
                       "origin_ns":str(EPOCH+400000),"duration_ns":200000,"u_ns":200000,
                       "regions":{},"u_windows":[],"stage_status":"MATCHED"})
    old=links.export_device_task_links(core,capture,rounds,hosts,trace,clock,0,directory/"original-proof")
    old.pop("anchor_links")
    previous={"case":name,"rank":"dp4","bs":bs,"S":s,"status":"READY","kernel_path":str(kernel),
              "kernel_sha256":capture["sha256"],"trace_path":str(trace),"trace":clock,"rounds":rounds,
              "host_events":hosts,"device_task_links":old,"suggested_round_id":"hc-26"}
    saved=directory/"saved-case.json";saved.write_text(json.dumps(previous),encoding="utf-8")
    config=json.loads((ROOT/"profile_ep128_cases.example.json").read_text(encoding="utf-8"))
    config["defaults"]["with_stack"]=True
    item={"name":name,"bs":bs,"num_speculative_tokens":s,"acceptance":0.65,
          "inputs":[{"rank":"dp4","path":str(kernel),"trace_path":str(trace)}]}
    config["cases"]=[item]
    reference={"path":str(saved),"single_case":True,"inline":None}
    return item,config,previous,reference,kernel,trace,capture


def analyze(values,**kwargs):
    item,config,_,reference,kernel,_,_=values
    return probe.analyze_case(item,config,kernel.parent,"dp4",reference,progress=lambda _:None,**kwargs)


def cli(*args):
    return subprocess.run([sys.executable,"-B","-S",str(TOOL),*map(str,args)],cwd=ROOT,capture_output=True,
                          text=True,encoding="utf-8",errors="replace",timeout=60)


class DeviceEngineProbeTests(unittest.TestCase):
    def test_reuses_source_proof_with_one_trace_scan_and_no_clock_or_source_resolver(self):
        with tempfile.TemporaryDirectory() as temporary:
            values=fixture(Path(temporary))
            originals={p:p.read_bytes() for p in (values[4],values[5],Path(values[3]["path"]))}
            with patch.object(core,"residual_trace_scan",side_effect=AssertionError("no clock rescan")), \
                 patch.object(core,"residual_host_rows",side_effect=AssertionError("no source rescan")), \
                 patch.object(core,"residual_iter_trace_events",wraps=core.residual_iter_trace_events) as scanner, \
                 patch.object(core,"read_capture",wraps=core.read_capture) as capture_reader:
                result=analyze(values)
            self.assertEqual(result["status"],"READY",result.get("error"))
            self.assertEqual(result["trace_passes"],1)
            self.assertEqual(len(result["host_scan"]["device_trace_metadata_events"]),3)
            self.assertEqual((scanner.call_count,capture_reader.call_count),(1,1))
            fresh=result["device_task_links"]
            self.assertEqual(fresh["source_reuse"]["compatible_saved_tasks"],4)
            self.assertEqual(fresh["links"],values[2]["device_task_links"]["links"])
            self.assertEqual(len(fresh["device_tasks"]),5)
            new=next(t for t in fresh["device_tasks"] if t["source_kind"]=="TRACE_ONLY")
            self.assertFalse(any(link["task_key"]==new["task_key"] for link in fresh["links"]))
            self.assertFalse(any(edge["task_key"]==new["task_key"] for edge in fresh["task_edges"]))
            for path,content in originals.items():self.assertEqual(path.read_bytes(),content)

    def test_counter_free_csv_engine_types_conflicts_and_exact_union_are_exported(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);result=analyze(fixture(directory))
            self.assertEqual(result["status"],"READY",result.get("error"))
            tasks={task["task_key"]:task for task in result["device_engines"]["tasks"]}
            self.assertEqual(tasks["csv:1"]["engine_classification"],"AICPU")
            self.assertEqual(tasks["csv:3"]["engine_classification"],"CONFLICT")
            self.assertEqual(tasks["csv:4"]["engine_classification"],"AICORE")
            paths=probe.write_tables([result],directory,"dp4")
            def rows(path):
                with path.open(encoding="utf-8-sig",newline="") as stream:return list(csv.DictReader(stream))
            table={row["task_key"]:row for row in rows(paths[0])}
            self.assertEqual(table["csv:1"]["start_ns"],str(EPOCH+210000))
            self.assertEqual(table["csv:1"]["end_ns"],str(EPOCH+210050))
            aicpu=next(row for row in rows(paths[1]) if row["engine_classification"]=="AICPU")
            self.assertEqual((aicpu["interval_union_ns"],aicpu["task_duration_sum_ns"]),("90","115"))
            self.assertAlmostEqual(float(aicpu["recorded_task_union_ms"]),0.00009,places=12)
            phases=rows(paths[2]);self.assertTrue(any(row["phase"]=="U14" and row["engine_classification"]=="AICPU" for row in phases))
            statuses=rows(paths[3]);self.assertEqual(statuses[0]["physical_AICPU_tasks"],"2")
            self.assertEqual(len(paths),5)
            self.assertEqual(paths[-1].name,"u_device_engines_dp4_communication_envelopes.csv")

    def test_bad_saved_hashes_never_expose_host_or_reuse_source_proof(self):
        for key in ("kernel_sha256","trace_sha256"):
            with self.subTest(key=key),tempfile.TemporaryDirectory() as temporary:
                values=list(fixture(Path(temporary)))
                previous=deepcopy(values[2])
                if key=="kernel_sha256":previous[key]="0"*64
                else:previous["trace"]["sha256"]="0"*64
                values[3]={"path":values[3]["path"],"single_case":False,"inline":previous}
                with patch.object(core,"residual_iter_trace_events",wraps=core.residual_iter_trace_events) as scanner:
                    result=analyze(values)
                self.assertEqual(result["status"],"ERROR")
                self.assertIn("SHA256",result["error"])
                self.assertNotIn("host_events",result)
                self.assertFalse((result.get("device_task_links") or {}).get("links"))
                self.assertTrue(all("host_pairing" not in row and "host_lanes" not in row for row in result["rounds"]))
                self.assertEqual((result.get("trace") or {}).get("status"),"REJECTED_REUSE")
                self.assertEqual(scanner.call_count,int(key=="trace_sha256"))

    def test_failed_saved_clock_keeps_device_csv_without_any_host_coordinates_or_trace_scan(self):
        with tempfile.TemporaryDirectory() as temporary:
            values=list(fixture(Path(temporary)));previous=deepcopy(values[2])
            previous["trace"]["status"]="CLOCK_MISMATCH"
            values[3]={"path":values[3]["path"],"single_case":False,"inline":previous}
            with patch.object(core,"residual_iter_trace_events",side_effect=AssertionError("untrusted clock must not scan")):
                result=analyze(values)
            self.assertEqual(result["status"],"CSV_ONLY_CLOCK_UNALIGNED")
            self.assertEqual(result["trace_passes"],0)
            self.assertNotIn("host_events",result)
            self.assertNotIn("host_pairing",result["rounds"][0])
            self.assertNotIn("host_lanes",result["rounds"][0])
            fresh=result["device_task_links"]
            self.assertEqual(len(fresh["device_tasks"]),4)
            self.assertFalse(fresh["source_events"] or fresh["links"] or fresh["task_edges"])

    def test_case_rank_and_bs_s_identity_are_isolated_before_input_reads(self):
        for key,value in (("case","different"),("rank","dp5"),("bs",16),("S",15)):
            with self.subTest(key=key),tempfile.TemporaryDirectory() as temporary:
                values=list(fixture(Path(temporary)));previous={**values[2],key:value}
                values[3]={"path":values[3]["path"],"single_case":False,"inline":previous}
                with patch.object(core,"read_capture",side_effect=AssertionError("identity check first")):
                    result=analyze(values)
                self.assertEqual(result["status"],"ERROR")
                self.assertIn("differs",result["error"])

    def test_source_reuse_requires_native_identity_not_only_matching_task_key(self):
        with tempfile.TemporaryDirectory() as temporary:
            values=fixture(Path(temporary));previous=values[2]
            fresh=links.export_device_catalog(values[6],previous["rounds"])
            fresh.update(trace_sha256=previous["trace"]["sha256"],clock_alignment_status="ALIGNED_X_EVENTS")
            fresh["device_tasks"][0]["task_id"]="incompatible"
            probe.reuse_sources(previous,fresh,{"hc-26"})
            self.assertEqual(fresh["source_reuse"]["compatible_saved_tasks"],3)
            self.assertFalse(any(link["task_key"]=="csv:1" for link in fresh["links"]))
            self.assertFalse(any(edge["task_key"]=="csv:1" for edge in fresh["task_edges"]))

    def test_reuse_sources_never_borrows_unverified_saved_clock_or_source_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            values=fixture(Path(temporary))
            for mutate in ("source_hash","source_clock","case_status"):
                with self.subTest(mutate=mutate):
                    previous=deepcopy(values[2])
                    if mutate=="source_hash":previous["device_task_links"]["trace_sha256"]="0"*64
                    elif mutate=="source_clock":previous["device_task_links"]["clock_alignment_status"]="CLOCK_MISMATCH"
                    else:previous["status"]="ERROR"
                    fresh=links.export_device_catalog(values[6],previous["rounds"])
                    fresh.update(trace_sha256=values[2]["trace"]["sha256"],clock_alignment_status="ALIGNED_X_EVENTS")
                    probe.reuse_sources(previous,fresh,{"hc-26"})
                    self.assertEqual(fresh["source_reuse"]["status"],"UNAVAILABLE_UNVERIFIED_SAVED_PROOF")
                    self.assertFalse(fresh["links"] or fresh["task_edges"] or fresh["source_events"])

    def test_saved_error_case_never_copies_host_or_source_proof_into_engine_refresh(self):
        with tempfile.TemporaryDirectory() as temporary:
            values=list(fixture(Path(temporary)))
            previous={**values[2],"status":"ERROR","error":"original source diagnostic failed"}
            values[3]={"path":values[3]["path"],"single_case":False,"inline":previous}
            result=analyze(values)
            self.assertEqual(result["status"],"READY",result.get("error"))
            self.assertFalse(result.get("host_events"))
            self.assertTrue(all("host_pairing" not in row and "host_lanes" not in row for row in result["rounds"]))
            fresh=result["device_task_links"]
            self.assertEqual(fresh["source_reuse"]["status"],"UNAVAILABLE_UNVERIFIED_SAVED_PROOF")
            self.assertFalse(fresh["links"] or fresh["task_edges"] or fresh["source_events"])

    def test_round_selection_filters_ledger_membership_without_pruning_late_task_catalog(self):
        with tempfile.TemporaryDirectory() as temporary:
            values=fixture(Path(temporary),extra_round=True,late_task=True)
            result=analyze(values,round_ids=["hc-26"])
            self.assertEqual(result["status"],"READY",result.get("error"))
            self.assertEqual((result["saved_round_count"],result["selected_round_count"]),(2,1))
            self.assertEqual([row["round_id"] for row in result["rounds"]],["hc-26"])
            tasks=result["device_task_links"]["device_tasks"]
            self.assertEqual(len(tasks),6)
            late=next(task for task in tasks if task["name"]=="late copy outside selected round")
            self.assertEqual((int(late["start_ns"]),int(late["end_ns"])),(EPOCH+500000,EPOCH+500050))
            self.assertTrue(any(task["task_key"]==late["task_key"] for task in result["device_engines"]["tasks"]))
            self.assertFalse(any(binding["task_key"]==late["task_key"] for binding in result["device_task_links"]["task_round_bindings"]))
            self.assertEqual({row["round_id"] for row in result["device_engines"]["groups"]},{"hc-26"})
            self.assertFalse(any(late["task_key"] in row["task_keys"] for row in result["device_engines"]["groups"]))
            directory=Path(temporary)
            manifest=directory/"cases.json";manifest.write_text(json.dumps(values[1]),encoding="utf-8")
            out=directory/"selected-round"
            completed=cli(manifest,"--from-swimlane-dir",values[3]["path"],"--round","hc-26",
                          "--expected-cases",1,"--workers",1,"--out",out)
            self.assertEqual(completed.returncode,0,completed.stdout+completed.stderr)
            summary=json.loads((out/"u_device_engines_dp4_summary.json").read_bytes())
            saved=json.loads((out/summary["cases"][0]["case_file"]).read_bytes())
            self.assertEqual([row["round_id"] for row in saved["rounds"]],["hc-26"])
            self.assertEqual(len(saved["device_task_links"]["device_tasks"]),6)
            self.assertTrue(any(task["name"]=="late copy outside selected round" for task in saved["device_engines"]["tasks"]))

    def test_saved_index_prefers_completed_checkpoints_and_rejects_escaping_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);values=fixture(directory/"input")
            saved=directory/"saved";saved.mkdir()
            (saved/"case-1.json").write_text(json.dumps(values[2]),encoding="utf-8")
            aggregate=saved/"u_swimlane_dp4.json";aggregate.write_text("not JSON",encoding="utf-8")
            progress=saved/"u_swimlane_dp4_progress.json"
            progress.write_text(json.dumps({"checkpoint_files":["case-1.json"]}),encoding="utf-8")
            found,paths=probe.saved_cases(saved,"dp4")
            self.assertEqual(set(found),{"bs2-s7"});self.assertEqual(paths,[saved/"case-1.json"])
            progress.write_text(json.dumps({"checkpoint_files":["../outside.json"]}),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"escapes"):probe.saved_cases(saved,"dp4")

    def test_cli_help_invalid_manifest_and_input_overwrite_guard(self):
        result=cli("--help");self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn("--from-swimlane-dir",result.stdout)
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);values=fixture(directory/"input")
            invalid=directory/"trace_view.json";invalid.write_text("{\"traceEvents\":[]}",encoding="utf-8")
            result=cli(invalid,"--from-swimlane-dir",values[3]["path"],"--out",directory/"invalid-out")
            self.assertEqual(result.returncode,2);self.assertIn("schema_version=2",result.stderr)
            self.assertFalse((directory/"invalid-out").exists())
            manifest=directory/"cases.json";manifest.write_text(json.dumps(values[1]),encoding="utf-8")
            protected=directory/"u_device_engines_dp4_summary.json"
            protected.write_text(json.dumps(values[2]),encoding="utf-8");original=protected.read_bytes()
            result=cli(manifest,"--from-swimlane-dir",protected,"--out",directory)
            self.assertEqual(result.returncode,2,result.stdout+result.stderr)
            self.assertIn("overwrite",result.stderr)
            self.assertEqual(protected.read_bytes(),original)

    def test_spawn_and_serial_exports_are_equal_and_keep_cases_separate(self):
        with tempfile.TemporaryDirectory(prefix="engine spawn cases ") as temporary:
            directory=Path(temporary)
            first=fixture(directory/"input-1");second=fixture(directory/"input-2","bs4-s15",4,15,10000)
            config=deepcopy(first[1]);config["cases"]=[first[0],second[0]]
            manifest=directory/"cases.json";manifest.write_text(json.dumps(config),encoding="utf-8-sig")
            saved=directory/"saved";saved.mkdir()
            for index,values in enumerate((first,second),1):
                (saved/f"case-{index}.json").write_text(json.dumps(values[2]),encoding="utf-8")
            (saved/"u_swimlane_dp4_progress.json").write_text(json.dumps({"checkpoint_files":["case-1.json","case-2.json"]}),encoding="utf-8")
            outputs=[]
            for workers in (1,2):
                out=directory/f"out-{workers}"
                result=cli(manifest,"--from-swimlane-dir",saved,"--rank","dp4","--expected-cases",2,"--workers",workers,"--out",out)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                summary=json.loads((out/"u_device_engines_dp4_summary.json").read_bytes())
                self.assertEqual(summary["completed_cases"],2)
                self.assertEqual([(e["case"],e["bs"],e["S"]) for e in summary["cases"]],[("bs2-s7",2,7),("bs4-s15",4,15)])
                outputs.append(out)
            for suffix in ("tasks","rounds","phases","status","communication_envelopes"):
                self.assertEqual((outputs[0]/f"u_device_engines_dp4_{suffix}.csv").read_bytes(),
                                 (outputs[1]/f"u_device_engines_dp4_{suffix}.csv").read_bytes())

    def test_twelve_case_windows_spawn_keeps_every_case_and_isolates_one_failed_clock(self):
        with tempfile.TemporaryDirectory(prefix="12 engine cases ") as temporary:
            directory=Path(temporary);saved=directory/"saved";saved.mkdir()
            combinations=[(bs,s) for bs in (2,4,8,16) for s in (7,9,15)]
            values=[fixture(directory/f"input-{i}",f"bs{bs}-s{s}",bs,s,i*10000)
                    for i,(bs,s) in enumerate(combinations)]
            config=deepcopy(values[0][1]);config["cases"]=[entry[0] for entry in values]
            manifest=directory/"cases.json";manifest.write_text(json.dumps(config),encoding="utf-8-sig")
            checkpoints=[]
            for i,entry in enumerate(values,1):
                name=f"case-{i}.json";checkpoints.append(name)
                (saved/name).write_text(json.dumps(entry[2]),encoding="utf-8")
            (saved/"u_swimlane_dp4_progress.json").write_text(json.dumps({"checkpoint_files":checkpoints}),encoding="utf-8")
            expected=[(f"bs{bs}-s{s}","dp4",bs,s) for bs,s in combinations]
            for failed in (None,5):
                if failed is not None:
                    record=deepcopy(values[failed][2]);record["trace"]["status"]="CLOCK_MISMATCH"
                    (saved/checkpoints[failed]).write_text(json.dumps(record),encoding="utf-8")
                out=directory/("all-ready" if failed is None else "one-clock-failure")
                completed=cli(manifest,"--from-swimlane-dir",saved,"--rank","dp4","--expected-cases",12,
                              "--workers",4,"--out",out)
                self.assertEqual(completed.returncode,int(failed is not None),completed.stdout+completed.stderr)
                summary=json.loads((out/"u_device_engines_dp4_summary.json").read_bytes())
                self.assertEqual(summary["completed_cases"],12)
                self.assertEqual(summary["execution"]["workers"],4)
                self.assertEqual([(e["case"],e["rank"],e["bs"],e["S"]) for e in summary["cases"]],expected)
                expected_statuses=["CSV_ONLY_CLOCK_UNALIGNED" if i==failed else "READY" for i in range(12)]
                self.assertEqual([entry["status"] for entry in summary["cases"]],expected_statuses)
                for i,entry in enumerate(summary["cases"]):
                    case=json.loads((out/entry["case_file"]).read_bytes())
                    self.assertEqual((case["case"],case["rank"],case["bs"],case["S"]),expected[i])
                    self.assertEqual(len(case["device_task_links"]["device_tasks"]),4 if i==failed else 5)
                    if i==failed:
                        self.assertFalse(case.get("host_events"))
                        self.assertFalse(case["device_task_links"]["links"])
                with (out/"u_device_engines_dp4_status.csv").open(encoding="utf-8-sig",newline="") as stream:
                    status=list(csv.DictReader(stream))
                self.assertEqual([row["case"] for row in status],[row[0] for row in expected])
                self.assertTrue(all(row["rank"]=="dp4" and row["physical_AICPU_tasks"]=="2" for row in status))

    def test_phase_export_omits_empty_combinations_but_keeps_zero_duration_task_records(self):
        tasks=[{"task_key":"csv:1","csv_row_index":1,"row_index":1,"source_kind":"KERNEL_CSV",
                "device_id":"4","stream_id":"1","task_id":"1","name":"native metadata",
                "task_type":"AI_CPU","start_ns":str(EPOCH+1450),"end_ns":str(EPOCH+1470)},
               {"task_key":"csv:2","csv_row_index":2,"row_index":2,"source_kind":"KERNEL_CSV",
                "device_id":"4","stream_id":"2","task_id":"2","name":"zero marker",
                "task_type":"EVENT_RECORD","start_ns":str(EPOCH+1550),"end_ns":str(EPOCH+1550)}]
        case={"case":"bs2-s7","rank":"dp4","bs":2,"S":7,"status":"READY",
              "rounds":[{"round_id":"hc-26","start_ns":str(EPOCH+1000),"end_ns":str(EPOCH+2000),
                "regions":{"main_hc":{"start_ns":str(EPOCH+1000),"end_ns":str(EPOCH+1200)},
                           "draft_hc":{"start_ns":str(EPOCH+1800),"end_ns":str(EPOCH+2000)}},
                "u_windows":[{"stages":[{"stage_number":13,"start_ns":str(EPOCH+1400),"end_ns":str(EPOCH+1500)},
                                          {"stage_number":14,"start_ns":str(EPOCH+1500),"end_ns":str(EPOCH+1600)}]}]}],
              "device_task_links":{"clock_alignment_status":"ALIGNED_X_EVENTS","device_tasks":tasks,
                "task_round_bindings":[{"round_id":"hc-26","task_key":task["task_key"],"relation":"DEVICE_CYCLE_OVERLAP",
                    "overlap_start_ns":task["start_ns"],"overlap_end_ns":task["end_ns"]} for task in tasks]}}
        case["device_engines"]=probe.build_engine_summary(case)
        rows=list(probe.phases(case))
        self.assertEqual([(row["engine_classification"],row["phase"]) for row in rows],[("AICPU","U13")])
        self.assertTrue(all(row["observed_tasks"]>0 and row["recorded_task_union_ms"]>0 for row in rows))
        class SinglePassCases:
            iterations=0
            def __iter__(self):
                self.iterations+=1
                if self.iterations!=1:
                    raise AssertionError("Large per-case JSON must not be deserialized once per CSV table")
                yield case
        entries=SinglePassCases()
        with tempfile.TemporaryDirectory() as temporary:
            paths=probe.write_tables(entries,Path(temporary),"dp4")
            self.assertEqual(entries.iterations,1)
            with paths[0].open(encoding="utf-8-sig",newline="") as stream:
                exported=list(csv.DictReader(stream))
            self.assertEqual(len(exported),2)
            zero=next(task for task in exported if task["task_key"]=="csv:2")
            self.assertEqual((zero["start_ns"],zero["end_ns"],zero["duration_ns"]),(str(EPOCH+1550),str(EPOCH+1550),"0"))
            with paths[2].open(encoding="utf-8-sig",newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))),1)


if __name__=="__main__":
    unittest.main()
