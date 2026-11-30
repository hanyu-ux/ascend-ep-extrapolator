"""Direct-capture mode reads existing fixed-rank inputs, never old checkpoints."""

import builtins
from copy import deepcopy
import csv
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import profile_ep128 as core
import test_ep128_next_main_overlap as native


ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT/"tools/u_device_engine_probe.py"
SPEC = importlib.util.spec_from_file_location("device_capture_probe_tests", TOOL)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def fixture(directory, *, bs=2, steps=7, rank="dp4", trace=True):
    directory.mkdir(parents=True, exist_ok=True)
    kernel = Path(native.FixedRankCLITests().native_capture(directory, bs, steps, with_trace=trace))
    with kernel.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = list(reader.fieldnames), list(reader)
    fields += [key for key in ("Task Type", "Accelerator Core") if key not in fields]
    for row in rows:
        row.update({"Task Type": "AI_CORE", "Accelerator Core": "AI_CORE"})
    cpu = next(row for row in rows if row["Name"] == "SparseAttnSharedkvMetadata")
    cpu.update({"Task Type": "KERNEL", "Accelerator Core": "AI_CPU"})
    mixed = next(row for row in rows if row["Name"] == "GroupedMatmulGateUp")
    mixed.update({"Task Type": "MIX_AIC", "Accelerator Core": "MIX_AIC"})
    with kernel.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    trace_path = directory/"trace_view.json"
    if trace:
        events = json.loads(trace_path.read_text(encoding="utf-8"))
        offset = 423
        start = int(Decimal(cpu["Start Time(us)"])*1000)
        duration = int(Decimal(cpu["Duration(us)"])*1000)
        events.append({"ph": "X", "name": cpu["Name"], "cat": "kernel", "pid": 900, "tid": int(cpu["Stream ID"]),
            "ts": str(Decimal(start-offset)/1000), "dur": str(Decimal(duration)/1000),
            "args": {"Task Type": "AI_CPU", "Physic Stream Id": cpu["Stream ID"], "Task Id": cpu["Task ID"],
                     "Model Id": cpu["Model ID"], "Device Id": "0"}})
        # An unlisted explicit AICPU task before the first HC cycle must survive
        # in the catalog, although it contributes to no selected-round ledger.
        events.append({"ph": "X", "name": "UnknownMicroControllerTask", "cat": "kernel", "pid": 900, "tid": 60,
            "ts": str(Decimal(native.fixtures.EPOCH_NS-1000-offset)/1000), "dur": "0.2",
            "args": {"Task Type": "AI_CPU", "Physic Stream Id": "60", "Task Id": "777777",
                     "Model Id": "47", "Device Id": "0"}})
        trace_path.write_text(json.dumps(events), encoding="utf-8")
    config = json.loads((ROOT/"profile_ep128_cases.example.json").read_text(encoding="utf-8"))
    config["defaults"]["with_stack"] = True
    item = {"name": "bs" + str(bs) + "-s" + str(steps), "bs": bs, "num_speculative_tokens": steps,
            "synthetic_acceptance_length": 4.4,
            "inputs": [{"rank": rank, "path": str(kernel), "trace_path": str(trace_path)}]}
    config["cases"] = [item]
    manifest = directory/"cases.json"
    manifest.write_text(json.dumps(config), encoding="utf-8")
    return item, config, manifest, kernel, trace_path


def analyze(values, **kwargs):
    from ep128_device_engine_capture import analyze_capture_case
    item, config, manifest, _, _ = values
    return analyze_capture_case(item, config, manifest.parent, "dp4", progress=lambda _: None, **kwargs)


def cli(manifest, *args):
    return subprocess.run([sys.executable, "-X", "utf8", "-B", "-S", str(TOOL), str(manifest),
                           "--from-captures", "--rank", "dp4", "--workers", "1", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)


class DeviceEngineCaptureTests(unittest.TestCase):
    def test_failed_old_case_missing_BS_S_stops_from_status_before_any_checkpoint_JSON(self):
        with tempfile.TemporaryDirectory() as temporary:
            saved = Path(temporary)
            status = saved/"u_swimlane_dp4_status.csv"
            status.write_text("case,rank,bs,S,status,error\n"
                              "bs2-s7,dp4,,,ERROR,original HC parsing failed\n"
                              "bs4-s15,dp4,4,15,READY,\n", encoding="utf-8-sig")
            # This is a path placeholder, not a 13 GiB test fixture. The small
            # status rejection must precede even reading the progress manifest.
            (saved/"u_swimlane_dp4_progress.json").write_text(json.dumps({"checkpoint_files": [
                "case-000001.json", "case-000004-13GiB.json"]}), encoding="utf-8")
            with patch.object(probe, "iter_case_index", side_effect=AssertionError("No checkpoint scan")) as indexer, \
                 patch.object(probe, "read_json", side_effect=AssertionError("No progress/cache JSON read")) as reader, \
                 patch.object(probe, "load_case", side_effect=AssertionError("No checkpoint load")):
                with self.assertRaises(ValueError) as failure:
                    probe.saved_cases(saved, "dp4", names={"bs2-s7"})
            self.assertIn("--from-captures", str(failure.exception))
            self.assertIn("bs2-s7", str(failure.exception))
            self.assertIn("dp4", str(failure.exception))
            self.assertIn("original HC parsing failed", str(failure.exception))
            self.assertEqual((indexer.call_count, reader.call_count), (0, 0))

    def test_clock_failed_saved_case_with_complete_BS_S_is_not_rejected_by_missing_identity_guard(self):
        with tempfile.TemporaryDirectory() as temporary:
            saved = Path(temporary)
            checkpoint = saved/"case-000001.json"
            original = {"case": "bs2-s7", "rank": "dp4", "bs": 2, "S": 7, "status": "ERROR",
                        "trace": {"status": "CLOCK_MISMATCH"}, "rounds": []}
            checkpoint.write_text(json.dumps(original), encoding="utf-8")
            (saved/"u_swimlane_dp4_status.csv").write_text(
                "case,rank,bs,S,status,error\nbs2-s7,dp4,2,7,ERROR,CLOCK_MISMATCH\n", encoding="utf-8-sig")
            (saved/"u_swimlane_dp4_progress.json").write_text(
                json.dumps({"checkpoint_files": [checkpoint.name]}), encoding="utf-8")
            with patch.object(probe, "iter_case_index", wraps=probe.iter_case_index) as indexer:
                found, _ = probe.saved_cases(saved, "dp4", names={"bs2-s7"})
            self.assertEqual(indexer.call_count, 1)
            self.assertEqual(probe.load_case(found["bs2-s7"]), original)

    def test_direct_mode_never_reads_saved_case_or_runs_source_resolver_or_accelerator(self):
        with tempfile.TemporaryDirectory() as temporary:
            values = fixture(Path(temporary))
            before = {path: path.read_bytes() for path in values[2:]}
            original_import = builtins.__import__
            def offline_import(name, *args, **kwargs):
                if name.split(".")[0] in {"torch", "torch_npu", "vllm", "vllm_ascend", "ais_bench"}:
                    raise AssertionError("No accelerator/model/benchmark imports during offline analysis")
                return original_import(name, *args, **kwargs)
            with patch.object(probe, "saved_cases", side_effect=AssertionError("No old index")), \
                 patch.object(probe, "load_case", side_effect=AssertionError("No old checkpoint")), \
                 patch.object(probe, "read_json", side_effect=AssertionError("No old JSON")), \
                 patch.object(core, "residual_host_rows", side_effect=AssertionError("No source resolver")), \
                 patch.object(core, "read_capture", wraps=core.read_capture) as csv_reader, \
                 patch.object(core, "residual_trace_scan", wraps=core.residual_trace_scan) as clock_reader, \
                 patch.object(core, "residual_iter_trace_events", wraps=core.residual_iter_trace_events) as trace_reader, \
                 patch.object(subprocess, "Popen", side_effect=AssertionError("No new sampling")), \
                 patch.object(builtins, "__import__", side_effect=offline_import):
                result = analyze(values, expected_bs=2, expected_s=7)
            self.assertEqual(result["status"], "READY", result.get("error"))
            self.assertEqual(result["capture_mode"], "DIRECT_CAPTURE")
            self.assertEqual(result["actual_bs_status"], "NOT_EXPORTED")
            self.assertEqual(result["declaration_validation"]["status"], "EXPECTED_DECLARATION_MATCHED")
            self.assertEqual(result["declaration_validation"]["declared_bs"], 2)
            self.assertEqual(result["declaration_validation"]["declared_s"], 7)
            self.assertEqual((csv_reader.call_count, clock_reader.call_count, trace_reader.call_count), (1, 1, 2))
            self.assertEqual(result["trace_passes"], 2)
            fresh = result["device_task_links"]
            self.assertFalse(fresh["links"] or fresh["task_edges"] or fresh["source_events"])
            self.assertEqual(fresh["source_reuse"]["status"], "DIRECT_CAPTURE_NOT_REQUESTED")
            self.assertEqual(fresh["source_reuse"]["reused_links"], 0)
            self.assertFalse(result["device_engines"]["host_source_evidence"])
            self.assertTrue(result["rounds"])
            for path, raw in before.items():
                self.assertEqual(path.read_bytes(), raw)

    def test_expected_manifest_BS_and_S_mismatch_is_rejected_before_any_capture_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            values = fixture(Path(temporary))
            for expected in ({"expected_bs": 16, "expected_s": 7}, {"expected_bs": 2, "expected_s": 15}):
                with self.subTest(expected=expected), \
                     patch.object(core, "read_capture", side_effect=AssertionError("Validate config before CSV")) as reader, \
                     patch.object(core, "residual_trace_scan", side_effect=AssertionError("Validate config before trace")):
                    result = analyze(values, **expected)
                self.assertEqual(result["status"], "ERROR")
                self.assertEqual(reader.call_count, 0)
                self.assertIn("expected", result["error"].lower())
                self.assertTrue("16" in result["error"] or "15" in result["error"])

    def test_catalog_includes_all_csv_records_and_trace_only_tasks_outside_HC(self):
        with tempfile.TemporaryDirectory() as temporary:
            values = fixture(Path(temporary))
            result = analyze(values, expected_bs=2, expected_s=7)
            self.assertEqual(result["status"], "READY", result.get("error"))
            original = core.read_capture(values[3], "dp4")
            tasks = result["device_task_links"]["device_tasks"]
            self.assertEqual(sum(task["source_kind"] == "KERNEL_CSV" for task in tasks), len(original["tasks"]))
            extra = next(task for task in result["device_engines"]["tasks"] if task["name"] == "UnknownMicroControllerTask")
            self.assertEqual(extra["engine_classification"], "AICPU")
            self.assertEqual(extra["source_kind"], "TRACE_ONLY")
            self.assertFalse(any(binding["task_key"] == extra["task_key"] for binding in
                                 result["device_task_links"]["task_round_bindings"]))
            self.assertGreater(result["device_engines"]["classification_counts"].get("AICPU", 0), 0)
            self.assertEqual(result["device_engines"]["physical_task_counts"].get("MIXED_AICORE"), 1)

    def test_missing_fixed_rank_does_not_select_another_rank_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            values = fixture(Path(temporary), rank="dp5")
            with patch.object(core, "read_capture", side_effect=AssertionError("No rank borrowing")) as reader:
                result = analyze(values, expected_bs=2, expected_s=7)
            self.assertEqual(result["status"], "ERROR")
            self.assertEqual(reader.call_count, 0)
            self.assertIn("dp4", result["error"])

    def test_explicit_wrong_rank_path_is_rejected_before_CSV_even_if_manifest_label_matches(self):
        with tempfile.TemporaryDirectory() as temporary:
            values = fixture(Path(temporary)/"dp5", rank="dp4")
            with patch.object(core, "read_capture", side_effect=AssertionError("No rank-path borrowing")) as reader:
                result = analyze(values, expected_bs=2, expected_s=7)
            self.assertEqual(result["status"], "ERROR")
            self.assertEqual(reader.call_count, 0)
            self.assertIn("dp5", result["error"])
            self.assertIn("dp4", result["error"])

    def test_explicit_trace_DP_marker_cannot_be_reinterpreted_as_requested_rank(self):
        with tempfile.TemporaryDirectory() as temporary:
            values = fixture(Path(temporary))
            records = json.loads(values[4].read_text(encoding="utf-8"))
            records[0]["args"]["DP Rank"] = "5"
            values[4].write_text(json.dumps(records), encoding="utf-8")
            result = analyze(values, expected_bs=2, expected_s=7)
            self.assertEqual(result["status"], "ERROR")
            self.assertIn("dp5", result["error"])
            self.assertFalse(result.get("host_events"))
            self.assertTrue(all(task["source_kind"] == "KERNEL_CSV" for task in result["device_task_links"]["device_tasks"]))

    def test_clock_failure_keeps_complete_csv_axis_without_Host_or_trace_device_claims(self):
        with tempfile.TemporaryDirectory() as temporary:
            values = fixture(Path(temporary))
            fake = ({"status": "CLOCK_MISMATCH", "clock_offset_ns": None}, None)
            with patch.object(core, "residual_trace_scan", return_value=fake):
                result = analyze(values, expected_bs=2, expected_s=7)
            self.assertEqual(result["status"], "CSV_ONLY_CLOCK_UNALIGNED", result.get("error"))
            tasks = result["device_task_links"]["device_tasks"]
            self.assertTrue(tasks)
            self.assertTrue(all(task["source_kind"] == "KERNEL_CSV" for task in tasks))
            self.assertFalse(result.get("host_events"))
            self.assertFalse(result["device_task_links"]["links"])
            self.assertFalse(any("host_pairing" in row or "host_lanes" in row for row in result["rounds"]))

    def test_half_verified_clock_never_adds_trace_catalog_or_Host_ownership(self):
        import ep128_device_engine_capture as direct

        with tempfile.TemporaryDirectory() as temporary:
            values = fixture(Path(temporary))
            for clock, offset in (({"status": "ALIGNED_X_EVENTS"}, None),
                                  ({"status": "CLOCK_MISMATCH", "clock_offset_ns": 423}, 423)):
                with self.subTest(clock=clock), patch.object(core, "residual_trace_scan", return_value=(clock, offset)), \
                     patch.object(direct, "collect_host_events", side_effect=AssertionError("No unverified clock scan")) as collector:
                    result = analyze(values, expected_bs=2, expected_s=7)
                self.assertEqual(result["status"], "CSV_ONLY_CLOCK_UNALIGNED", result.get("error"))
                self.assertEqual(collector.call_count, 0)
                self.assertFalse(result.get("host_events"))
                self.assertTrue(all(task["source_kind"] == "KERNEL_CSV" for task in result["device_task_links"]["device_tasks"]))

    def test_unknown_round_selector_cannot_borrow_or_silently_select_another_round(self):
        with tempfile.TemporaryDirectory() as temporary:
            values = fixture(Path(temporary))
            result = analyze(values, expected_bs=2, expected_s=7, round_ids=("hc-no-such-round",))
            self.assertEqual(result["status"], "ERROR")
            self.assertIn("round", result["error"].lower())
            self.assertFalse(result.get("rounds"))

    def test_round_selector_limits_ledger_but_does_not_prune_the_full_task_catalog(self):
        with tempfile.TemporaryDirectory() as temporary:
            values = fixture(Path(temporary))
            complete = analyze(values, expected_bs=2, expected_s=7)
            self.assertEqual(complete["status"], "READY", complete.get("error"))
            chosen = complete["rounds"][0]["round_id"]
            selected = analyze(values, expected_bs=2, expected_s=7, round_ids=(chosen,))
            self.assertEqual(selected["status"], "READY", selected.get("error"))
            self.assertEqual([row["round_id"] for row in selected["rounds"]], [chosen])
            self.assertEqual(selected["device_task_links"]["device_tasks"], complete["device_task_links"]["device_tasks"])
            self.assertEqual({group["round_id"] for group in selected["device_engines"]["groups"]}, {chosen})

    def test_Windows_compatible_CLI_produces_reports_without_any_saved_directory(self):
        with tempfile.TemporaryDirectory(prefix="capture 内网 ") as temporary:
            directory = Path(temporary)
            values = fixture(directory/"原始数据")
            out = directory/"设备报表"
            result = cli(values[2], "--case", "bs2-s7", "--expected-bs", 2, "--expected-s", 7,
                         "--expected-cases", 1, "--out", out)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads((out/"u_device_engines_dp4_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["planned_cases"], 1)
            self.assertEqual(summary["input_mode"], "DIRECT_CAPTURE")
            self.assertEqual(summary["cases"][0]["case"], "bs2-s7")
            self.assertEqual(summary["cases"][0]["status"], "READY")
            full = json.loads((out/summary["cases"][0]["case_file"]).read_text(encoding="utf-8"))
            self.assertEqual(full["capture_mode"], "DIRECT_CAPTURE")
            self.assertFalse(full["device_task_links"]["links"])
            self.assertTrue((out/"u_device_engines_dp4_tasks.csv").is_file())
            self.assertIn("BS=2", result.stdout)
            self.assertIn("S=7", result.stdout)
            self.assertNotIn("Reading saved case index", result.stdout)

    def test_CLI_expected_mismatch_is_reported_without_reading_missing_capture_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            values = list(fixture(Path(temporary)))
            config = deepcopy(values[1])
            config["cases"][0]["bs"] = 16
            config["cases"][0]["inputs"][0]["path"] = str(Path(temporary)/"missing"/"kernel.csv")
            values[2].write_text(json.dumps(config), encoding="utf-8")
            result = cli(values[2], "--case", "bs2-s7", "--expected-bs", 2, "--expected-s", 7,
                         "--out", Path(temporary)/"out")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("cases BS=16", result.stderr)
            self.assertIn("requested BS=2", result.stderr)
            self.assertNotIn("FileNotFoundError", result.stderr)

    def test_CLI_source_input_is_protected_from_output_name_collision(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            values = list(fixture(directory/"input"))
            out = directory/"out"
            out.mkdir()
            protected = out/"u_device_engines_dp4_tasks.csv"
            shutil.copyfile(values[3], protected)
            config = deepcopy(values[1])
            config["cases"][0]["inputs"][0]["path"] = str(protected)
            values[2].write_text(json.dumps(config), encoding="utf-8")
            before = protected.read_bytes()
            result = cli(values[2], "--case", "bs2-s7", "--expected-bs", 2, "--expected-s", 7, "--out", out)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("overwrite", result.stderr.lower())
            self.assertEqual(protected.read_bytes(), before)

    def test_CLI_referenced_model_JSON_is_protected_from_output_summary_collision(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            values = fixture(directory/"input")
            out = directory/"out"
            out.mkdir()
            model = out/"u_device_engines_dp4_summary.json"
            model.write_text(json.dumps(values[1]["sample_model"]), encoding="utf-8")
            config = deepcopy(values[1])
            config["sample_model"] = str(model)
            values[2].write_text(json.dumps(config), encoding="utf-8")
            before = model.read_bytes()
            result = cli(values[2], "--case", "bs2-s7", "--expected-bs", 2, "--expected-s", 7, "--out", out)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("overwrite", result.stderr.lower())
            self.assertEqual(model.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
