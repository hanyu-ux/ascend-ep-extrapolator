"""A single-round packet retains every selected coordinate and saved proof."""

import base64
from copy import deepcopy
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ep128_device_engines import build_engine_summary
import profile_ep128 as core
import test_ep128_swimlane_share as common
import test_ep128_swimlane_task_share as task_fixtures


EPOCH = common.EPOCH
CASE, RANK, ROUND = "bs2-s7", "dp4", "hc-26"
LIMIT = 60*1024
ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT/"tools/u_device_engine_share.py"


def _rename(value):
    if isinstance(value, dict):
        return {key: _rename(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rename(item) for item in value]
    return ROUND if value == "hc-1" else value


def fixture():
    case = _rename(task_fixtures.extended_case(CASE))
    case.update(bs=2, S=7, capture_mode="SAVED_SWIMLANE", kernel_sha256="b"*64,
                suggested_round_id="hc-other", source_link_round_ids=["hc-other"])
    case["trace"]["sha256"] = "a"*64
    case["device_task_links"]["trace_sha256"] = "a"*64
    case["host_events"].append(common.source_event(650001, "saved_unknown_child", 385, 440,
        cat="python_function", event_type="python", kind="saved_unknown_function",
        python_id="650001", python_parent_id="3", original_payload={"all_fields": [1, 2, "完整😀"]}))
    device = case["device_task_links"]
    by_key = {task["task_key"]: task for task in device["device_tasks"]}
    by_key["csv:301"]["task_type"] = "AI_CPU"
    by_key["csv:302"]["task_type"] = "AI_CORE"
    by_key["trace:900000"]["task_type"] = None
    marker = task_fixtures.task("csv:303", 303, 360, 375, "UnknownFutureMarker")
    marker["task_type"] = "FUTURE_NATIVE_CONTROL_TYPE"
    device["device_tasks"].append(marker)
    device["task_round_bindings"].append({"round_id": ROUND, "task_key": "csv:303", "row_index": 303,
        "relation": "DEVICE_CYCLE_OVERLAP", "overlap_start_ns": EPOCH+360, "overlap_end_ns": EPOCH+375})
    device["links"].append({"task_key": "csv:303", "row_index": 303, "status": "GRAPH_ORIGIN_MISSING"})
    # Duplicate parent identities remain ambiguous; selecting one round must not
    # remove a competing saved parent and manufacture a confirmed submitter.
    device["source_events"].append(common.source_event(614001, "other-recorded-parent", 270, 300,
        cat="python_function", python_id="6100", python_parent_id="31"))
    device["source_events"].extend([
        common.source_event(800201, "shared-flow", 280, 280, ph="s", flow_key="native-flow-7"),
        common.source_event(800202, "shared-flow", 355, 355, ph="f", flow_key="native-flow-7"),
        common.source_event(800203, "shared-flow", 600, 600, ph="f", flow_key="native-flow-7"),
        common.source_event(601001, "unique-late-source", 280, 290, python_parent_id="31"),
    ])
    for link in device["links"]:
        if link["task_key"] == "csv:301":
            link["flow_event_indexes"] = [800201, 800202, 800203]
            link["status"] = "AMBIGUOUS"
            for association in link["host_associations"]:
                association.update(runtime_submission_confirmed=False, line_style="dashed", relation="AMBIGUOUS_PARENT_ID")
        if link["task_key"] == "csv:302":
            link.update(cpu_event_index=601001, cpu_leaf_event_index=601001, node_event_index=None,
                enqueue_event_index=None, dequeue_event_index=None, cpu_ancestors=[], source_event_indexes=[601001],
                host_associations=[{"host_event_index": 6, "source_event_index": 601001,
                    "runtime_submission_confirmed": True, "line_style": "solid", "relation": "EXPLICIT_PYTHON_PARENT_ID",
                    "explicit_parent_event_indexes": [601001, 6]}])
    for binding in device["task_round_bindings"]:
        if binding["task_key"] == "csv:302":
            binding.update(source_event_index=601001, runtime_submission_confirmed=True)
    for edge in device["task_edges"]:
        edge.update(source_event_index=601001)
    case["device_engines"] = build_engine_summary(case)
    return common.probe.wire(case)


def build(case):
    import ep128_device_engine_share as share
    return share.build_share(case, case_name=CASE, rank=RANK, round_id=ROUND)


def stored(directory, case=None):
    source = directory/"source"
    source.mkdir(parents=True)
    case = fixture() if case is None else case
    folder = source/"u_device_engines_dp4_cases"
    folder.mkdir()
    path = folder/"case-000001.json"
    path.write_text(json.dumps(case, ensure_ascii=False), encoding="utf-8")
    summary = source/"u_device_engines_dp4_summary.json"
    summary.write_text(json.dumps({"schema": "u_device_engine_export_v1", "rank": RANK,
        "cases": [{"case": "not-selected", "rank": RANK, "case_file": "unrelated-13GiB.json"},
                  {"case": CASE, "rank": RANK, "status": "READY", "case_file": path.relative_to(source).as_posix()}]}),
        encoding="utf-8")
    return source, path, summary


class DeviceEngineRoundShareTests(unittest.TestCase):
    def test_auto_CLI_chooses_latest_matching_READY_result_and_skips_newer_failed_old_case(self):
        import ep128_device_engine_share as share

        spec = importlib.util.spec_from_file_location("device_round_auto_probe_tests", TOOL)
        cli_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli_module)
        with tempfile.TemporaryDirectory(prefix="内网 自动选结果 ") as temporary:
            directory = Path(temporary)
            source, case_path, summary = stored(directory)
            wrapper = json.loads(summary.read_text(encoding="utf-8"))
            wrapper["cases"][1].update(bs=2, S=7, status="READY")
            summary.write_text(json.dumps(wrapper), encoding="utf-8")
            old_failed = directory/"newer_failed_result"
            old_failed.mkdir()
            failed_summary = old_failed/"u_device_engines_dp4_summary.json"
            failed_summary.write_text(json.dumps({"schema": "u_device_engine_export_v1", "rank": RANK,
                "cases": [{"case": CASE, "rank": RANK, "status": "ERROR", "bs": None, "S": None,
                           "case_file": "case-000004-13GiB.json", "error": "Old failed case has no BS/S"}]}), encoding="utf-8")
            (old_failed/"case-000004-13GiB.json").write_text("MUST NOT READ THIS OLD CHECKPOINT", encoding="utf-8")
            timestamp = 1790000000000000000
            os.utime(summary, ns=(timestamp, timestamp))
            os.utime(failed_summary, ns=(timestamp+1000000000, timestamp+1000000000))
            real_open = Path.open
            allowed = {core._source_path(summary), core._source_path(failed_summary)}
            def summaries_only(path, *args, **kwargs):
                if core._source_path(path) not in allowed:
                    raise AssertionError("Auto selection must inspect summaries only, never raw or old case JSON")
                return real_open(path, *args, **kwargs)
            with patch.object(Path, "open", summaries_only):
                self.assertEqual(cli_module.latest_result(directory, CASE, RANK), core._source_path(source))
            # No positional source and no selector flags: exercise the user's
            # short command from a Windows path containing spaces and Unicode.
            result = subprocess.run([sys.executable, "-X", "utf8", "-B", "-S", str(TOOL)],
                cwd=directory, capture_output=True, text=True, encoding="utf-8", errors="strict", timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            lines = result.stdout.splitlines()
            self.assertEqual(len(lines), 1)
            blob = lines[0].encode("ascii")
            self.assertTrue(json.loads(blob)["end"])
            payload = share.decode_packet(blob)
            self.assertEqual(payload["source_json"]["path"], str(core._source_path(case_path)))
            selected, = payload["cases"]
            self.assertEqual((selected["case"], selected["rank"], selected["rounds"][0]["round_id"]), (CASE, RANK, ROUND))

    def test_CLI_default_selectors_print_exactly_one_ASCII_packet_without_any_raw_capture(self):
        import ep128_device_engine_share as share

        with tempfile.TemporaryDirectory(prefix="内网 设备泳道 ") as temporary:
            directory = Path(temporary)
            source, path, summary = stored(directory)
            originals = {file: file.read_bytes() for file in (path, summary)}
            result = subprocess.run([sys.executable, "-X", "utf8", "-B", "-S", str(TOOL), str(source)],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="strict", timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            lines = result.stdout.splitlines()
            self.assertEqual(len(lines), 1)
            blob = lines[0].encode("ascii")
            envelope = json.loads(blob)
            self.assertTrue(envelope["end"])
            self.assertEqual((envelope["part"], envelope["parts"]), (1, 1))
            self.assertLessEqual(len(blob) + 1, LIMIT)
            local = next(json.loads(file.read_text(encoding="utf-8"))
                         for file in (source/"single_round_share").glob("*.json")
                         if json.loads(file.read_text(encoding="utf-8")).get("schema") == "u_device_engine_round_v1")
            self.assertEqual(share.decode_packet(blob), local)
            selected, = local["cases"]
            self.assertEqual((selected["case"], selected["rank"], selected["rounds"][0]["round_id"]), (CASE, RANK, ROUND))
            self.assertFalse((source/"trace_view.json").exists())
            self.assertFalse((source/"kernel_details.csv").exists())
            for file, raw in originals.items():
                self.assertEqual(file.read_bytes(), raw)

    def test_CLI_missing_exact_round_fails_without_printing_a_median_or_partial_packet(self):
        case = fixture()
        case["rounds"] = [row for row in case["rounds"] if row["round_id"] != ROUND]
        self.assertEqual(case["suggested_round_id"], "hc-other")
        with tempfile.TemporaryDirectory(prefix="内网 缺轮次 ") as temporary:
            source, _, _ = stored(Path(temporary), case)
            result = subprocess.run([sys.executable, "-X", "utf8", "-B", "-S", str(TOOL), str(source)],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="strict", timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn("round", result.stderr.lower())
            self.assertIn(ROUND, result.stderr)

    def test_build_is_pure_offline_and_selects_exact_requested_round(self):
        import ep128_device_engine_share as share

        case = fixture()
        before = deepcopy(case)
        with patch.object(Path, "open", side_effect=AssertionError("No raw capture or source IO in pure selection")), \
             patch.object(core, "read_capture", side_effect=AssertionError("No CSV reparsing")), \
             patch.object(core, "measure_capture", side_effect=AssertionError("No HC recomputation")), \
             patch.object(core, "residual_trace_scan", side_effect=AssertionError("No trace clock pass")), \
             patch.object(core, "residual_host_rows", side_effect=AssertionError("No source resolver")), \
             patch.object(core, "residual_iter_trace_events", side_effect=AssertionError("No trace pass")), \
             patch.object(subprocess, "Popen", side_effect=AssertionError("No sampling or package install")):
            packet = share.build_share(case, case_name=CASE, rank=RANK, round_id=ROUND)
        self.assertEqual(case, before)
        self.assertEqual(packet["schema"], "u_device_engine_round_v1")
        selected, = packet["cases"]
        self.assertEqual(selected["case"], CASE)
        self.assertEqual(selected["rank"], RANK)
        self.assertEqual([row["round_id"] for row in selected["rounds"]], [ROUND])

    def test_HC_U15_boundaries_and_full_cross_boundary_Host_children_are_retained(self):
        original = fixture()
        selected, = build(original)["cases"]
        row, = selected["rounds"]
        source = next(row for row in original["rounds"] if row["round_id"] == ROUND)
        self.assertEqual(row["regions"], source["regions"])
        self.assertEqual(row["u_windows"], source["u_windows"])
        self.assertEqual([stage["stage_number"] for window in row["u_windows"] for stage in window["stages"]], list(range(1, 16)))
        by_id = {event["event_index"]: event for event in selected["host_events"]}
        self.assertLess(int(by_id[3]["start_ns"]), int(row["start_ns"]))
        self.assertGreater(int(by_id[4]["end_ns"]), int(row["end_ns"]))
        self.assertTrue({40, 41, 42, 43, 44, 45, 46, 47, 60, 61, 650001}.issubset(by_id))
        unknown = next(event for event in original["host_events"] if event["event_index"] == 650001)
        for field, value in unknown.items():
            if field.endswith("_ns"):
                self.assertEqual(int(by_id[650001][field]), int(value))
            else:
                self.assertEqual(by_id[650001][field], value)
        self.assertGreater(int(by_id[650001]["end_ns"]), int(row["end_ns"]))

    def test_stage_internal_late_zero_and_unknown_device_records_keep_full_coordinates(self):
        selected, = build(fixture())["cases"]
        saved = selected["device_task_links"]
        by_key = {task["task_key"]: task for task in saved["device_tasks"]}
        self.assertTrue({"csv:301", "csv:302", "csv:303", "trace:900000"}.issubset(by_key))
        self.assertEqual(by_key["csv:302"]["start_ns"], str(EPOCH+600))
        self.assertEqual(by_key["csv:302"]["end_ns"], str(EPOCH+620))
        self.assertEqual(by_key["trace:900000"]["start_ns"], by_key["trace:900000"]["end_ns"])
        self.assertIsNone(by_key["trace:900000"]["csv_row_index"])
        engines = {task["task_key"]: task for task in selected["device_engines"]["tasks"]}
        self.assertEqual(engines["csv:303"]["engine_classification"], "UNKNOWN")
        self.assertEqual(engines["csv:303"]["duration_ns"], "15")
        self.assertEqual(engines["trace:900000"]["duration_ns"], "0")
        self.assertNotIn("csv:400", by_key)

    def test_full_parent_source_flow_closure_and_ambiguity_are_not_simplified(self):
        selected, = build(fixture())["cases"]
        saved = selected["device_task_links"]
        by_id = {event["event_index"]: event for event in saved["source_events"]}
        self.assertTrue({600001, 600002, 600003, 600004, 600005, 601001, 614000, 614001,
                         800201, 800202, 800203}.issubset(by_id))
        self.assertEqual(int(by_id[800203]["start_ns"]), EPOCH+600)
        self.assertEqual(by_id[800203]["ph"], "f")
        self.assertEqual(by_id[800203]["flow_key"], "native-flow-7")
        link = next(link for link in saved["links"] if link["task_key"] == "csv:301")
        self.assertEqual(link["status"], "AMBIGUOUS")
        self.assertFalse(link["host_associations"][0]["runtime_submission_confirmed"])
        observation, = saved["ambiguous_trace_device_observations"]
        self.assertEqual(observation["candidate_task_keys"], ["csv:301", "csv:399"])
        self.assertTrue(any(task["task_key"] == "csv:399" for task in saved["ambiguity_context_device_tasks"]))

    def test_engine_track_metadata_uses_M_namespace_and_preserves_all_conflicting_M_records(self):
        case = fixture()
        observation = next(item for item in case["device_task_links"]["trace_device_observations"]
                           if item.get("represented_by_task_key") == "trace:900000")
        observation.update(pid="30", tid="7", device_process_verified=True,
            process_metadata_names=["Ascend Hardware"], process_metadata_event_indexes=[900100],
            thread_metadata_names=["AI_CPU", "AI_CORE"], thread_metadata_event_indexes=[900101, 900103])
        case["host_scan"] = {"device_trace_metadata_events": [
            {"event_index": 900100, "ph": "M", "name": "process_name", "pid": "30", "args": {"name": "Ascend Hardware"}},
            {"event_index": 900101, "ph": "M", "name": "thread_name", "pid": "30", "tid": "7", "args": {"name": "AI_CPU"}},
            {"event_index": 900103, "ph": "M", "name": "thread_name", "pid": "30", "tid": "7", "args": {"name": "AI_CORE"}},
            {"event_index": 900200, "ph": "M", "name": "thread_name", "pid": "999", "tid": "7", "args": {"name": "Other"}}]}
        case["device_engines"] = build_engine_summary(case)
        selected, = build(case)["cases"]
        self.assertEqual({event["event_index"] for event in selected["host_scan"]["device_trace_metadata_events"]},
                         {900100, 900101, 900103})
        typed = next(task for task in selected["device_engines"]["tasks"] if task["task_key"] == "trace:900000")
        self.assertEqual(typed["engine_classification"], "CONFLICT")
        self.assertFalse(set(selected["missing_host_event_indexes"]).intersection({900100, 900101, 900103}))

    def test_missing_saved_source_stays_explicit_and_cannot_leave_confirmed_late_owner(self):
        case = fixture()
        case["device_task_links"]["source_events"] = [event for event in case["device_task_links"]["source_events"]
                                                       if event["event_index"] != 601001]
        selected, = build(case)["cases"]
        self.assertIn(601001, selected["missing_host_event_indexes"])
        binding = next(item for item in selected["device_task_links"]["task_round_bindings"] if item["task_key"] == "csv:302")
        self.assertFalse(binding["runtime_submission_confirmed"])
        self.assertEqual(binding["relation"], "UNVERIFIED_SOURCE_OWNER")

    def test_canonical_CPU_record_keeps_fields_saved_only_in_duplicate_source_table(self):
        case = fixture()
        source_copy = deepcopy(next(event for event in case["host_events"] if event["event_index"] == 6))
        source_copy.update(connection_id="9007199254740993123", correlation_id="original-native-correlation",
                           source_only_raw_proof={"must_survive": ["native", "完全保留"]})
        case["device_task_links"]["source_events"].append(source_copy)
        selected, = build(case)["cases"]
        records = {event["event_index"]: event for event in
                   selected["host_events"] + selected["device_task_links"]["source_events"]}
        self.assertEqual(records[6]["connection_id"], "9007199254740993123")
        self.assertEqual(records[6]["correlation_id"], "original-native-correlation")
        self.assertEqual(records[6]["source_only_raw_proof"], source_copy["source_only_raw_proof"])

    def test_fixed_case_rank_round_and_duplicate_round_fail_closed(self):
        import ep128_device_engine_share as share

        for keywords in ({"case_name": "other-case"}, {"rank": "dp5"}, {"round_id": "hc-missing"}):
            with self.subTest(keywords=keywords), self.assertRaises(ValueError):
                share.build_share(fixture(), **{"case_name": CASE, "rank": RANK, "round_id": ROUND, **keywords})
        case = fixture()
        case["rounds"].append(deepcopy(next(row for row in case["rounds"] if row["round_id"] == ROUND)))
        with self.assertRaises(ValueError):
            build(case)

    def test_packet_is_one_ASCII_copy_under_limit_and_hashes_match_every_decoded_byte(self):
        import ep128_device_engine_share as share

        packet = build(fixture())
        blob = share.encode_packet(packet, max_packet_bytes=LIMIT)
        self.assertIsInstance(blob, bytes)
        self.assertLessEqual(len(blob), LIMIT)
        envelope = json.loads(blob)
        self.assertEqual(envelope["part"], 1)
        self.assertEqual(envelope["parts"], 1)
        packed = base64.b64decode(envelope["data_base64"], validate=True)
        restored = share.decode_packet(blob)
        raw = json.dumps(restored, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if envelope["codec"] == "json":
            self.assertEqual(gzip.decompress(packed), raw)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), envelope["raw_sha256"])
        self.assertEqual(hashlib.sha256(packed).hexdigest(), envelope["gzip_sha256"])
        self.assertEqual(len(raw), envelope["raw_bytes"])
        self.assertEqual(json.loads(raw), packet)
        self.assertEqual(restored, packet)
        blob.decode("ascii")

    def test_decode_rejects_damaged_hash_or_incomplete_packet_instead_of_guessing(self):
        import ep128_device_engine_share as share

        original = json.loads(share.encode_packet(build(fixture()), max_packet_bytes=LIMIT))
        for mutation in ({"raw_sha256": "0"*64}, {"gzip_sha256": "0"*64}, {"parts": 2}, {"schema": "other"}):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                share.decode_packet(json.dumps({**original, **mutation}).encode("ascii"))

    def test_source_summary_resolves_only_target_and_exports_losslessly_without_raw_inputs(self):
        import ep128_device_engine_share as share

        with tempfile.TemporaryDirectory(prefix="share 内网 ") as temporary:
            directory = Path(temporary)
            source, path, summary = stored(directory)
            originals = {file: file.read_bytes() for file in (path, summary)}
            with patch.object(core, "read_capture", side_effect=AssertionError("No CSV read")), \
                 patch.object(core, "residual_iter_trace_events", side_effect=AssertionError("No trace read")), \
                 patch.object(core, "residual_host_rows", side_effect=AssertionError("No source scan")), \
                 patch.object(subprocess, "Popen", side_effect=AssertionError("No sampling")):
                packet, manifest = share.export_existing(source, directory/"share", case_name=CASE,
                    rank=RANK, round_id=ROUND, max_packet_bytes=LIMIT)
            self.assertEqual(manifest["part_count"], 1)
            self.assertTrue(manifest["one_copy"])
            self.assertFalse(manifest["truncated"])
            self.assertLessEqual(manifest["packet_bytes"], LIMIT)
            part, = manifest["parts"]
            blob = (directory/"share"/part).read_bytes()
            self.assertEqual(share.decode_packet(blob), packet)
            self.assertEqual(json.loads(blob)["raw_sha256"], manifest["raw_sha256"])
            for file, raw in originals.items():
                self.assertEqual(file.read_bytes(), raw)

    def test_source_summary_cannot_escape_or_borrow_a_different_saved_identity(self):
        import ep128_device_engine_share as share

        for change in ("escape", "different-case", "different-rank"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                source, path, summary = stored(directory)
                if change == "escape":
                    wrapper = json.loads(summary.read_text(encoding="utf-8"))
                    wrapper["cases"][1]["case_file"] = "../outside.json"
                    summary.write_text(json.dumps(wrapper), encoding="utf-8")
                    (directory/"outside.json").write_text(json.dumps(fixture()), encoding="utf-8")
                else:
                    case = fixture()
                    case["case" if change == "different-case" else "rank"] = "wrong"
                    path.write_text(json.dumps(case), encoding="utf-8")
                with self.assertRaises(ValueError):
                    share.export_existing(source, directory/"share", case_name=CASE, rank=RANK, round_id=ROUND)

    def test_standalone_source_case_is_readonly_even_when_output_uses_its_directory(self):
        import ep128_device_engine_share as share

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source, original_path, _ = stored(directory)
            preview = directory/"preview"
            share.export_existing(source, preview, case_name=CASE, rank=RANK, round_id=ROUND)
            raw_payload_file = next(path for path in preview.glob("*.json")
                                    if json.loads(path.read_text(encoding="utf-8")).get("schema") == "u_device_engine_round_v1")
            collision_dir = directory/"same-directory"
            collision_dir.mkdir()
            input_path = collision_dir/raw_payload_file.name
            original = original_path.read_bytes()
            input_path.write_bytes(original)
            try:
                share.export_existing(input_path, collision_dir, case_name=CASE, rank=RANK, round_id=ROUND)
            except ValueError as error:
                self.assertIn("overwrite", str(error).lower())
            self.assertEqual(input_path.read_bytes(), original)

    def test_overflow_rejects_one_copy_without_dropping_saved_evidence(self):
        import ep128_device_engine_share as share

        case = fixture()
        noise = base64.b64encode(random.Random(20261130).randbytes(128*1024)).decode("ascii")
        next(event for event in case["host_events"] if event["event_index"] == 650001)["opaque_raw_proof"] = noise
        payload = build(case)
        with self.assertRaisesRegex(ValueError, "single"):
            share.encode_packet(payload, max_packet_bytes=LIMIT)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source, path, _ = stored(directory, case)
            original = path.read_bytes()
            out = directory/"share"
            with self.assertRaisesRegex(ValueError, "single"):
                share.export_existing(source, out, case_name=CASE, rank=RANK, round_id=ROUND, max_packet_bytes=LIMIT)
            local_payloads = [json.loads(path.read_text(encoding="utf-8")) for path in out.glob("*.json")]
            kept = next(item for item in local_payloads if item.get("schema") == "u_device_engine_round_v1")
            selected, = kept["cases"]
            self.assertEqual(next(event for event in selected["host_events"] if event["event_index"] == 650001)["opaque_raw_proof"], noise)
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
