"""Full evidence remains on disk/in the worker, never in IPC or CSV rereads."""

from copy import deepcopy
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import ep128_device_engine_output as output
import profile_ep128 as core
from tools import u_device_engine_probe as probe
from tools.u_swimlane_probe import wire


EPOCH = 1793687289219570830


def entry(name="bs2-s7", shift=0):
    start = EPOCH + shift
    task = {"task_key": "csv:1", "name": 'metadata, "quoted"\n行', "source_kind": "KERNEL_CSV",
            "csv_row_index": 1, "start_ns": start + 20, "end_ns": start + 70, "duration_ns": 50,
            "device_id": "4", "stream_id": "31", "task_id": "42", "engine_classification": "AICPU",
            "physical_engine_classification": "AICPU", "activity_class": "COMPUTE",
            "record_scope": "PHYSICAL_DEVICE_TASK", "physical_timing_eligible": True,
            "engine_evidence": [{"field": "Task Type", "value": "AI_CPU"}]}
    group = {"round_id": "hc-26", "device_id": "4", "device_partition": "4",
             "engine_classification": "AICPU", "physical_engine_classification": "AICPU",
             "activity_class": "COMPUTE", "record_scope": "PHYSICAL_DEVICE_TASK",
             "physical_timing_eligible": True, "task_count": 1, "zero_duration_task_count": 0,
             "task_duration_sum_ns": 50, "interval_union_ns": 50, "span_ns": 50, "task_keys": ["csv:1"]}
    return {"case": name, "rank": "dp4", "bs": 2, "S": 7, "status": "READY", "error": None,
            "trace_passes": 1, "selected_round_count": 1, "trace": {"status": "ALIGNED_X_EVENTS"},
            "rounds": [{"round_id": "hc-26", "start_ns": start, "end_ns": start + 100,
                        "regions": {"main_hc": {"start_ns": start, "end_ns": start + 25}},
                        "u_windows": [{"stages": [{"stage_number": 14, "start_ns": start + 25,
                                                     "end_ns": start + 100}]}]}],
            "device_task_links": {"source_reuse": {"status": "REUSED_UNCHANGED_PROOF", "reused_links": 1},
                                  "source_events": [{"start_ns": start, "end_ns": start + 50, "name": "原始来源"}]},
            "device_engines": {"task_count": 1, "classification_counts": {"AICPU": 1},
                               "physical_task_counts": {"AICPU": 1}, "tasks": [task], "groups": [group],
                               "communication_envelope_groups": [], "diagnostics": [{"status": "NATIVE_TYPE"}]}}


class DeviceEngineOutputTests(unittest.TestCase):
    def test_in_place_wire_matches_previous_json_exactly_without_copying_containers(self):
        value = entry()
        value["extra"] = ({"clock_offset_ns": -12, "submit_start_ns": EPOCH,
                           "finish_end_ns": EPOCH + 1, "duration_ns": 1, "start_ns": True},
                          (EPOCH, {"timestamp_ns": EPOCH}), [EPOCH])
        expected = wire(deepcopy(value))
        identities = (id(value), id(value["rounds"]), id(value["device_task_links"]),
                      id(value["device_engines"]["tasks"]), id(value["extra"]))
        actual = output.wire_in_place(value)
        self.assertIs(actual, value)
        self.assertEqual(identities, (id(value), id(value["rounds"]), id(value["device_task_links"]),
                                    id(value["device_engines"]["tasks"]), id(value["extra"])))
        self.assertEqual(json.dumps(actual, ensure_ascii=False, indent=2),
                         json.dumps(expected, ensure_ascii=False, indent=2))
        self.assertIs(value["extra"][0]["start_ns"], True)
        self.assertEqual(value["extra"][0]["duration_ns"], 1)

    def test_worker_writes_full_tree_and_returns_only_small_metadata(self):
        value = entry()
        value["device_task_links"]["source_events"].extend(
            {"event_index": index, "start_ns": EPOCH + index, "name": "x" * 128} for index in range(8000))
        source_events = value["device_task_links"]["source_events"]
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            with patch.object(probe, "analyze_case", return_value=value), \
                    patch.object(probe, "read_json", side_effect=AssertionError("Do not reload written case JSON")):
                index, metadata = probe.worker(3, {"name": value["case"]}, {}, out, "dp4", {}, (), out)
                paths = output.merge_case_csvs([metadata], out, "dp4")
            self.assertEqual(index, 3)
            self.assertEqual(set(metadata), {"case_file", "csv_parts", "summary"})
            self.assertLess(len(pickle.dumps((index, metadata))), 12000)
            self.assertIs(value["device_task_links"]["source_events"], source_events)
            with Path(metadata["case_file"]).open(encoding="utf-8") as stream:
                decoded = json.load(stream)
            self.assertEqual(len(decoded["device_task_links"]["source_events"]), 8001)
            self.assertEqual(decoded["device_task_links"]["source_events"][-1]["start_ns"], str(EPOCH + 7999))
            self.assertTrue(all(path.is_file() for path in paths))
            self.assertFalse(hasattr(probe, "CaseFiles"))

    def test_case_json_and_five_merged_csvs_are_byte_identical_to_old_writer(self):
        originals = [entry(), entry("bs16-s15", 1000)]
        # A field larger than csv.reader's default limit is copied without parsing.
        originals[1]["device_engines"]["tasks"][0]["engine_evidence"][0]["value"] = '大字段,"\n' * 40000
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            expected = directory / "old"
            actual = directory / "new"
            expected_entries = [wire(deepcopy(value)) for value in originals]
            expected_paths = probe.write_tables(expected_entries, expected, "dp4")
            metadata = [output.save_case(value, index, actual, "dp4", probe.write_tables)
                        for index, value in enumerate(originals)]
            with patch.object(probe, "read_json", side_effect=AssertionError("No full case reread")), \
                    patch.object(json, "load", side_effect=AssertionError("No JSON decode during merge")):
                actual_paths = output.merge_case_csvs(iter(metadata), actual, "dp4")
            for old_path, new_path in zip(expected_paths, actual_paths):
                self.assertEqual(old_path.read_bytes(), new_path.read_bytes())
                self.assertEqual(new_path.read_bytes().count(b"\xef\xbb\xbf"), 1)
            for index, old_entry in enumerate(expected_entries):
                old_path = expected / (str(index) + ".json")
                core.atomic_json(old_path, old_entry)
                self.assertEqual(old_path.read_bytes(), Path(metadata[index]["case_file"]).read_bytes())
                self.assertEqual(metadata[index]["summary"]["case"], old_entry["case"])

    def test_merging_preserves_existing_final_files_on_any_part_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            metadata = output.save_case(entry(), 0, out, "dp4", probe.write_tables)
            paths = output.merge_case_csvs([metadata], out, "dp4")
            before = {path: path.read_bytes() for path in paths}
            Path(metadata["csv_parts"]["communication_envelopes"]).write_bytes(b"wrong header\r\n")
            with self.assertRaisesRegex(ValueError, "header"):
                output.merge_case_csvs([metadata], out, "dp4")
            self.assertEqual({path: path.read_bytes() for path in paths}, before)
            self.assertFalse(any(path.name.startswith(".u_device_engines_") for path in out.iterdir()))

    def test_failed_csv_write_does_not_publish_or_replace_full_case(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            metadata = output.save_case(entry(), 0, out, "dp4", probe.write_tables)
            path = Path(metadata["case_file"])
            original = path.read_bytes()
            def failed(*args):
                raise OSError("out of disk")
            with self.assertRaisesRegex(OSError, "out of disk"):
                output.save_case(entry("other"), 0, out, "dp4", failed)
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
