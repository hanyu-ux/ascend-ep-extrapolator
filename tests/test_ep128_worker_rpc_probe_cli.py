"""All-rank Worker RPC CLI stays offline, complete and Windows-compatible."""

from concurrent.futures import Future
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import profile_ep128 as core


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("worker_rpc_probe_cli_tests", ROOT/"tools/u_worker_rpc_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def job(directory, index=0, rank="dp4"):
    return {"index": index, "case_name": "bs2-s7", "rank": rank, "out": str(directory),
            "kernel_path": str(directory/(rank+".csv")), "trace_path": str(directory/(rank+".json")),
            "case": {"bs": 2, "draft_tokens": 7}, "model": {}, "base": str(directory)}


def result(rank="dp4", *, missing=False):
    return {"case": "bs2-s7", "rank": rank, "status": "PARTIAL" if missing else "READY",
            "clock_status": "ALIGNED_X_EVENTS", "error": None,
            "summary": {"rpc_wait_count": 0 if missing else 1,
                "rpc_wait_wall_ns": None if missing else 2000000,
                "hc_covered_ns": None if missing else 1500000,
                "device_execution_covered_ns": None if missing else 1600000,
                "outside_hc_ns": None if missing else 500000,
                "not_covered_by_recorded_execution_ns": None if missing else 400000,
                "rpc_dequeue_scope_only_count": 1 if missing else 0, "dp_scope_count": 1,
                "dp_wait_wall_ns": 4584620},
            "rpc_waits": [] if missing else [{"start_ns": "1795093535113163411", "end_ns": "1795093535115163411",
                "proof": {"parent_chain": [1, 2, 3], "unknown_fields": ["完整保留"]}}],
            "rpc_dequeue_scopes": [], "dp_scopes": [{"start_ns": "1795093535132198050", "end_ns": "1795093535136782670"}],
            "worker_call_gaps": [{"start_ns": "1795093535129133780", "end_ns": "1795093535129390860", "status": "UNATTRIBUTED_HOST_GAP"}],
            "events": [{"large_raw_evidence": "x"*10000}], "clock_evidence": {"status": "LOCAL_ONLY"}}


class WorkerRpcCliTests(unittest.TestCase):
    def test_discovery_uses_only_selected_case_and_keeps_all_ranks_once(self):
        with tempfile.TemporaryDirectory(prefix="内网 RPC ") as temp:
            directory = Path(temp)
            manifest = directory/"cases.json"
            config = {"schema_version": core.SCHEMA_VERSION, "defaults": {"with_stack": True},
                "sample_model": {"source": "kept"}, "cases": [{"name": "bs2-s7"}, {"name": "unused", "path": "missing"}]}
            manifest.write_text(json.dumps(config), encoding="utf-8")
            normalized = {"name": "bs2-s7", "bs": 2, "draft_tokens": 7, "expected_ranks": 2,
                "expected_rank_names": ["dp0", "dp4"], "inputs": [{"rank": "dp4", "trace_path": "custom trace.json"}]}
            files = [directory/"dp0"/"kernel_details.csv", directory/"dp4"/"kernel_details.csv"]
            with patch.object(core, "normalize_case", return_value=normalized) as normalize, \
                 patch.object(core, "referenced_object", return_value={"model": "one"}), \
                 patch.object(core, "validate_models"), \
                 patch.object(core, "case_inputs", return_value=(files, ["dp0", "dp4"])) as discovery:
                jobs, coverage, source = probe.discover_jobs(manifest, "bs2-s7", directory/"out", progress=lambda _: None)
            self.assertEqual([item["rank"] for item in jobs], ["dp0", "dp4"])
            self.assertEqual(jobs[1]["trace_path"], str(directory/"custom trace.json"))
            self.assertTrue(coverage["complete"])
            self.assertEqual(source, core._source_path(manifest))
            self.assertEqual(normalize.call_args.args[1], {"name": "bs2-s7"})
            discovery.assert_called_once()

    def test_wrong_BS_S_fails_before_any_capture_discovery(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp); manifest = directory/"cases.json"
            manifest.write_text(json.dumps({"schema_version": core.SCHEMA_VERSION, "cases": [{"name": "bs2-s7"}]}))
            with patch.object(core, "normalize_case", return_value={"bs": 8, "draft_tokens": 7}), \
                 patch.object(core, "case_inputs", side_effect=AssertionError("Do not inspect other captures")):
                with self.assertRaisesRegex(ValueError, "BS=2, S=7"):
                    probe.discover_jobs(manifest, "bs2-s7", directory/"out")

    def test_worker_writes_full_local_evidence_returns_only_small_checkpoint_metadata(self):
        with tempfile.TemporaryDirectory(prefix="内网 RPC 输出 ") as temp:
            directory = Path(temp); incoming = result()
            fake = types.SimpleNamespace(analyze_capture=lambda task: incoming)
            with patch.dict(sys.modules, {"ep128_worker_rpc_probe": fake}), \
                 patch.object(core, "residual_iter_trace_events", side_effect=AssertionError("Wrapper never scans trace")):
                metadata = list(probe.run_jobs([job(directory)], 1))[0]
            self.assertNotIn("events", metadata)
            self.assertLess(len(json.dumps(metadata)), 3000)
            saved = json.loads((directory/"ranks/dp4.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, incoming)
            self.assertEqual(metadata["summary"]["rpc_wait_wall_ms"], 2.0)

    def test_worker_exception_becomes_explicit_rank_checkpoint(self):
        def broken(_):
            raise ValueError("invalid native clock")
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {"ep128_worker_rpc_probe": types.SimpleNamespace(analyze_capture=broken)}):
            metadata = probe._worker(job(Path(temp)))
            self.assertEqual(metadata["status"], "ERROR")
            saved = json.loads((Path(temp)/"ranks/dp4.json").read_text(encoding="utf-8"))
            self.assertIn("invalid native clock", saved["error"])
            self.assertIsNone(metadata["summary"]["rpc_wait_wall_ms"])

    def test_missing_RPC_evidence_keeps_unknown_durations_as_blank_not_zero(self):
        summary = probe.rank_summary(result(missing=True))
        self.assertIsNone(summary["rpc_wait_wall_ms"])
        self.assertIsNone(summary["outside_hc_ms"])
        self.assertEqual(summary["rpc_wait_count"], 0)
        self.assertEqual(summary["rpc_dequeue_scope_only_count"], 1)

    def test_unchanged_completed_rank_reuses_checkpoint_and_force_or_changed_input_rescans(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp); task = job(directory)
            task["implementation"] = {"fixture": "stable"}
            Path(task["kernel_path"]).write_text("CSV input")
            Path(task["trace_path"]).write_text("trace input")
            def analyzed(_):
                value = result(); value["trace_passes"] = 2; return value
            with patch.dict(sys.modules, {"ep128_worker_rpc_probe": types.SimpleNamespace(analyze_capture=analyzed)}):
                first = probe._worker(task)
            def forbidden(_): raise AssertionError("unchanged completed rank must not reread raw trace")
            with patch.dict(sys.modules, {"ep128_worker_rpc_probe": types.SimpleNamespace(analyze_capture=forbidden)}):
                second = probe._worker(task)
            self.assertEqual(second["cache_status"], "REUSED_INPUT_STAMPS_AND_CONFIG")
            self.assertEqual(first["path"], second["path"])
            Path(task["trace_path"]).write_text("changed trace content, different size")
            calls = []
            def again(item): calls.append(item); return analyzed(item)
            with patch.dict(sys.modules, {"ep128_worker_rpc_probe": types.SimpleNamespace(analyze_capture=again)}):
                probe._worker(task)
                probe._worker({**task, "force": True})
            self.assertEqual(len(calls), 2)

    def test_rank_parallelism_explicitly_uses_spawn_and_does_not_restrict_to_target_rank(self):
        created = []
        class Pool:
            def __init__(self, **kwargs): created.append(kwargs)
            def __enter__(self): return self
            def __exit__(self, *_): return None
            def submit(self, fn, item):
                future = Future(); future.set_result(fn(item)); return future
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            fake = types.SimpleNamespace(analyze_capture=lambda item: result(item["rank"]))
            with patch.dict(sys.modules, {"ep128_worker_rpc_probe": fake}), patch.object(probe, "ProcessPoolExecutor", Pool):
                completed = list(probe.run_jobs([job(directory, 0, "dp0"), job(directory, 1, "dp4")], 4))
            self.assertEqual({item["rank"] for item in completed}, {"dp0", "dp4"})
            self.assertEqual(created[0]["max_workers"], 2)
            self.assertEqual(created[0]["mp_context"].get_start_method(), "spawn")

    def test_export_full_CSV_and_small_share_preserves_missing_status_and_all_rank_summaries(self):
        with tempfile.TemporaryDirectory(prefix="内网 all rank ") as temp:
            out = Path(temp)
            metadata = [probe._checkpoint(job(out, 0, "dp0"), result("dp0", missing=True)),
                        probe._checkpoint(job(out, 1, "dp4"), result("dp4"))]
            coverage = {"complete": True, "expected": ["dp0", "dp4"], "observed": ["dp0", "dp4"], "missing": [], "unexpected": []}
            def compare(rows, *, target_rank):
                self.assertEqual([row["rank"] for row in rows], ["dp0", "dp4"])
                self.assertTrue(all("events" not in row for row in rows))
                self.assertEqual(target_rank, "dp4")
                return {"status": "NO_VERIFIED_CROSS_RANK_IDS", "verified_pairs": 0, "candidate_details": [{"full": True}]}
            with patch.dict(sys.modules, {"ep128_worker_rpc_analysis": types.SimpleNamespace(compare_ranks=compare)}):
                report = probe.save_outputs(out, "bs2-s7", "dp4", coverage, metadata, {"workers": 2})
            self.assertEqual(report["crossrank"]["candidate_details"], [{"full": True}])
            share_path = out/"u_worker_rpc_share.json"
            self.assertLessEqual(share_path.stat().st_size, probe.SHARE_LIMIT)
            share = json.loads(share_path.read_text(encoding="utf-8"))
            self.assertTrue(share["end"])
            self.assertEqual([row["rank"] for row in share["ranks"]], ["dp0", "dp4"])
            self.assertIsNone(share["ranks"][0]["rpc_wait_wall_ms"])
            self.assertNotIn("candidate_details", share["crossrank_summary"])
            with (out/"u_worker_rpc_waits.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(json.loads(rows[0]["proof"])["unknown_fields"], ["完整保留"])
            self.assertTrue((out/"u_worker_rpc_worker_call_gaps.csv").is_file())

    def test_manifest_not_trace_and_duplicate_case_names_fail_clearly(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp); manifest=directory/"case.json"
            for value in ([{"ph": "X"}], {"schema_version": core.SCHEMA_VERSION, "cases": [{"name": "bs2-s7"}]*2}):
                with self.subTest(value=value):
                    manifest.write_text(json.dumps(value))
                    with self.assertRaises(ValueError): probe.discover_jobs(manifest, "bs2-s7", directory/"out")


if __name__ == "__main__":
    unittest.main()
