"""Old catalogs/scan trees are released before the next large analysis phase."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref

from test_ep128_device_engine_probe import analyze, fixture, probe


class WatchedDict(dict):
    pass


class WatchedList(list):
    pass


class DeviceEngineMemoryTests(unittest.TestCase):
    def harness(self, values):
        refs = {}
        def watch(name, value):
            refs[name] = weakref.ref(value)
            return value
        def load(_reference, *, projection=False):
            self.assertTrue(projection, "Saved-case projection must happen before materialization")
            old = watch("previous", WatchedDict(deepcopy(values[2])))
            tasks = old["device_task_links"]
            tasks["device_tasks"] = watch("old_tasks", WatchedList(tasks["device_tasks"]))
            tasks["source_events"] = watch("required_source_events", WatchedList(tasks["source_events"]))
            tasks["trace_device_observations"] = watch("unused_old_observations", WatchedList([{"blob":"x"*65536}]))
            return old
        reader = probe.core.read_capture
        def read(*args, **kwargs):
            return watch("capture", WatchedDict(reader(*args, **kwargs)))
        exporter = probe.export_device_catalog
        exports = []
        def export(*args, **kwargs):
            exports.append(bool(kwargs.get("trace_device_events")))
            result = exporter(*args, **kwargs)
            if len(exports) == 1:
                return watch("initial_snapshot", WatchedDict(result))
            return result
        return refs,watch,load,read,export,exports

    def test_projection_and_phase_local_release_preserve_all_required_source_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            values = fixture(Path(temporary))
            refs,watch,load,read,export,exports = self.harness(values)
            collector, reuser, summarizer = probe.collect_host_events, probe.reuse_sources, probe.build_engine_summary
            def collect(*args, **kwargs):
                self.assertTrue(refs["initial_snapshot"]() is None, "CSV snapshot overlaps the large trace scan")
                result = watch("host_scan", WatchedDict(collector(*args, **kwargs)))
                result["trace_device_events"] = watch("raw_device_events", WatchedList(result["trace_device_events"]))
                result["events"] = watch("unused_new_host_events", WatchedList(result["events"]))
                return result
            def reuse(*args, **kwargs):
                self.assertTrue(refs["host_scan"]() is None, "Retained scan container overlaps old-proof reuse")
                self.assertTrue(refs["raw_device_events"]() is None, "Original and copied device observations coexist")
                self.assertTrue(refs["unused_new_host_events"]() is None)
                return reuser(*args, **kwargs)
            def summarize(*args, **kwargs):
                self.assertTrue(refs["previous"]() is None, "Old saved-case tree overlaps engine summary copies")
                self.assertTrue(refs["old_tasks"]() is None)
                self.assertTrue(refs["unused_old_observations"]() is None)
                self.assertIsNotNone(refs["required_source_events"](), "Required reused proof must survive")
                self.assertIsNotNone(refs["capture"](), "Exception fallback still requires the parsed CSV")
                return summarizer(*args, **kwargs)
            with patch.object(probe,"load_case",new=load), patch.object(probe.core,"read_capture",new=read), \
                 patch.object(probe,"export_device_catalog",new=export), patch.object(probe,"collect_host_events",new=collect), \
                 patch.object(probe,"reuse_sources",new=reuse), patch.object(probe,"build_engine_summary",new=summarize):
                result = analyze(values)
            self.assertEqual(result["status"],"READY",result.get("error"))
            self.assertEqual(exports,[False,True])
            self.assertTrue(refs["capture"]() is None)
            self.assertEqual(result["device_task_links"]["links"],values[2]["device_task_links"]["links"])
            self.assertEqual(result["device_task_links"]["source_events"],values[2]["device_task_links"]["source_events"])
            self.assertEqual(result["host_events"],values[2]["host_events"])

    def test_scan_memory_error_releases_traceback_and_old_trees_before_csv_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            values = fixture(Path(temporary))
            refs,watch,load,read,export,exports = self.harness(values)
            def collect(*_args, **_kwargs):
                self.assertTrue(refs["initial_snapshot"]() is None)
                temporary_scan = watch("failed_scan", WatchedList([{"blob":"x"*65536}]))
                raise MemoryError("synthetic trace collection pressure")
            def export_with_fallback_check(*args, **kwargs):
                if exports:
                    self.assertTrue(sys.exc_info()[0] is None, "CSV fallback must run after the exception handler exits")
                    self.assertTrue(refs["failed_scan"]() is None, "Exception traceback retains the failed scan")
                    self.assertTrue(refs["previous"]() is None)
                    self.assertIsNotNone(refs["capture"]())
                return export(*args, **kwargs)
            with patch.object(probe,"load_case",new=load), patch.object(probe.core,"read_capture",new=read), \
                 patch.object(probe,"export_device_catalog",new=export_with_fallback_check), \
                 patch.object(probe,"collect_host_events",new=collect):
                result = analyze(values)
            self.assertEqual(result["status"],"ERROR")
            self.assertIn("MemoryError: synthetic",result["error"])
            self.assertEqual(exports,[False,False])
            self.assertEqual(len(result["device_task_links"]["device_tasks"]),4)
            self.assertFalse(result["device_task_links"]["links"])
            self.assertTrue(refs["capture"]() is None)

    def test_summary_memory_error_keeps_capture_available_until_device_only_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            values = fixture(Path(temporary))
            refs,watch,load,read,export,exports = self.harness(values)
            summarizer = probe.build_engine_summary
            calls = []
            def summarize(*args, **kwargs):
                calls.append(True)
                self.assertIsNotNone(refs["capture"]())
                if len(calls)==1:
                    temporary_summary = watch("failed_summary", WatchedList([{"blob":"x"*65536}]))
                    raise MemoryError("synthetic engine summary pressure")
                self.assertTrue(sys.exc_info()[0] is None, "Engine fallback must run after the exception handler exits")
                self.assertTrue(refs["failed_summary"]() is None)
                self.assertTrue(refs["previous"]() is None)
                return summarizer(*args, **kwargs)
            with patch.object(probe,"load_case",new=load), patch.object(probe.core,"read_capture",new=read), \
                 patch.object(probe,"export_device_catalog",new=export), patch.object(probe,"build_engine_summary",new=summarize):
                result = analyze(values)
            self.assertEqual(result["status"],"ERROR")
            self.assertIn("MemoryError: synthetic engine",result["error"])
            self.assertEqual(exports,[False,True,False])
            self.assertEqual(len(calls),2)
            self.assertFalse(result.get("host_events"))
            self.assertEqual(len(result["device_task_links"]["device_tasks"]),4)
            self.assertTrue(refs["capture"]() is None)


if __name__=="__main__":
    unittest.main()
