"""Saved-case selection streams unselected proof instead of loading the bundle.

Small throttled files exercise the same chunk/escape boundaries as multi-GB
captures. Read/decode guards detect unbounded materialization without requiring
large fixtures or relying on machine-specific RSS limits.
"""

from contextlib import ExitStack, contextmanager
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("device_engine_streaming_probe", ROOT / "tools/u_device_engine_probe.py")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)
EPOCH = 1790000000000000000
BIG_MARKER = "UNSELECTED_BIG_PAYLOAD"


def selected_case(name="selected-中文-😀", rank="dp4"):
    # Identity follows the proof, as it can in an actual checkpoint. Nested
    # case/rank fields are decoys and must not become the checkpoint identity.
    return {"device_task_links": {"device_tasks": [{"task_key": "csv:1", "start_ns": str(EPOCH+1),
                "end_ns": str(EPOCH+101), "task_id": "9007199254740993123"}],
            "source_events": [{"event_index": 999999, "name": '原始\\路径/"quoted"/\n😀',
                "start_ns": str(EPOCH-123), "end_ns": str(EPOCH+200),
                "nested": {"case": "decoy", "rank": "dp99"}}],
            "links": [{"task_key": "csv:1", "flow_event_indexes": [81, 82],
                "host_associations": [{"runtime_submission_confirmed": True, "host_event_index": 7}]}],
            "all_tasks_retained": True},
        "rounds": [{"round_id": "hc-17", "start_ns": str(EPOCH), "end_ns": str(EPOCH+1000)}],
        "native_integer_ns": EPOCH+7, "nullable": None, "switch": False, "rate": -1.25,
        "case": name, "rank": rank, "bs": 16, "S": 15}


def _path_key(path):
    return os.path.normcase(os.path.abspath(str(path).removeprefix("\\\\?\\")))


class BudgetedRead:
    def __init__(self, stream, actual_chunk, reads):
        self.stream, self.actual_chunk, self.reads = stream, actual_chunk, reads

    def read(self, size=-1):
        if not isinstance(size, int) or size < 0:
            raise AssertionError("Saved bundle must not read the entire source")
        if size > 2 * 1024 * 1024:
            raise AssertionError("Saved bundle read exceeds the bounded chunk budget")
        self.reads.append(size)
        return self.stream.read(min(size, self.actual_chunk) if self.actual_chunk else size)

    def readline(self, size=-1):
        if size < 0:
            raise AssertionError("An entire monolithic JSON line must not be materialized")
        return self.stream.readline(size)

    def __getattr__(self, key):
        return getattr(self.stream, key)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.stream.__exit__(*args)


@contextmanager
def guarded_source(path, *, actual_chunk=None, prohibit_big_decode=False):
    original_open = Path.open
    original_load = json.load
    original_decode = json.JSONDecoder.raw_decode
    reads = []
    identity = _path_key(path)

    def opened(candidate, *args, **kwargs):
        result = original_open(candidate, *args, **kwargs)
        return BudgetedRead(result, actual_chunk, reads) if _path_key(candidate) == identity else result

    def loaded(stream, *args, **kwargs):
        if getattr(stream, "name", None) is not None and _path_key(stream.name) == identity:
            raise AssertionError("json.load must not materialize a saved bundle")
        return original_load(stream, *args, **kwargs)

    def decoded(decoder, text, idx=0):
        prefix = text[idx:idx+256]
        if prohibit_big_decode and (prefix.startswith('"' + BIG_MARKER)
                                    or (prefix.startswith(("{", "[")) and BIG_MARKER in prefix)):
            raise AssertionError("Unselected giant proof/string must be skipped lexically")
        return original_decode(decoder, text, idx)

    with ExitStack() as stack:
        stack.enter_context(patch.object(Path, "open", opened))
        stack.enter_context(patch.object(json, "load", loaded))
        stack.enter_context(patch.object(json.JSONDecoder, "raw_decode", decoded))
        yield reads


class DeviceEngineSavedStreamingTests(unittest.TestCase):
    def test_unselected_1MiB_and_8MiB_strings_have_bounded_buffer_and_near_constant_Python_peak(self):
        import ep128_json_stream as streaming

        wanted = selected_case()
        peaks = []
        chunk_size = 16384
        with tempfile.TemporaryDirectory() as directory:
            for amount in (1024*1024, 8*1024*1024):
                path = Path(directory)/("saved-" + str(amount) + ".json")
                digest = hashlib.sha256()
                prefix = b'{"cases":[{"device_task_links":{"opaque":"' + BIG_MARKER.encode("ascii")
                suffix = b'"},"case":"not-selected","rank":"dp4"},' + json.dumps(wanted).encode("utf-8") + b']}'
                with path.open("wb") as stream:
                    for piece in (prefix, *([b"x" * 65536] * (amount//65536)), suffix):
                        stream.write(piece)
                        digest.update(piece)
                expected_size = path.stat().st_size
                stats = {}
                gc.collect()
                tracemalloc.start()
                try:
                    found = streaming.iter_case_index(path, "dp4", names={wanted["case"]},
                                                       chunk_size=chunk_size, stats=stats)
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                peaks.append(peak)
                self.assertEqual(set(found), {wanted["case"]})
                self.assertLessEqual(stats["max_buffer_bytes"], chunk_size)
                self.assertEqual(stats["bytes_read"], expected_size)
                self.assertEqual(stats["sha256"], digest.hexdigest())
            # A 7 MiB increase in skipped evidence must not cause a proportional
            # allocation increase. This allows ample interpreter bookkeeping.
            self.assertLessEqual(peaks[1], peaks[0] + 256*1024, peaks)

    def test_select_one_case_skips_large_other_case_and_keeps_reference_lightweight(self):
        wanted = selected_case()
        ignored = {"device_task_links": {"opaque": BIG_MARKER + "x" * (512*1024),
                    "case": wanted["case"], "rank": "dp4"}, "case": "not-selected", "rank": "dp4"}
        document = {"schema": "u_swimlane_v3", "rank": "dp4", "cases": [ignored, wanted]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"u_swimlane_dp4.json"
            path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8-sig")
            before = path.read_bytes()
            with guarded_source(path, actual_chunk=4093, prohibit_big_decode=True) as reads:
                found, files = probe.saved_cases(path, "dp4")
                self.assertEqual(set(found), {"not-selected", wanted["case"]})
                self.assertLess(len(json.dumps(found)), 16384)
                restored = probe.load_case(found[wanted["case"]])
            self.assertTrue(reads)
            self.assertEqual(restored, wanted)
            self.assertEqual(files, [path])
            self.assertEqual(path.read_bytes(), before)

    def test_every_small_chunk_boundary_preserves_BOM_unicode_escapes_and_exact_ns(self):
        wanted = selected_case()
        for ensure_ascii in (False, True):
            raw = ("\ufeff" + json.dumps({"cases": [wanted], "rank": "dp4"}, ensure_ascii=ensure_ascii)).encode("utf-8")
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/"saved.json"
                path.write_bytes(raw)
                for size in range(1, 40):
                    with self.subTest(escaped=ensure_ascii, chunk=size), guarded_source(path, actual_chunk=size):
                        found, _ = probe.saved_cases(path, "dp4")
                        actual = probe.load_case(found[wanted["case"]])
                        self.assertEqual(actual, wanted)
                        self.assertEqual(actual["native_integer_ns"], EPOCH+7)
                        self.assertEqual(actual["device_task_links"]["device_tasks"][0]["start_ns"], str(EPOCH+1))

    def test_single_checkpoint_identity_after_proof_is_streamed_and_loaded_exactly(self):
        wanted = selected_case()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"case-000001.json"
            path.write_text(json.dumps(wanted), encoding="utf-8-sig")
            with guarded_source(path, actual_chunk=5):
                found, _ = probe.saved_cases(path, "dp4")
                self.assertEqual(set(found), {wanted["case"]})
                self.assertEqual(probe.load_case(found[wanted["case"]]), wanted)

    def test_index_skips_selected_cases_giant_proof_but_default_load_preserves_it_all(self):
        wanted = selected_case()
        wanted["device_task_links"] = {"opaque_raw_evidence": BIG_MARKER + "z" * (256*1024),
                                       **wanted["device_task_links"]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"case-000001.json"
            path.write_text(json.dumps(wanted), encoding="utf-8")
            with guarded_source(path, actual_chunk=4093, prohibit_big_decode=True):
                found, _ = probe.saved_cases(path, "dp4")
                self.assertLess(len(json.dumps(found)), 16384)
            with guarded_source(path, actual_chunk=4093):
                restored = probe.load_case(found[wanted["case"]])
            self.assertEqual(restored, wanted)

    def test_name_filter_returns_only_requested_lightweight_reference(self):
        wanted = selected_case()
        other = selected_case("other")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"saved.json"
            path.write_text(json.dumps({"cases": [other, wanted]}), encoding="utf-8")
            with guarded_source(path, actual_chunk=11):
                found, _ = probe.saved_cases(path, "dp4", names={wanted["case"]})
                self.assertEqual(set(found), {wanted["case"]})
                self.assertEqual(probe.load_case(found[wanted["case"]]), wanted)

    def test_selected_field_projection_skips_giant_unneeded_proof_and_preserves_rounds(self):
        import ep128_json_stream as streaming

        wanted = selected_case()
        raw = {"device_task_links": {"opaque": BIG_MARKER + "x" * (512*1024)},
               "rounds": wanted["rounds"], "case": wanted["case"], "rank": "dp4",
               "more_old_summary": {"opaque": BIG_MARKER + "y" * (128*1024)}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"case.json"
            path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8-sig")
            with guarded_source(path, actual_chunk=4093, prohibit_big_decode=True):
                projected = streaming.read_json(path, select_fields={"case", "rank", "rounds"})
            self.assertEqual(projected, {key: raw[key] for key in ("case", "rank", "rounds")})

    def test_nested_projection_preserves_every_selected_leaf_without_materializing_other_proof(self):
        import ep128_json_stream as streaming

        wanted = selected_case()
        wanted["device_task_links"]["unneeded_old_summary"] = {"opaque": BIG_MARKER + "x" * (512*1024)}
        selection = {"case": None, "rank": None, "device_task_links": {
            "device_tasks": {"task_key": None, "start_ns": None, "end_ns": None}, "links": None}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"case.json"
            path.write_text(json.dumps(wanted), encoding="utf-8")
            stats = {}
            with guarded_source(path, actual_chunk=31, prohibit_big_decode=True):
                projected = streaming.read_json(path, select_fields=selection, chunk_size=97, stats=stats)
            self.assertEqual(projected, {"case": wanted["case"], "rank": "dp4", "device_task_links": {
                "device_tasks": [{key: wanted["device_task_links"]["device_tasks"][0][key]
                                  for key in ("task_key", "start_ns", "end_ns")}],
                "links": wanted["device_task_links"]["links"]}})
            self.assertLessEqual(stats["max_buffer_bytes"], 97)

    def test_projected_parser_still_validates_tail_and_identity_key_duplicates(self):
        import ep128_json_stream as streaming

        invalid = ['{"case":"x","rank":"dp4","ignored":{"bad":"unterminated',
                   '{"case":"x","case":"other","rank":"dp4"}',
                   '{"case":"x","rank":"dp4","rank":"dp5"}']
        for body in invalid:
            with self.subTest(body=body), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/"case.json"
                path.write_text(body, encoding="utf-8")
                with guarded_source(path, actual_chunk=3), self.assertRaises(ValueError):
                    streaming.read_json(path, select_fields={"case", "rank"})

    def test_invalid_escapes_literals_and_numbers_in_skipped_proof_fail_closed(self):
        import ep128_json_stream as streaming

        invalid = ['"bad\\q"', '"bad\\u12x4"', '"bad\nline"', "01", "-01", "+1", "1.", ".1",
                   "1e", "1e+", "--1", "truefalse", "NaN", "Infinity", "-Infinity", "42garbage"]
        for token in invalid:
            with self.subTest(token=token), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/"case.json"
                path.write_text('{"ignored":' + token + ',"case":"one","rank":"dp4"}', encoding="utf-8")
                with self.assertRaises(ValueError):
                    streaming.iter_case_index(path, "dp4", chunk_size=2)
                with self.assertRaises(ValueError):
                    streaming.read_json(path, select_fields={"case", "rank"}, chunk_size=3)

    def test_invalid_utf8_is_rejected_even_in_an_unselected_string(self):
        import ep128_json_stream as streaming

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"case.json"
            path.write_bytes(b'{"ignored":"bad-\xff","case":"one","rank":"dp4"}')
            with self.assertRaises(UnicodeError):
                streaming.iter_case_index(path, "dp4", chunk_size=1)

    def test_reserved_cases_wrapper_requires_array_of_case_objects_and_no_trailing_garbage(self):
        import ep128_json_stream as streaming

        invalid = ['{"cases":null}', '{"cases":{}}', '{"cases":[null]}', '{"cases":[1]}',
                   '{"cases":[]}garbage', '{"cases":[],}', '[{"case":"one","rank":"dp4"}]']
        for raw in invalid:
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/"saved.json"
                path.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError):
                    streaming.iter_case_index(path, "dp4", chunk_size=5)

    def test_truncation_after_selected_case_still_fails_closed(self):
        wanted = selected_case()
        bodies = ['{"cases":[' + json.dumps(wanted),
                  '{"cases":[' + json.dumps(wanted) + '],"tail":{"unterminated":"hello',
                  '{"cases":[' + json.dumps(wanted) + ',{"device_task_links":{"opaque":"' + BIG_MARKER]
        for body in bodies:
            with self.subTest(tail=body[-30:]), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/"saved.json"
                path.write_text(body, encoding="utf-8")
                with guarded_source(path, actual_chunk=7), self.assertRaises((ValueError, UnicodeError)):
                    probe.saved_cases(path, "dp4")

    def test_duplicate_saved_case_and_duplicate_identity_keys_are_rejected(self):
        wanted = selected_case("one")
        cases = [json.dumps({"cases": [wanted, wanted]}),
                 '{"cases":[{"case":"one","rank":"dp4","case":"two"}]}',
                 '{"cases":[{"case":"one","rank":"dp4","rank":"dp5"}]}',
                 '{"cases":[],"cases":[' + json.dumps(wanted) + ']}']
        for raw in cases:
            with self.subTest(document=raw[:90]), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/"saved.json"
                path.write_text(raw, encoding="utf-8")
                with guarded_source(path, actual_chunk=11), self.assertRaises(ValueError):
                    probe.saved_cases(path, "dp4")

    def test_changed_case_or_rank_between_index_and_load_is_rejected(self):
        for change in ({"case": "different"}, {"rank": "dp5"}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/"saved.json"
                wanted = selected_case()
                path.write_text(json.dumps({"cases": [wanted]}), encoding="utf-8")
                found, _ = probe.saved_cases(path, "dp4")
                path.write_text(json.dumps({"cases": [{**wanted, **change}]}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    probe.load_case(found[wanted["case"]])

    def test_rank_filter_never_borrows_identically_named_other_rank_proof(self):
        wanted = selected_case(rank="dp4")
        wrong = selected_case(rank="dp5")
        wrong["device_task_links"]["source_events"][0]["name"] = "OTHER-RANK-SOURCE"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"saved.json"
            path.write_text(json.dumps({"cases": [wrong, wanted]}), encoding="utf-8")
            with guarded_source(path, actual_chunk=13):
                found, _ = probe.saved_cases(path, "dp4")
                self.assertEqual(set(found), {wanted["case"]})
                actual = probe.load_case(found[wanted["case"]])
            self.assertEqual(actual, wanted)


if __name__ == "__main__":
    unittest.main()
