"""Packets preserve exact evidence and fail rather than crop an oversized round."""

import base64
from copy import deepcopy
import gzip
import hashlib
import json
import random
import struct
import unittest

import ep128_device_engine_share_codec as codec


EPOCH = 1795093535113163411


def payload(count=2000):
    randomizer = random.Random(26)
    tasks = []
    for index in range(count):
        start = EPOCH + index*15000 + randomizer.randrange(1000)
        duration = 0 if index % 37 == 0 else randomizer.randrange(1, 14000)
        tasks.append({"task_key": "csv:" + str(index+1), "source_kind": "KERNEL_CSV",
                      "csv_row_index": index+1, "trace_event_index": 80000+index,
                      "name": "metadata" if index % 3 else "unknown control marker",
                      "engine_classification": "AICPU" if index % 3 else "UNKNOWN",
                      "start_ns": str(start), "end_ns": str(start+duration),
                      "duration_ns": duration, "device_id": "4", "stream_id": "31",
                      "task_id": str(500000+index), "model_id": "17",
                      "engine_evidence": [{"source": "CSV", "field": "Task Type", "value": "AI_CPU"}]*7})
    tasks.append({"task_key": "trace:late", "source_kind": "TRACE_ONLY", "trace_event_index": 999999,
                  "name": "async late task", "engine_classification": "CONTROL", "start_ns": EPOCH+90000000,
                  "end_ns": EPOCH+90000001, "duration_ns": 1, "native_id": "0000123"})
    return {"schema": "u_device_engine_round_v1", "cases": [{"case": "bs2-s7", "rank": "dp4", "bs": 2, "S": 7,
            "rounds": [{"round_id": "hc-26", "origin_ns": str(EPOCH), "start_ns": EPOCH,
                        "end_ns": str(EPOCH+31969495)}], "tasks": tasks,
            "cpu": [{"name": "准备输入😀", "start_ns": str(EPOCH-100), "end_ns": EPOCH+100}],
            "types": [False, 0, True, 1, 1.0, -0.0, 0.0, "01", "-0", "1", None,
                      2**100, -2**100, 1.25e-200, {"start_ns": str(EPOCH-123456789), "end_ns": EPOCH+123}]}]}


def envelope_bytes(record):
    return json.dumps(record, ensure_ascii=True, separators=(",", ":")).encode("ascii")+b"\n"


class DeviceEngineShareCodecTests(unittest.TestCase):
    def test_small_json_packet_is_ascii_single_complete_part_and_lossless(self):
        value = payload(1)
        original = deepcopy(value)
        packet = codec.encode_packet(value)
        packet.decode("ascii")
        envelope = json.loads(packet)
        self.assertEqual(envelope["codec"], "json")
        self.assertEqual((envelope["part"], envelope["parts"], envelope["truncated"], envelope["end"]), (1, 1, False, True))
        self.assertTrue(packet.endswith(b"\n"))
        self.assertEqual(codec.decode_packet(packet), value)
        self.assertEqual(codec.decode_packet(packet.decode("ascii")), value)
        self.assertEqual(value, original)

    def test_dictionary_binary_roundtrip_preserves_types_and_pool_does_not_merge_bool_int_or_zero_sign(self):
        value = payload(10)
        packed = codec._dictionary_pack(value)
        restored = codec._dictionary_unpack(codec._dictionary_from_bytes(codec._dictionary_bytes(packed)))
        self.assertEqual(restored, value)
        original_types = value["cases"][0]["types"]
        actual_types = restored["cases"][0]["types"]
        self.assertEqual([type(item) for item in actual_types], [type(item) for item in original_types])
        self.assertEqual(struct.pack("!d", actual_types[5]), struct.pack("!d", -0.0))
        self.assertEqual(struct.pack("!d", actual_types[6]), struct.pack("!d", 0.0))
        rows = [{"value": item} for item in (False, 0, True, 1, 1.0, -0.0, 0.0)]
        decoded = codec._dictionary_unpack(codec._dictionary_from_bytes(codec._dictionary_bytes(codec._dictionary_pack(rows))))
        self.assertEqual([type(item["value"]) for item in decoded], [type(item["value"]) for item in rows])
        self.assertEqual(struct.pack("!d", decoded[5]["value"]), struct.pack("!d", -0.0))

    def test_two_thousand_tasks_fit_without_dropping_zero_unknown_or_late_tasks(self):
        value = payload()
        raw = codec._json_bytes(value)
        plain = codec._packet(raw, raw, "json")
        custom = codec._packet(raw, codec._dictionary_bytes(codec._dictionary_pack(value)), codec.DICTIONARY_CODEC)
        self.assertLess(len(custom), len(plain))
        limit = min(61440, (len(custom)+len(plain))//2)
        packet = codec.encode_packet(value, limit)
        self.assertLessEqual(len(packet), limit)
        self.assertEqual(json.loads(packet)["codec"], codec.DICTIONARY_CODEC)
        decoded = codec.decode_packet(packet)
        self.assertEqual(decoded, value)
        tasks = decoded["cases"][0]["tasks"]
        self.assertEqual(len(tasks), 2001)
        self.assertTrue(any(task["duration_ns"] == 0 for task in tasks))
        self.assertTrue(any(task["engine_classification"] == "UNKNOWN" for task in tasks))
        self.assertEqual(tasks[-1]["start_ns"], EPOCH+90000000)
        self.assertEqual(tasks[-1]["native_id"], "0000123")

    def test_all_integrity_layers_reject_corruption_and_gzip_crc_is_checked(self):
        value = payload(2)
        record = json.loads(codec.encode_packet(value))
        for key in ("gzip_bytes", "raw_bytes"):
            altered = {**record, key: record[key]+1}
            with self.subTest(key=key), self.assertRaises(ValueError):
                codec.decode_packet(envelope_bytes(altered))
        for key in ("gzip_sha256", "raw_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                codec.decode_packet(envelope_bytes({**record, key: "0"*64}))
        corrupted = bytearray(base64.b64decode(record["data_base64"]))
        corrupted[-8] ^= 1
        record.update(data_base64=base64.b64encode(corrupted).decode("ascii"),
                      gzip_sha256=hashlib.sha256(corrupted).hexdigest())
        with self.assertRaisesRegex(ValueError, "CRC|gzip"):
            codec.decode_packet(envelope_bytes(record))
        raw = codec._json_bytes(value)
        custom = json.loads(codec._packet(raw, codec._dictionary_bytes(codec._dictionary_pack(value)), codec.DICTIONARY_CODEC))
        for key in ("codec_bytes", "codec_sha256"):
            altered = {**custom, key: custom[key]+1 if key == "codec_bytes" else "0"*64}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "codec"):
                codec.decode_packet(envelope_bytes(altered))

    def test_oversize_fails_with_measured_bytes_and_does_not_change_payload(self):
        value = {"random": base64.b64encode(random.Random(55).randbytes(70000)).decode("ascii")}
        original = deepcopy(value)
        with self.assertRaisesRegex(ValueError, "single.*measured bytes=.*limit=61440"):
            codec.encode_packet(value)
        self.assertEqual(value, original)

    def test_invalid_envelopes_binary_references_and_non_json_input_fail(self):
        record = json.loads(codec.encode_packet({"a": 1}))
        for values in ({"parts": 2}, {"truncated": True}, {"end": False}, {"codec": "unknown"}, {"data_base64": "!"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                codec.decode_packet(envelope_bytes({**record, **values}))
        packed = codec._dictionary_pack({"a": []})
        packed["root"] = [7, 99999]
        with self.assertRaises(ValueError):
            codec._dictionary_unpack(packed)
        with self.assertRaisesRegex(ValueError, "Truncated"):
            codec._dictionary_from_bytes(b"UERS\x01\x80")
        for value in ({1: "non-string-key"}, {"tuple": (1, 2)}, {"nan": float("nan")}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                codec.encode_packet(value)
        for limit in (True, 0, -1, "61440"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                codec.encode_packet({}, limit)


if __name__ == "__main__":
    unittest.main()
