"""One-copy, lossless gzip packets for a selected device/Host round.

The fallback codec interns repeated strings and containers and represents epoch
nanoseconds as exact integer deltas. It never samples records, clips endpoints,
changes nanosecond types, or emits multiple parts.
"""

import base64
import binascii
import gzip
import hashlib
import json
import struct


SCHEMA = "u_device_engine_round_gzip_base64_v1"
DICTIONARY_CODEC = "dictionary_epoch_pool_v1"


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _validate_payload(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError("Share payload object keys must be strings")
            _validate_payload(child)
    elif isinstance(value, list):
        for child in value:
            _validate_payload(child)
    elif value is not None and type(value) not in (str, bool, int, float):
        raise ValueError("Share payload must contain JSON values only")


def _origin(value):
    if isinstance(value, dict):
        candidate = value.get("origin_ns")
        if type(candidate) is int:
            return candidate
        if isinstance(candidate, str):
            try:
                number = int(candidate)
                if str(number) == candidate:
                    return number
            except ValueError:
                pass
        for child in value.values():
            found = _origin(child)
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for child in value:
            found = _origin(child)
            if found is not None:
                return found
    return None


def _signature(value):
    # Python equality merges True/1 and 1/1.0. Pool keys must preserve types,
    # including negative zero, even though JSON value equality is looser.
    if value is None:
        return ("null",)
    if type(value) is bool:
        return ("bool", value)
    if type(value) is int:
        return ("int", value)
    if type(value) is float:
        return ("float", struct.pack("!d", value))
    raise ValueError("Invalid single-round container value")


def _dictionary_pack(payload):
    origin = _origin(payload)
    origin = 0 if origin is None else origin
    strings, string_ids, schemas, schema_ids, containers, container_ids = [], {}, [], {}, [], {}

    def string_id(value):
        if value not in string_ids:
            string_ids[value] = len(strings)
            strings.append(value)
        return string_ids[value]

    def schema_id(schema):
        key = tuple(schema)
        if key not in schema_ids:
            schema_ids[key] = len(schemas)
            schemas.append(schema)
        return schema_ids[key]

    def container(kind, descriptor, values):
        # Type descriptors live in schemas, rather than repeating a tag around
        # every timestamp/reference. This substantially improves gzip locality.
        signature = (kind, tuple(descriptor) if isinstance(descriptor, list) else descriptor,
                     tuple(_signature(child) for child in values))
        if signature in container_ids:
            return 7, container_ids[signature]
        index = len(containers)
        container_ids[signature] = index
        containers.append([kind, descriptor, values])
        return 7, index

    def visit(value, key=""):
        if isinstance(value, dict):
            schema, values = [], []
            for name, child in value.items():
                if not isinstance(name, str):
                    raise ValueError("Share payload object keys must be strings")
                tag, encoded = visit(child, name)
                schema.extend((string_id(name), tag))
                values.append(encoded)
            return container(0, schema_id(schema), values)
        if isinstance(value, (list, tuple)):
            encoded = [visit(child) for child in value]
            tags, values = [item[0] for item in encoded], [item[1] for item in encoded]
            if not tags or all(tag == tags[0] for tag in tags):
                return container(1, tags[0] if tags else 0, values)
            return container(2, tags, values)
        if key.endswith("_ns") and type(value) in (str, int):
            try:
                number = int(value)
                canonical = str(number)
                delta = number - origin
                if (type(value) is int or value == canonical) and len(str(delta)) < len(canonical):
                    return (5 if type(value) is int else 6), delta
            except ValueError:
                pass
        if isinstance(value, str):
            try:
                number = int(value)
                if str(number) == value:
                    return 8, number
            except ValueError:
                pass
            return 4, string_id(value)
        if value is None:
            return 0, None
        if type(value) is bool:
            return 1, value
        if type(value) is int:
            return 2, value
        if type(value) is float:
            return 3, value
        raise ValueError("Share payload must contain JSON values only")

    root = visit(payload)
    return {"version": 1, "origin_ns": str(origin), "strings": strings, "schemas": schemas,
            "containers": containers, "root": root}


def _dictionary_unpack(packed):
    if not isinstance(packed, dict) or packed.get("version") != 1:
        raise ValueError("Invalid single-round dictionary codec version")
    origin = int(packed["origin_ns"])
    strings, schemas, containers = packed["strings"], packed["schemas"], packed["containers"]
    if (not isinstance(strings, list) or any(not isinstance(value, str) for value in strings)
            or not isinstance(schemas, list) or not isinstance(containers, list)):
        raise ValueError("Invalid single-round dictionary tables")
    restored = []

    def reference(values, index):
        if type(index) is not int or index < 0 or index >= len(values):
            raise ValueError("Invalid single-round dictionary reference")
        return values[index]

    def visit(tag, value):
        if type(tag) is not int:
            raise ValueError("Invalid single-round dictionary type")
        if (tag == 0 and value is None or tag == 1 and type(value) is bool
                or tag == 2 and type(value) is int or tag == 3 and type(value) is float):
            return value
        if tag == 4:
            return reference(strings, value)
        if tag in (5, 6, 8) and type(value) is int:
            return origin + value if tag == 5 else str(origin + value) if tag == 6 else str(value)
        if tag == 7:
            return reference(restored, value)
        raise ValueError("Invalid single-round dictionary value")

    # Containers are postorder: references only point to prior nodes. Typed
    # schemas preserve bool/int/float and original epoch str/int distinctions.
    for node in containers:
        if not isinstance(node, list) or len(node) != 3 or type(node[0]) is not int or not isinstance(node[2], list):
            raise ValueError("Invalid single-round dictionary container")
        kind, descriptor, values = node
        if kind == 0:
            schema = reference(schemas, descriptor)
            if not isinstance(schema, list) or len(schema) != len(values)*2:
                raise ValueError("Invalid single-round dictionary schema")
            result = {}
            for index, value in enumerate(values):
                key = reference(strings, schema[2*index])
                if key in result:
                    raise ValueError("Duplicate single-round dictionary key")
                result[key] = visit(schema[2*index+1], value)
            restored.append(result)
        elif kind == 1:
            restored.append([visit(descriptor, value) for value in values])
        elif kind == 2 and isinstance(descriptor, list) and len(descriptor) == len(values):
            restored.append([visit(tag, value) for tag, value in zip(descriptor, values)])
        else:
            raise ValueError("Invalid single-round dictionary container")
    root = packed["root"]
    if not isinstance(root, list) or len(root) != 2:
        raise ValueError("Invalid single-round dictionary root")
    return visit(*root)


def _dictionary_bytes(packed):
    """Encode typed schema columns without decimal/punctuation overhead."""
    result = bytearray(b"UERS\x01")

    def unsigned(value):
        if type(value) is not int or value < 0:
            raise ValueError("Invalid unsigned single-round codec value")
        while value >= 128:
            result.append((value & 127) | 128)
            value >>= 7
        result.append(value)

    def signed(value):
        unsigned(2*value if value >= 0 else -2*value-1)

    def typed(tag, value, previous=0):
        if tag == 0:
            return
        if tag == 1:
            result.append(int(value))
        elif tag in (2, 4, 5, 6, 7, 8):
            signed(value-previous)
        elif tag == 3:
            result.extend(struct.pack("!d", value))
        else:
            raise ValueError("Invalid single-round codec type")

    signed(int(packed["origin_ns"]))
    unsigned(len(packed["strings"]))
    for value in packed["strings"]:
        encoded = value.encode("utf-8")
        unsigned(len(encoded))
        result.extend(encoded)
    unsigned(len(packed["schemas"]))
    for schema in packed["schemas"]:
        unsigned(len(schema))
        for value in schema:
            unsigned(value)
    unsigned(len(packed["containers"]))
    previous_rows = {}
    for kind, descriptor, values in packed["containers"]:
        result.append(kind)
        if kind in (0, 1):
            unsigned(descriptor)
        else:
            unsigned(len(descriptor))
            result.extend(descriptor)
        unsigned(len(values))
        tags = packed["schemas"][descriptor][1::2] if kind == 0 else [descriptor]*len(values) if kind == 1 else descriptor
        previous = previous_rows.setdefault(descriptor, [0]*len(values)) if kind == 0 else {}
        for index, (tag, value) in enumerate(zip(tags, values)):
            numeric = tag in (2, 4, 5, 6, 7, 8)
            key = index if kind == 0 else tag
            baseline = previous[key] if kind == 0 else previous.get(key, 0)
            typed(tag, value, baseline if numeric else 0)
            if numeric:
                previous[key] = value
    tag, value = packed["root"]
    result.append(tag)
    typed(tag, value)
    return bytes(result)


def _dictionary_from_bytes(data):
    if not data.startswith(b"UERS\x01"):
        raise ValueError("Invalid single-round binary codec header")
    position = 5

    def take(size):
        nonlocal position
        if size < 0 or position + size > len(data):
            raise ValueError("Truncated single-round binary codec")
        result = data[position:position+size]
        position += size
        return result

    def byte():
        return take(1)[0]

    def unsigned():
        result, shift = 0, 0
        while True:
            value = byte()
            result |= (value & 127) << shift
            if value < 128:
                return result
            shift += 7

    def signed():
        value = unsigned()
        return value//2 if value % 2 == 0 else -(value//2)-1

    def typed(tag, previous=0):
        if tag == 0:
            return None
        if tag == 1:
            value = byte()
            if value > 1:
                raise ValueError("Invalid single-round binary boolean")
            return bool(value)
        if tag in (2, 4, 5, 6, 7, 8):
            return signed()+previous
        if tag == 3:
            return struct.unpack("!d", take(8))[0]
        raise ValueError("Invalid single-round binary type")

    origin = signed()
    strings = [take(unsigned()).decode("utf-8") for _ in range(unsigned())]
    schemas = [[unsigned() for _ in range(unsigned())] for _ in range(unsigned())]
    containers, previous_rows = [], {}
    for _ in range(unsigned()):
        kind = byte()
        if kind in (0, 1):
            descriptor = unsigned()
        elif kind == 2:
            descriptor = list(take(unsigned()))
        else:
            raise ValueError("Invalid single-round binary container")
        count = unsigned()
        if kind == 0:
            if descriptor >= len(schemas) or len(schemas[descriptor]) != count*2:
                raise ValueError("Invalid single-round binary schema")
            tags = schemas[descriptor][1::2]
        elif kind == 1:
            tags = [descriptor]*count
        elif len(descriptor) == count:
            tags = descriptor
        else:
            raise ValueError("Invalid single-round binary list")
        previous = previous_rows.setdefault(descriptor, [0]*count) if kind == 0 else {}
        values = []
        for index, tag in enumerate(tags):
            numeric = tag in (2, 4, 5, 6, 7, 8)
            key = index if kind == 0 else tag
            baseline = previous[key] if kind == 0 else previous.get(key, 0)
            value = typed(tag, baseline if numeric else 0)
            values.append(value)
            if numeric:
                previous[key] = value
        containers.append([kind, descriptor, values])
    root_tag = byte()
    root = [root_tag, typed(root_tag)]
    if position != len(data):
        raise ValueError("Trailing single-round binary codec data")
    return {"version": 1, "origin_ns": str(origin), "strings": strings, "schemas": schemas,
            "containers": containers, "root": root}


def _packet(raw, encoded, codec):
    compressed = gzip.compress(encoded, compresslevel=9, mtime=0)
    envelope = {"schema": SCHEMA, "encoding": "gzip+base64", "codec": codec,
                "part": 1, "parts": 1, "truncated": False, "end": True,
                "raw_bytes": len(raw), "raw_sha256": _sha(raw),
                "gzip_bytes": len(compressed), "gzip_sha256": _sha(compressed),
                "data_base64": base64.b64encode(compressed).decode("ascii")}
    if codec != "json":
        envelope.update(codec_bytes=len(encoded), codec_sha256=_sha(encoded))
    return json.dumps(envelope, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii") + b"\n"


def encode_packet(payload, max_packet_bytes=61440):
    """Return exactly one ASCII JSON envelope, or fail without dropping data."""
    if type(max_packet_bytes) is not int or max_packet_bytes < 1:
        raise ValueError("single packet byte limit must be a positive integer")
    _validate_payload(payload)
    raw = _json_bytes(payload)
    plain = _packet(raw, raw, "json")
    if len(plain) <= max_packet_bytes:
        return plain
    compact = _packet(raw, _dictionary_bytes(_dictionary_pack(payload)), DICTIONARY_CODEC)
    best = min((plain, compact), key=len)
    if len(best) > max_packet_bytes:
        raise ValueError("single packet exceeds limit: measured bytes=" + str(len(best))
                         + ", limit=" + str(max_packet_bytes) + "; no truncation or parts were written")
    return best


def decode_packet(blob):
    """Verify lengths, gzip CRC and SHA256 before restoring the exact payload."""
    try:
        if isinstance(blob, bytes):
            blob = blob.decode("ascii")
        envelope = json.loads(blob)
        if (not isinstance(envelope, dict) or envelope.get("schema") != SCHEMA
                or envelope.get("encoding") != "gzip+base64" or envelope.get("part") != 1
                or envelope.get("parts") != 1 or envelope.get("truncated") is not False
                or envelope.get("end") is not True):
            raise ValueError("Invalid single-round packet envelope")
        compressed = base64.b64decode(envelope["data_base64"], validate=True)
        if len(compressed) != envelope["gzip_bytes"] or _sha(compressed) != envelope["gzip_sha256"]:
            raise ValueError("Single-round packet gzip length/SHA256 mismatch")
        encoded = gzip.decompress(compressed)
        if envelope["codec"] == "json":
            raw = encoded
            result = json.loads(raw)
        elif envelope["codec"] == DICTIONARY_CODEC:
            if len(encoded) != envelope["codec_bytes"] or _sha(encoded) != envelope["codec_sha256"]:
                raise ValueError("Single-round packet codec length/SHA256 mismatch")
            result = _dictionary_unpack(_dictionary_from_bytes(encoded))
            raw = _json_bytes(result)
        else:
            raise ValueError("Unsupported single-round packet codec")
        if len(raw) != envelope["raw_bytes"] or _sha(raw) != envelope["raw_sha256"]:
            raise ValueError("Single-round packet raw length/SHA256 mismatch")
        return result
    except (KeyError, TypeError, UnicodeError, json.JSONDecodeError, OSError, binascii.Error, OverflowError) as error:
        raise ValueError("Invalid single-round packet: " + str(error)) from error
