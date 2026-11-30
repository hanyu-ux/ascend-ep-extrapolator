"""Bounded-input JSON reading and exact saved-case byte-range indexing.

Indexing never decodes a case/proof tree or an unselected string. Selected
objects are built one value at a time, without first reading an entire file
into a second UTF-8/Unicode buffer. No optional JSON packages are required.
"""

import codecs
import hashlib
import json
import math
from pathlib import Path
import re
import time

import profile_ep128 as core


DEFAULT_CHUNK_SIZE = 256 * 1024
_SPECIAL = re.compile(rb'["\\\x00-\x1f]')
_WHITESPACE = re.compile(rb'[ \t\r\n]*')
_NUMBER = re.compile(rb'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z')
_TOKEN = re.compile(rb'[^,\]} \t\r\n]+')
_WS = b' \t\r\n'


def _stamp(path):
    info = core._io_path(path).stat()
    return info.st_size, info.st_mtime_ns


class StreamingJSONReader:
    def __init__(self, path, *, chunk_size=None, start=0, end=None, stats=None, progress=None):
        size = DEFAULT_CHUNK_SIZE if chunk_size is None else chunk_size
        if type(size) is not int or size < 1:
            raise ValueError("JSON chunk_size must be a positive integer")
        self.path = core._source_path(path)
        self.before = _stamp(self.path)
        self.stream = core._io_path(self.path).open("rb")
        self.stream.seek(start)
        self.chunk_size, self.limit = size, end
        self.buffer, self.position, self.base = b'', 0, start
        self.eof = False
        self.decoder = codecs.getincrementaldecoder('utf-8-sig' if start == 0 else 'utf-8')()
        self.digest = hashlib.sha256()
        self.stats = stats if stats is not None else {}
        self.stats.update(bytes_read=0, max_buffer_bytes=0, read_calls=0)
        self.progress, self.last_report = progress, time.monotonic()
        self.beginning = start == 0

    def close(self):
        self.stream.close()

    def tell(self):
        return self.base + self.position

    def _fill(self):
        if self.eof:
            return False
        self.base += self.position
        self.buffer = self.buffer[self.position:]
        self.position = 0
        amount = self.chunk_size if self.limit is None else min(self.chunk_size, self.limit-self.base-len(self.buffer))
        chunk = self.stream.read(amount) if amount > 0 else b''
        self.stats['read_calls'] += 1
        self.stats['bytes_read'] += len(chunk)
        self.digest.update(chunk)
        self.eof = not chunk
        # Validation is incremental, including split UTF-8 and BOM sequences.
        self.decoder.decode(chunk, final=self.eof)
        self.buffer += chunk
        self.stats['max_buffer_bytes'] = max(self.stats['max_buffer_bytes'], len(self.buffer))
        if self.progress and time.monotonic()-self.last_report >= 5:
            self.progress("Saved JSON index: " + format(self.stats['bytes_read']/1048576, '.1f') + " MiB read")
            self.last_report = time.monotonic()
        return bool(chunk)

    def peek(self):
        while self.position == len(self.buffer):
            if not self._fill():
                return None
        return self.buffer[self.position]

    def take(self):
        value = self.peek()
        if value is None:
            raise ValueError("Invalid or truncated saved JSON")
        self.position += 1
        return value

    def begin(self):
        if self.beginning:
            self.beginning = False
            if self.peek() == 0xef:
                if bytes(self.take() for _ in range(3)) != b'\xef\xbb\xbf':
                    raise ValueError("Invalid JSON BOM")
        self.whitespace()

    def whitespace(self):
        while self.peek() is not None:
            stop = _WHITESPACE.match(self.buffer, self.position).end()
            self.position = stop
            if stop < len(self.buffer):
                return

    def expect(self, token):
        self.whitespace()
        if self.take() != ord(token):
            raise ValueError("Invalid saved JSON; expected " + repr(token))

    def string(self, keep=True):
        if self.take() != 34:
            raise ValueError("Expected a JSON string")
        chunks = [b'"'] if keep else None
        while True:
            if self.peek() is None:
                raise ValueError("Truncated saved JSON string")
            match = _SPECIAL.search(self.buffer, self.position)
            stop = match.start() if match else len(self.buffer)
            if keep:
                chunks.append(self.buffer[self.position:stop])
            self.position = stop
            if match is None:
                continue
            char = self.take()
            if char < 32:
                raise ValueError("Invalid control character in saved JSON string")
            if keep:
                chunks.append(bytes([char]))
            if char == 34:
                return json.loads(b''.join(chunks)) if keep else None
            escaped = self.take()
            if keep:
                chunks.append(bytes([escaped]))
            if escaped == ord('u'):
                digits = bytes(self.take() for _ in range(4))
                if any(char not in b'0123456789abcdefABCDEF' for char in digits):
                    raise ValueError("Invalid Unicode escape in saved JSON")
                if keep:
                    chunks.append(digits)
            elif escaped not in b'"\\/bfnrt':
                raise ValueError("Invalid escape in saved JSON string")

    def primitive(self, keep):
        # Read through the delimiter before decoding. raw_decode on a chunk
        # containing only the first digit would silently truncate epoch IDs.
        chunks, length = [], 0
        while self.peek() is not None:
            if self.buffer[self.position] in b',]} \t\r\n':
                break
            match = _TOKEN.match(self.buffer, self.position)
            if match is None:
                raise ValueError("Invalid saved JSON primitive")
            piece = self.buffer[self.position:match.end()]
            length += len(piece)
            if length > 1048576:
                raise ValueError("Invalid oversized saved JSON number/literal")
            chunks.append(piece)
            self.position = match.end()
        token = b''.join(chunks)
        if token not in (b'true', b'false', b'null') and not _NUMBER.fullmatch(token):
            raise ValueError("Invalid saved JSON number/literal")
        if not keep:
            return None
        value = json.loads(token)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Non-finite saved JSON number")
        return value

    def value(self, keep=True, selection=None, depth=0):
        if depth > 512:
            raise ValueError("Saved JSON nesting exceeds supported depth")
        self.whitespace()
        first = self.peek()
        if first is None:
            raise ValueError("Truncated saved JSON value")
        if first == 34:
            return self.string(keep)
        if first == 123:
            self.position += 1
            result = {} if keep else None
            seen = set() if keep else None
            self.whitespace()
            if self.peek() == 125:
                self.position += 1
                return result
            while True:
                self.whitespace()
                key = self.string(keep)
                if keep:
                    if key in seen:
                        raise ValueError("Duplicate saved JSON object key: " + key)
                    seen.add(key)
                self.expect(':')
                retain = keep and (selection is None or key in selection)
                child_selection = selection.get(key) if retain and isinstance(selection, dict) else None
                item = self.value(retain, child_selection, depth+1)
                if retain:
                    result[key] = item
                self.whitespace()
                stop = self.take()
                if stop == 125:
                    return result
                if stop != 44:
                    raise ValueError("Invalid saved JSON object separator")
        if first == 91:
            self.position += 1
            result = [] if keep else None
            self.whitespace()
            if self.peek() == 93:
                self.position += 1
                return result
            while True:
                item = self.value(keep, selection, depth+1)
                if keep:
                    result.append(item)
                self.whitespace()
                stop = self.take()
                if stop == 93:
                    return result
                if stop != 44:
                    raise ValueError("Invalid saved JSON array separator")
        return self.primitive(keep)

    def finish(self):
        self.whitespace()
        if self.peek() is not None:
            raise ValueError("Unexpected trailing saved JSON data")
        if _stamp(self.path) != self.before:
            raise ValueError("Saved JSON changed during streaming read")
        self.stats['sha256'] = self.digest.hexdigest()


def read_json(path, *, start=0, end=None, select_fields=None, chunk_size=None, stats=None):
    reader = StreamingJSONReader(path, chunk_size=chunk_size, start=start, end=end, stats=stats)
    try:
        reader.begin()
        value = reader.value(selection=select_fields)
        reader.finish()
        return value
    finally:
        reader.close()


def iter_case_index(path, rank, names=None, *, chunk_size=None, stats=None, progress=None):
    """Return small refs after validating the entire saved JSON through EOF.

    Case/rank headers may follow arbitrarily large proof fields. Only direct
    members of the top-level cases array (or a standalone case) are indexed;
    nested lookalike keys cannot supply identities. Byte offsets include the
    complete original case, so later selection never crops evidence.
    """
    reader = StreamingJSONReader(path, chunk_size=chunk_size, stats=stats, progress=progress)
    wanted = set(names) if names is not None else None
    found, seen_names = {}, set()

    def accept(header, start, end):
        if header.get('rank') != rank:
            return
        name = header.get('case')
        if not isinstance(name, str) or not name or name in seen_names:
            raise ValueError("Duplicate or invalid saved case identity")
        seen_names.add(name)
        if wanted is None or name in wanted:
            found[name] = {'path': str(reader.path), 'single_case': False,
                           'stream_range': [start, end], 'case_name': name, 'rank': rank,
                           'source_stamp': list(reader.before), 'inline': None}

    def case_object():
        reader.whitespace()
        start = reader.tell()
        reader.expect('{')
        header, keys = {}, set()
        reader.whitespace()
        if reader.peek() == 125:
            reader.position += 1
            return
        while True:
            reader.whitespace()
            key = reader.string()
            if key in keys:
                raise ValueError("Duplicate saved case key: " + key)
            keys.add(key)
            reader.expect(':')
            if key in ('case', 'rank'):
                header[key] = reader.value()
            else:
                reader.value(False)
            reader.whitespace()
            stop = reader.take()
            if stop == 125:
                accept(header, start, reader.tell())
                return
            if stop != 44:
                raise ValueError("Invalid saved case separator")

    try:
        reader.begin()
        root_start = reader.tell()
        reader.expect('{')
        root_header, root_keys, array_seen = {}, set(), False
        reader.whitespace()
        if reader.peek() == 125:
            reader.position += 1
        else:
            while True:
                reader.whitespace()
                key = reader.string()
                if key in root_keys:
                    raise ValueError("Duplicate saved JSON wrapper key: " + key)
                root_keys.add(key)
                reader.expect(':')
                if key == 'cases':
                    array_seen = True
                    reader.expect('[')
                    reader.whitespace()
                    if reader.peek() == 93:
                        reader.position += 1
                    else:
                        while True:
                            case_object()
                            reader.whitespace()
                            stop = reader.take()
                            if stop == 93:
                                break
                            if stop != 44:
                                raise ValueError("Invalid saved cases array separator")
                elif key in ('case', 'rank'):
                    root_header[key] = reader.value()
                else:
                    reader.value(False)
                reader.whitespace()
                stop = reader.take()
                if stop == 125:
                    break
                if stop != 44:
                    raise ValueError("Invalid saved JSON wrapper separator")
        root_end = reader.tell()
        if not array_seen:
            accept(root_header, root_start, root_end)
        reader.finish()
        for reference in found.values():
            reference.update(source_sha256=reader.stats['sha256'], single_case=not array_seen)
        return found
    finally:
        reader.close()
