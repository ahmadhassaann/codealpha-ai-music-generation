"""Read melodic MIDI note onsets and write single-track melody files."""

import struct
from pathlib import Path


def read_vlq(data, position):
    value = 0
    for _ in range(4):
        byte = data[position]
        position += 1
        value = (value << 7) | (byte & 127)
        if byte < 128:
            return value, position
    raise ValueError("Invalid MIDI variable-length number")


def vlq(value):
    result = [value & 127]
    value >>= 7
    while value:
        result.insert(0, (value & 127) | 128)
        value >>= 7
    return bytes(result)


def track_notes(track):
    notes = []
    position, tick, running = 0, 0, None
    while position < len(track):
        delta, position = read_vlq(track, position)
        tick += delta
        status = track[position]
        if status >= 128:
            position += 1
            running = status if status < 240 else None
        elif running is not None:
            status = running
        else:
            raise ValueError("Missing MIDI event status")

        if status == 255:
            event_type = track[position]
            length, position = read_vlq(track, position + 1)
            position += length
            if event_type == 47:
                break
        elif status in (240, 247):
            length, position = read_vlq(track, position)
            position += length
        elif status < 240:
            event = status & 240
            width = 1 if event in (192, 208) else 2
            if position + width > len(track):
                raise ValueError("Truncated MIDI event")
            if event == 144 and (status & 15) != 9 and track[position + 1] > 0:
                notes.append((tick, track[position]))
            position += width
        else:
            raise ValueError("Unsupported MIDI event status")
    return notes


def read_melody(path):
    data = Path(path).read_bytes()
    try:
        if len(data) < 14 or data[:4] != b"MThd":
            raise ValueError("Missing MIDI header")
        header_size, format_number, track_count = struct.unpack_from(">IHH", data, 4)
        if header_size < 6 or format_number not in (0, 1):
            raise ValueError("Expected a MIDI format 0 or 1 file")
        position = 8 + header_size
        tracks = []
        while position < len(data) and len(tracks) < track_count:
            kind, length = struct.unpack_from(">4sI", data, position)
            position += 8
            if position + length > len(data):
                raise ValueError("Truncated MIDI chunk")
            if kind == b"MTrk":
                tracks.append(track_notes(data[position:position + length]))
            position += length
        if len(tracks) != track_count:
            raise ValueError("Missing MIDI tracks")
        # Choose the busiest non-drum track and take the highest pitch in each chord.
        onsets = {}
        for tick, pitch in max(tracks, key=len, default=[]):
            onsets[tick] = max(pitch, onsets.get(tick, 0))
        return [onsets[tick] for tick in sorted(onsets)]
    except (IndexError, struct.error, ValueError) as error:
        raise ValueError(f"{path}: invalid or unsupported MIDI ({error})") from error


def write_melody(path, notes, bpm):
    ticks_per_beat = 480
    tempo = round(60_000_000 / bpm)
    events = bytearray(b"\x00\xff\x51\x03" + tempo.to_bytes(3, "big"))
    events.extend(b"\x00\xc0\x00")
    gap = 0
    for pitch in notes:
        events.extend(vlq(gap) + bytes([144, pitch, 88]))
        events.extend(vlq(200) + bytes([128, pitch, 0]))
        gap = 40
    events.extend(vlq(gap) + b"\xff\x2f\x00")
    header = struct.pack(">4sIHHH", b"MThd", 6, 0, 1, ticks_per_beat)
    track = struct.pack(">4sI", b"MTrk", len(events))
    Path(path).write_bytes(header + track + events)
