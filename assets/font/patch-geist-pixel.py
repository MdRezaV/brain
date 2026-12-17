#!/usr/bin/env python3
"""Give the Geist Pixel fonts the family names they are asked for.

The Geist Pixel release ships every variant with the same typographic family
("Geist Pixel", name id 16) and only the legacy family name carries the
variant ("Geist Pixel Square", name id 1).

fontdb - the font database GPUI reads - prefers the typographic family and
only falls back to the legacy one when it is missing. So every variant is
registered under "Geist Pixel", and asking for "Geist Pixel Square" finds
nothing: the text silently falls back to the system font.

This rewrites the name table of each file so that the typographic family is
the variant name as well. Afterwards every variant is a family of its own,
"Geist Pixel Square" resolves, and the other four variants stay one line
away in the theme.

    python3 assets/font/patch-geist-pixel.py ~/.local/share/fonts/geist-pixel
"""
import struct
import sys
from pathlib import Path

NAME_ID_FAMILY = 1
NAME_ID_TYPO_FAMILY = 16
NAME_ID_TYPO_SUBFAMILY = 17

WINDOWS = 3


def read_tables(data):
    """The sfnt table directory, in the order the file keeps it."""
    num = struct.unpack(">H", data[4:6])[0]
    tables = []
    for i in range(num):
        off = 12 + i * 16
        tag = data[off : off + 4].decode("latin1")
        checksum, offset, length = struct.unpack(">III", data[off + 4 : off + 16])
        tables.append((tag, offset, length))
    return tables


def decode(platform, raw):
    if platform == WINDOWS:
        return raw.decode("utf-16-be")
    return raw.decode("latin1")


def encode(platform, text):
    if platform == WINDOWS:
        return text.encode("utf-16-be")
    return text.encode("latin1")


def parse_name(data):
    """The name records of a name table: (platform, encoding, language, id, text)."""
    count, storage = struct.unpack(">HH", data[2:6])
    records = []
    for i in range(count):
        off = 6 + i * 12
        platform, encoding, language, name_id, length, offset = struct.unpack(
            ">HHHHHH", data[off : off + 12]
        )
        raw = data[storage + offset : storage + offset + length]
        records.append((platform, encoding, language, name_id, decode(platform, raw)))
    return records


def build_name(records):
    """A name table with the same records, in a fresh string storage."""
    storage = b""
    records_out = b""
    for platform, encoding, language, name_id, text in records:
        raw = encode(platform, text)
        records_out += struct.pack(
            ">HHHHHH",
            platform,
            encoding,
            language,
            name_id,
            len(raw),
            len(storage),
        )
        storage += raw
        if len(storage) % 4:
            storage += b"\x00" * (4 - len(storage) % 4)
    return struct.pack(">HHH", 0, len(records), 6 + len(records_out)) + records_out + storage


def checksum(data):
    padded = data + b"\x00" * (-len(data) % 4)
    total = 0
    for i in range(0, len(padded), 4):
        total = (total + struct.unpack(">I", padded[i : i + 4])[0]) & 0xFFFFFFFF
    return total


def patch(path):
    data = path.read_bytes()
    tables = read_tables(data)
    names = next((t for t in tables if t[0] == "name"), None)
    if names is None:
        print(f"{path.name}: no name table, left alone")
        return False

    records = parse_name(data[names[1] : names[1] + names[2]])

    # the family of the file is the legacy name it already carries
    family = next(
        (text for p, e, l, i, text in records if i == NAME_ID_FAMILY and p == WINDOWS),
        None,
    )
    if family is None:
        print(f"{path.name}: no family name, left alone")
        return False

    changed = False
    patched = []
    for platform, encoding, language, name_id, text in records:
        if name_id == NAME_ID_TYPO_FAMILY:
            changed = changed or text != family
            text = family
        elif name_id == NAME_ID_TYPO_SUBFAMILY:
            changed = changed or text != "Regular"
            text = "Regular"
        patched.append((platform, encoding, language, name_id, text))

    if not changed:
        print(f"{path.name}: already patched")
        return False

    new_name = build_name(patched)

    # lay the tables out again, the name table being the one that changed
    body = bytearray()
    layout = []
    for tag, offset, length in tables:
        chunk = new_name if tag == "name" else data[offset : offset + length]
        start = len(body)
        body += chunk
        if len(body) % 4:
            body += b"\x00" * (4 - len(body) % 4)
        layout.append((tag, start, len(chunk), chunk))

    # the tables start after the header and the directory
    base = 12 + 16 * len(tables)

    out = bytearray(data[:12])
    for tag, offset, length, chunk in layout:
        out += struct.pack(
            ">4sIII",
            tag.encode("latin1"),
            checksum(chunk),
            base + offset,
            length,
        )
    out += body

    # the checksum of the whole file, with the adjustment field zeroed
    head = next(entry for entry in layout if entry[0] == "head")
    at = base + head[1] + 8
    out[at : at + 4] = b"\x00\x00\x00\x00"
    value = (0xB1B0AFBA - checksum(bytes(out))) & 0xFFFFFFFF
    out[at : at + 4] = struct.pack(">I", value)

    path.write_bytes(bytes(out))
    print(f"{path.name}: the family is now '{family}'")
    return True


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    for path in sorted(folder.glob("*.ttf")):
        patch(path)


if __name__ == "__main__":
    main()
