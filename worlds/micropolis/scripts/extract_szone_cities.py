#!/usr/bin/env -S uv run python3
"""Extract the SimCity Classic cities on the SZONE CD-ROM (https://archive.org/details/SZONE/) as Micropolis .cty files.

The CD's CTY/*.CT_ files are SZDD-compressed (MS-DOS COMPRESS/EXPAND.EXE); each expands to a
128-byte MacBinary header plus the 27,120-byte save that run_sim.js/run_continuations.js
--city loads, named in lower case (CAIRO.CT_ -> cairo.cty). Reads the ISO with bsdtar
(macOS; libarchive-tools on Linux).

Usage:
    scripts/extract_szone_cities.py SZONE.iso OUT_DIR
"""

import argparse
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

CITY_SIZE = 27120  # MicropolisCore fileio.cpp loadFileData: history + map
MACBINARY_HEADER = 128


def expand_szdd(data):
    """Decompress an SZDD (MS COMPRESS, mode A) file."""
    if data[:8] != b"SZDD\x88\xf0\x27\x33" or data[8:9] != b"A":
        raise ValueError("not an SZDD file")
    size = struct.unpack("<I", data[10:14])[0]
    window, pos, out, i = bytearray(b" " * 4096), 4096 - 16, bytearray(), 14
    while i < len(data):
        control = data[i]
        i += 1
        for bit in range(8):
            if i >= len(data):
                break
            if control & (1 << bit):
                offset, length = None, 1
            else:
                if i + 1 >= len(data):
                    break
                lo, hi = data[i], data[i + 1]
                i += 2
                offset, length = lo | ((hi & 0xF0) << 4), (hi & 0x0F) + 3
            # A match may overlap the bytes it writes, so it is copied one byte at a time.
            for k in range(length):
                if offset is None:
                    c = data[i]
                    i += 1
                else:
                    c = window[(offset + k) & 4095]
                out.append(c)
                window[pos] = c
                pos = (pos + 1) & 4095
    if len(out) != size:
        raise ValueError(f"expanded to {len(out)} bytes, header says {size}")
    return bytes(out)


def city_bytes(data):
    """The bare save from an expanded file, without its MacBinary header."""
    if len(data) == CITY_SIZE:
        return data
    fork = (
        struct.unpack(">I", data[83:87])[0] if len(data) >= MACBINARY_HEADER else None
    )
    if data[:1] != b"\0" or data[65:69] != b"CITY" or fork != CITY_SIZE:
        raise ValueError("not a MacBinary-wrapped SimCity save")
    return data[MACBINARY_HEADER : MACBINARY_HEADER + CITY_SIZE]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("iso", type=Path, help="the SZONE CD-ROM image")
    ap.add_argument(
        "out_dir",
        type=Path,
        help="where to write <name>.cty (the CD's file name, lower-cased)",
    )
    args = ap.parse_args()
    if shutil.which("bsdtar") is None:
        sys.exit("bsdtar not found (macOS has it; on Linux install libarchive-tools)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["bsdtar", "-xf", str(args.iso), "-C", tmp, "CTY"], check=True)
        sources = sorted((Path(tmp) / "CTY").glob("*.CT_"))
        if not sources:
            sys.exit(f"no CTY/*.CT_ files in {args.iso}")
        failed = 0
        for src in sources:
            try:
                city = city_bytes(expand_szdd(src.read_bytes()))
            except ValueError as e:
                print(f"{src.name}: {e}", file=sys.stderr)
                failed += 1
                continue
            (args.out_dir / f"{src.stem.lower()}.cty").write_bytes(city)
    print(
        f"wrote {len(sources) - failed} cities to {args.out_dir}"
        + (f"; {failed} failed" if failed else "")
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
