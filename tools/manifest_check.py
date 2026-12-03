#!/usr/bin/env python3
"""Compare this host's toolchains with tools/MANIFEST.yaml: prints one line per entry (OK / DIFF / MISSING) with the
probed version. Exit 0 unless --strict and something differs or is missing."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

M = Path(__file__).resolve().parent / "MANIFEST.yaml"


def main() -> int:
    strict = "--strict" in sys.argv
    m = yaml.safe_load(M.read_text())
    bad = 0
    for sect in ("toolchains", "emulators"):
        for name, e in m[sect].items():
            if not e.get("probe"):
                print(f"   -    {name}: {e['version']} (not checkable on this host)")
                continue
            r = subprocess.run(["bash", "-c", e["probe"]], capture_output=True, text=True, timeout=60)
            got = (r.stdout or "").strip().splitlines()[:1]
            got = got[0] if got else ""
            if r.returncode != 0 or not got:
                print(f"MISSING {name}: want {e['version']}")
                bad += 1
                continue
            ok = str(e.get("expect", "")) in got
            print(f"{'  OK  ' if ok else ' DIFF '} {name}: {got}" + ("" if ok else f"  (manifest: {e['version']})"))
            bad += 0 if ok else 1
    return 1 if (strict and bad) else 0


if __name__ == "__main__":
    sys.exit(main())
