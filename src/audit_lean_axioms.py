#!/usr/bin/env python3
"""
Layer 3 Axiom Audit: Verifies that every theorem in `StarMonogamySocp.CoreAlgebra`
compiles cleanly in Lean 4.36.0 pure-`Init` with ONLY `{propext, Quot.sound}`,
zero `sorry`, and zero `native_decide`.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = ROOT / "lean"
CORE_FILE = LEAN_DIR / "StarMonogamySocp" / "CoreAlgebra.lean"
ALLOWED_AXIOMS = {"propext", "Quot.sound"}


def strip_comments(src: str) -> str:
    src = re.sub(r"/-.*?-/", "", src, flags=re.S)
    src = re.sub(r"--[^\n]*", "", src)
    return src


def main() -> int:
    raw = CORE_FILE.read_text(encoding="utf-8")
    code = strip_comments(raw)
    for forbidden in ("sorry", "axiom ", "native_decide", "unsafe "):
        if re.search(rf"\b{re.escape(forbidden.strip())}\b", code):
            raise AssertionError(f"Forbidden token '{forbidden.strip()}' found in {CORE_FILE}")
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.M)
    if len(theorems) < 30:
        raise AssertionError(f"Expected >= 30 theorems, found {len(theorems)}")

    lines = ["import StarMonogamySocp.CoreAlgebra"]
    for thm in theorems:
        lines.append(f"#print axioms StarMonogamySocp.{thm}")
    check_file = LEAN_DIR / "_AuditAxioms.lean"
    check_file.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    try:
        proc = subprocess.run(
            ["lake", "env", "lean", "_AuditAxioms.lean"],
            cwd=str(LEAN_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        check_file.unlink(missing_ok=True)

    used_axioms: set[str] = set()
    checked = 0
    for line in proc.stdout.splitlines():
        m = re.match(r"^'StarMonogamySocp\.([^']+)' depends on axioms: \[(.*)\]$", line.strip())
        if m:
            checked += 1
            axs = [a.strip() for a in m.group(2).split(",") if a.strip()]
            for a in axs:
                used_axioms.add(a)
                if a not in ALLOWED_AXIOMS:
                    raise AssertionError(f"Theorem {m.group(1)} uses disallowed axiom: {a}")
        elif "does not depend on any axioms" in line:
            checked += 1

    if checked != len(theorems):
        raise AssertionError(f"Checked {checked}/{len(theorems)} theorems! STDOUT:\n{proc.stdout}")
    print(f"LEAN_AXIOM_AUDIT: {checked}/{len(theorems)} THEOREMS CLEAN | AXIOMS={sorted(used_axioms)} | 0 sorry | 0 native_decide")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
