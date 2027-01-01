#!/usr/bin/env python3
"""
test_check_dead.py - CPU receipts for the dead-code gate (no build, no GPU).

Synthetic trees prove the case-handling contract of the scanner: paths are
indexed case-insensitively, but files are always opened by their exact on-disk
name. A case-sensitive `open` simulation (a mismatch in any path component's
case raises FileNotFoundError, as on Linux) runs on Windows too.

Usage:  python tools/test_check_dead.py
Exit:   0 = all checks pass, 1 = any check fails.
"""

from __future__ import annotations

import builtins
import io
import os
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_dead as cd

_FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    line = f"[{'ok  ' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else "")
    print(line, flush=True)
    if not ok:
        _FAILURES.append(name)


def exact_case_exists(path: str) -> bool:
    """True iff every component of `path` exists on disk with this exact casing."""
    p = os.path.normpath(os.path.abspath(path))
    drive, rest = os.path.splitdrive(p)
    parts = [c for c in rest.replace("\\", "/").split("/") if c]
    cur = drive + "/" if drive else "/"
    for comp in parts:
        if not os.path.isdir(cur):
            return False
        try:
            entries = os.listdir(cur)
        except OSError:
            return False
        if comp not in entries:
            return False
        cur = os.path.join(cur, comp)
    return True


class case_sensitive_open:
    """Context manager: emulate a case-sensitive filesystem for open() calls under root.

    Only the components BELOW `root` are case-checked: the OS temp directory above it may
    contain 8.3 short names (e.g. RUNNER~1 on Windows CI runners), which os.listdir reports
    as their long names.
    """

    def __init__(self, root: Path, active: bool = True):
        self.root = str(root.resolve())
        self.active = active
        self.saved = None

    def __enter__(self):
        if not self.active:
            return self
        self.saved = builtins.open
        outer = self

        def strict_open(file, *args, **kwargs):
            try:
                fspath = os.fsdecode(file)
            except TypeError:
                return outer.saved(file, *args, **kwargs)
            try:
                rel = os.path.relpath(os.path.abspath(fspath), outer.root)
            except ValueError:
                return outer.saved(file, *args, **kwargs)
            if rel == "." or rel.startswith(".."):
                return outer.saved(file, *args, **kwargs)
            cur = outer.root
            for comp in pathlib_parts(rel):
                if not os.path.isdir(cur) or comp not in os.listdir(cur):
                    raise FileNotFoundError(2, "No such file or directory (case-sensitive open)", fspath)
                cur = os.path.join(cur, comp)
            return outer.saved(file, *args, **kwargs)

        builtins.open = strict_open
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            builtins.open = self.saved
            self.saved = None


def pathlib_parts(rel: str) -> list[str]:
    return [c for c in rel.replace("\\", "/").split("/") if c]


def tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def run_dead(repo: Path) -> tuple[int, str]:
    out = io.StringIO()
    with redirect_stdout(out):
        rc = cd.main(["--repo", str(repo)])
    return rc, out.getvalue()


BASE_FILES = {
    "src/aether/types/MaterialDesc.hpp": "struct MaterialDesc { int v; };\n",
    "src/aether/format/MaterialLibrary.hpp": "struct MaterialLibrary { int m; };\n",
    "src/aether/format/toml_readers.hpp": "inline int readToml() { return 0; }\n",
    "src/aether/format/SceneSettings.cpp": "int scene_settings_dummy = 0;\n",
    "src/aether/format/MaterialLibrary.cpp": (
        '#include "aether/format/MaterialLibrary.hpp"\n'
        '#include "aether/types/MaterialDesc.hpp"\n'
        '#include "aether/format/toml_readers.hpp"\n'
        "int loadLibrary() { return readToml(); }\n"
    ),
    "CMakeLists.txt": (
        "set(SRC src/aether/format/MaterialLibrary.cpp src/aether/format/SceneSettings.cpp)\n"
        "FetchContent_Declare(tomlplusplus GIT_REPOSITORY https://example.invalid/tomlplusplus)\n"
        "FetchContent_MakeAvailable(tomlplusplus)\n"
    ),
}


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)

        # 1. A genuine orphan is still caught - under the case-sensitive simulation.
        repo = tree(base / "clean", dict(BASE_FILES))
        with case_sensitive_open(repo, True):
            rc, out = run_dead(repo)
            check("case-sensitive FS: CamelCase files open and clean headers are not orphans",
                  rc == 0 and "check_dead: clean" in out, out.strip().splitlines()[-1] if out.strip() else "")
            check("case-sensitive FS: a .cpp listed in CMake (without compile DB) is not 'never-compiled'",
                  "never-compiled: 0" in out)

        # 2. Negative control: an actually orphaned CamelCase header is still a finding.
        (repo / "src/aether/types/OrphanHeader.hpp").write_text("// unused\n", encoding="utf-8")
        with case_sensitive_open(repo, True):
            rc, out = run_dead(repo)
            check("case-sensitive FS: a real orphan header is still a finding (case preserved in output)",
                  rc == 1 and "src/aether/types/OrphanHeader.hpp" in out,
                  [ln.strip() for ln in out.splitlines() if "Orphan" in ln][:1].__str__())
        (repo / "src/aether/types/OrphanHeader.hpp").unlink()

        # 3. Edges from CamelCase .cpp files really exist: drop one include and that header becomes orphaned.
        ml = repo / "src/aether/format/MaterialLibrary.cpp"
        original = ml.read_text(encoding="utf-8")
        ml.write_text(original.replace('#include "aether/format/toml_readers.hpp"\n', ""), encoding="utf-8")
        with case_sensitive_open(repo, True):
            rc, out = run_dead(repo)
            orphan_lines = [ln.strip() for ln in out.splitlines() if "toml_readers.hpp" in ln or "MaterialDesc.hpp" in ln]
            check("removing one include from a CamelCase .cpp exposes its header as orphan",
                  rc == 1 and orphan_lines == ["src/aether/format/toml_readers.hpp"],
                  " | ".join(orphan_lines))
        ml.write_text(original, encoding="utf-8")

        # 4. Case-insensitive filesystem simulation (normal Windows behavior) also stays clean.
        with case_sensitive_open(repo, False):
            rc, out = run_dead(repo)
            check("case-insensitive filesystem: still clean", rc == 0, out.strip().splitlines()[-1] if out.strip() else "")

        # 5. Cross-repo consumer rescue with --family: a header only consumed by a sibling is not deleted.
        repo2 = tree(base / "own", {
            "src/lib/SharedThing.hpp": "#pragma once\n",
            "src/lib/Own.cpp": "int ownOnly() { return 1; }\n",
            "CMakeLists.txt": "set(SRC src/lib/Own.cpp)\n",
        })
        tree(base / "sib", {
            "src/app/User.cpp": '#include "lib/SharedThing.hpp"\nint useIt() { return 0; }\n',
        })
        with case_sensitive_open(base, True):
            out = io.StringIO()
            with redirect_stdout(out):
                rc_alone = cd.main(["--repo", str(repo2)])
            out_f = io.StringIO()
            with redirect_stdout(out_f):
                rc_fam = cd.main(["--repo", str(repo2), "--family", str(base)])
            check("orphan alone (exit 1), rescued by --family consumer (exit 0)", rc_alone == 1 and rc_fam == 0,
                  out_f.getvalue().strip().splitlines()[-1])

    print(f"\n{'ALL CHECKS PASSED' if not _FAILURES else f'{len(_FAILURES)} FAILED: ' + ', '.join(_FAILURES)}")
    return 1 if _FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
