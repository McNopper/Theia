#!/usr/bin/env python3
"""
test_check_seams.py - CPU receipts for the seam gate (no build, no GPU).

Synthetic trees in a temporary directory prove every rule of the contract
language: a renderer that includes the description library, an engine header
that includes a reader, a file outside the reader's allow-list, the plain-data
layer including a reader, the permitted prefix, the scope, a clean tree, and
the two skip paths (no contract, nothing scanned).

Usage:  python tools/test_check_seams.py
Exit:   0 = all checks pass, 1 = any check fails.
"""

from __future__ import annotations

import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_seams as cs

_FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    """Record one receipt; print it."""
    print(f"[{'ok  ' if ok else 'FAIL'}] {name}  ({detail})" if detail else f"[{'ok  ' if ok else 'FAIL'}] {name}")
    if not ok:
        _FAILURES.append(name)


def tree(root: Path, files: dict[str, str]) -> Path:
    """Write `files` (repo-relative path -> text) under a fresh `root`."""
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def run_gate(repo: Path, contract: str) -> tuple[int, str]:
    """Run the gate's main() on `repo` with `contract`, capturing its output."""
    out = io.StringIO()
    with redirect_stdout(out):
        code = cs.main(["--repo", str(repo), "--contract", contract])
    return code, out.getvalue()


RENDERER = """
[[seam]]
name = "description"
forbidden = ["aether/"]
"""

ENGINE = """
[[seam]]
name = "description-reader"
scope = ["src/**"]
forbidden = ["aether/format/"]
allowed = ["src/engine/reader/*"]

[[seam]]
name = "description-header"
scope = ["src/**/*.hpp"]
forbidden = ["aether/format/"]
"""

DESCRIPTION = """
[[seam]]
name = "types"
scope = ["src/aether/types/**"]
forbidden = ["aether/"]
permitted = ["aether/types/"]
"""


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        contracts = tree(
            base / "contracts",
            {"renderer.toml": RENDERER, "engine.toml": ENGINE, "description.toml": DESCRIPTION},
        )

        # ---- the renderer rule: no include of the description library, anywhere ----
        repo = tree(
            base / "renderer",
            {
                "src/demo/main.cpp": '#include "harmonia/app/App.hpp"\nint main() { return 0; }\n',
                "shaders/gi.comp.slang": '#include "harmonia/gpu_types.slang"\n',
                "tests/t.cpp": '#include <aether/format/SceneParser.hpp>\n',
            },
        )
        code, out = run_gate(repo, str(contracts / "renderer.toml"))
        check("renderer: a test including the description library is a finding", code == 1)
        check(
            "renderer: the finding names the seam, the file, the line and the include",
            'seam  description: tests/t.cpp:1: #include "aether/format/SceneParser.hpp"' in out,
            out.splitlines()[1] if len(out.splitlines()) > 1 else out,
        )
        check("renderer: engine and shader includes are not findings", out.count("seam  ") == 1)
        (repo / "tests" / "t.cpp").write_text('#include "harmonia/scene/SceneLoader.hpp"\n', encoding="utf-8")
        code, out = run_gate(repo, str(contracts / "renderer.toml"))
        check("renderer: the same tree through the engine is clean", code == 0 and "check_seams: clean" in out)

        # a nested sibling checkout (a CI lint job places `Harmonia/` inside the workspace root)
        # is another repository: its sources are never this repository's seam
        nested = repo / "Harmonia" / "src" / "harmonia" / "app"
        nested.mkdir(parents=True)
        (nested / "App.cpp").write_text('#include "harmonia/app/App.hpp"\n#include "aether/types/SceneDesc.hpp"\n', encoding="utf-8")
        code, out = run_gate(repo, str(contracts / "renderer.toml"))
        check("renderer: a nested directory without a checkout marker is still scanned (control)",
              code == 1 and "Harmonia/src/harmonia/app/App.cpp:2" in out)
        (repo / "Harmonia" / ".git").mkdir()
        code, out = run_gate(repo, str(contracts / "renderer.toml"))
        check("renderer: a nested checkout (its own .git) is another repository and not a finding",
              code == 0 and "check_seams: clean" in out and "Harmonia/" not in out)
        (repo / "Harmonia" / ".git").rmdir()
        (repo / "Harmonia" / ".git").write_text("gitdir: ../.git/modules/Harmonia\n", encoding="utf-8")
        code, out = run_gate(repo, str(contracts / "renderer.toml"))
        check("renderer: a .git FILE (a submodule worktree marker) counts as a checkout too",
              code == 0 and "check_seams: clean" in out)

        # ---- the engine rules: readers only in the allow-listed files, never in a header ----
        repo = tree(
            base / "engine",
            {
                "src/engine/reader/Reader.cpp": '#include "aether/format/SceneParser.hpp"\n',
                "src/engine/reader/Reader.hpp": '#include "aether/types/SceneDesc.hpp"\n',
                "src/engine/scene/Scene.hpp": '#include "aether/format/SceneAnimator.hpp"\n',
                "src/engine/scene/Scene.cpp": '#include "aether/format/SceneParser.hpp"\n#include "aether/types/Math.hpp"\n',
                "src/engine/app/App.cpp": '#include "aether/types/SceneDesc.hpp"\n',
                "tests/test_reader.cpp": '#include "aether/format/SceneParser.hpp"\n',
                "shaders/gi.comp.slang": '#include "aether/format/SceneAnimator.hpp"\n',
            },
        )
        code, out = run_gate(repo, str(contracts / "engine.toml"))
        lines = [ln for ln in out.splitlines() if ln.startswith("seam  ")]
        check("engine: exit 1 with exactly three findings", code == 1 and len(lines) == 3, f"{len(lines)} lines")
        check(
            "engine: a header including a reader breaks both rules and is reported once each",
            sum("src/engine/scene/Scene.hpp:1" in ln for ln in lines) == 2
            and [ln.split(":")[0].strip() for ln in lines if "Scene.hpp" in ln]
            == ["seam  description-reader", "seam  description-header"],
            " | ".join(ln for ln in lines if "Scene.hpp" in ln),
        )
        check(
            "engine: a file outside the allow-list is a finding of the reader rule",
            "seam  description-reader: src/engine/scene/Scene.cpp:1: #include \"aether/format/SceneParser.hpp\"" in lines,
        )
        check(
            "engine: the reader file, the plain-data includes, tests and shaders are not findings",
            not any(
                key in ln
                for ln in lines
                for key in ("reader/Reader", "Math.hpp", "app/App.cpp", "tests/test_reader.cpp", "gi.comp.slang")
            ),
        )
        (repo / "src/engine/scene/Scene.hpp").write_text('#include "aether/types/AnimationPose.hpp"\n', encoding="utf-8")
        (repo / "src/engine/scene/Scene.cpp").write_text('#include "aether/types/Math.hpp"\n', encoding="utf-8")
        code, out = run_gate(repo, str(contracts / "engine.toml"))
        check("engine: clean once the header and the non-reader file use the plain-data layer", code == 0, out.strip().splitlines()[-1])

        # ---- the description rule: the plain-data layer includes nothing but itself ----
        repo = tree(
            base / "description",
            {
                "src/aether/types/Pose.hpp": '#include "aether/types/Math.hpp"\n',
                "src/aether/format/Animator.hpp": '#include "aether/format/Skinning.hpp"\n#include "aether/types/SceneDesc.hpp"\n',
                # a blank line above the include: the finding must name line 2, not line 1
                "src/aether/types/Bad.cpp": '\n#include "aether/format/Skinning.hpp"\n',
            },
        )
        code, out = run_gate(repo, str(contracts / "description.toml"))
        check(
            "description: one finding - the plain-data file including a reader; format files are out of scope",
            code == 1
            and 'seam  types: src/aether/types/Bad.cpp:2: #include "aether/format/Skinning.hpp"' in out
            and out.count("seam  ") == 1,
            " | ".join(ln for ln in out.splitlines() if ln.startswith("seam  ")) or out.strip().splitlines()[-1],
        )

        # ---- the skip paths and the contract language ----
        repo = tree(base / "nocontract", {"src/a.cpp": "int a;\n"})
        code, out = run_gate(repo, str(repo / "tools" / "check_seams.toml"))
        check("no contract: exit 77 and one skipped line", code == 77 and "no contract" in out and "skipped" in out)
        code, out = run_gate(base / "empty", str(contracts / "renderer.toml"))
        check("nothing scanned: exit 77 and one skipped line", code == 77 and "nothing scanned" in out)

        bad = tree(base / "bad", {"a.toml": '[[seam]]\nname = "x"\nforbidden = []\n', "b.toml": "[[seam]]\nname = 3\n"})
        code, out = run_gate(base / "nocontract", str(bad / "a.toml"))
        check("contract error: an empty forbidden list is exit 1 with the reason", code == 1 and "'forbidden'" in out)
        code, out = run_gate(base / "nocontract", str(bad / "b.toml"))
        check("contract error: a non-string name is exit 1", code == 1 and "'name'" in out)

        rule = cs.Rule({"name": "r", "forbidden": ["aether/format/"], "permitted": ["aether/format/Types.hpp"]}, 1)
        check(
            "permitted: a prefix under a forbidden prefix is no finding",
            not rule.violation("src/x.cpp", "aether/format/Types.hpp") and rule.violation("src/x.cpp", "aether/format/Other.hpp"),
        )
        rule = cs.Rule({"forbidden": ["aether/"]}, 2)
        check("a rule without a name and scope reads every file", rule.name == "seam-2" and rule.applies_to("anything/any.zig"))
        rule = cs.Rule({"name": "s", "scope": ["src/**/*.hpp"], "forbidden": ["x/"]}, 3)
        check(
            "scope: fnmatch globs at any depth",
            rule.applies_to("src/a/b/c.hpp") and not rule.applies_to("src/a/b/c.cpp") and not rule.applies_to("tests/a.hpp"),
        )
        try:
            cs.Rule({"name": "u", "forbidden": ["x/"], "typo": []}, 4)
            check("an unknown key is a contract error", False)
        except cs.ContractError:
            check("an unknown key is a contract error", True)

    print(
        f"\n{'ALL CHECKS PASSED' if not _FAILURES else f'{len(_FAILURES)} FAILED: ' + ', '.join(_FAILURES)}"
    )
    return 1 if _FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
