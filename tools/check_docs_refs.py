"""check-docs-refs: dangling path references in tracked Markdown.

Two reference classes over every tracked ``.md`` file:

* **L1 broken link** (finding) - a ``[text](target)`` link whose
  repo-relative target resolves to nothing. Links are precise, so L1
  always fails (exit 2). GitHub rules apply: anchors and queries are
  stripped, percent-escapes decoded, root-relative targets allowed.
* **L2 dangling reference** (warning) - a backticked, path-like token
  that resolves to no file or directory. Heuristic by nature, so L2
  warns (exit 0) until ``--strict`` promotes it - the phased rollout:
  warn first, flip to fail once the config settles.

Truth is selectable: by default a reference must resolve in a **clean
checkout** (``git ls-files``; ignored-but-referenced files dangle);
``--local`` resolves against the working tree instead, tolerating
generated artifacts. Repo-specific knowledge lives in an optional
``.check-docs-refs.toml`` (extensions, prefixes, skips, generated
prefixes, sibling repos) - the engine itself is 100% generic.

Requires Python 3.11+ (tomllib) and git; standard library only.

Usage:
    python check_docs_refs.py ROOT [--strict] [--local] [--config PATH]
    python check_docs_refs.py --selftest | --version

Exit: 0 clean (warnings allowed), 2 findings, 1 usage/IO, 77 selftest
skip (git not found - a skip is not a pass).
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path

CHECK_DOCS_REFS_VERSION = "1.0.0"

CONFIG_NAME = ".check-docs-refs.toml"

BACKTICK_RE = re.compile(r"`([^`\n]+)`")
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:")
PATH_CHARS_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-/\\*?]*\Z")
LINE_SUFFIX_RE = re.compile(r":\d+(?:-\d+)?$")
TRAILING_PUNCT = ".,;:)]}'\""

FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")

DEFAULT_EXTENSIONS = (
    ".md",
    ".markdown",
    ".txt",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".csv",
    ".py",
    ".ps1",
    ".sh",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cc",
    ".slang",
    ".glsl",
    ".frag",
    ".vert",
    ".svg",
    ".png",
    ".pdf",
    ".in",
)
VALID_KEYS = frozenset(
    {"extensions", "prefixes", "skip_files", "skip_dirs", "generated", "siblings"}
)


class UsageError(Exception):
    """Bad usage, bad config or unusable repository - exit 1."""


@dataclass(frozen=True)
class Config:
    """Repo-provided knowledge; every field replaces its default."""

    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS
    prefixes: tuple[str, ...] = ()
    skip_files: frozenset[str] = frozenset()
    skip_dirs: frozenset[str] = frozenset()
    generated: tuple[str, ...] = ()
    siblings: frozenset[str] = frozenset()


@dataclass
class Universe:
    """The name universe references resolve against."""

    files: list[str] = field(default_factory=list)
    file_set: frozenset[str] = frozenset()
    dir_set: frozenset[str] = frozenset()
    by_basename: dict[str, list[str]] = field(default_factory=dict)


def normalize(token: str) -> str:
    """Canonicalize one path-like token (slashes, punctuation, line suffix)."""

    text = token.replace("\\", "/").strip().rstrip(TRAILING_PUNCT)
    text = LINE_SUFFIX_RE.sub("", text)
    while text.startswith("./"):
        text = text[2:]
    return text.rstrip("/")


def visible_lines(text: str) -> list[tuple[int, str]]:
    """Return line-numbered prose outside fenced code blocks."""

    out: list[tuple[int, str]] = []
    marker = ""
    for number, line in enumerate(text.splitlines(), 1):
        fence = FENCE_RE.match(line)
        if fence:
            token = fence.group(1)
            if not marker:
                marker = token
            elif token[0] == marker[0] and len(token) >= len(marker):
                marker = ""
            continue
        if not marker:
            out.append((number, line))
    return out


def tracked_files(root: Path) -> list[str]:
    """List the repository's tracked files (git ls-files), sorted."""

    completed = subprocess.run(
        ["git", "-C", str(root), "ls-files"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        message = f"{root}: git ls-files failed: {detail}"
        raise UsageError(message)
    return sorted({line for line in completed.stdout.splitlines() if line})


def tracked_universe(tracked: list[str]) -> Universe:
    """Build the clean-checkout universe from the tracked file list."""

    universe = Universe(files=list(tracked), file_set=frozenset(tracked))
    dirs: set[str] = set()
    for name in tracked:
        parts = name.split("/")
        for index in range(1, len(parts)):
            dirs.add("/".join(parts[:index]))
    universe.dir_set = frozenset(dirs)
    for name in tracked:
        universe.by_basename.setdefault(name.rsplit("/", 1)[-1], []).append(name)
    return universe


def disk_universe(root: Path) -> Universe:
    """Build the working-tree universe (tracked, ignored and untracked)."""

    universe = Universe()
    for base, directories, files in os.walk(root):
        directories[:] = sorted(d for d in directories if d != ".git")
        for name in sorted(files):
            rel = Path(base, name).relative_to(root).as_posix()
            universe.files.append(rel)
            universe.file_set = universe.file_set | {rel}
        for name in directories:
            rel = Path(base, name).relative_to(root).as_posix()
            universe.dir_set = universe.dir_set | {rel}
    for name in universe.files:
        universe.by_basename.setdefault(name.rsplit("/", 1)[-1], []).append(name)
    return universe


def load_config(path: Path) -> Config:
    """Load and validate a config file; every key replaces its default."""

    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        message = f"{path}: invalid TOML: {error}"
        raise UsageError(message) from error
    unknown = sorted(set(data) - VALID_KEYS)
    if unknown:
        message = f"{path}: unknown keys {unknown}; known: {sorted(VALID_KEYS)}"
        raise UsageError(message)
    lists: dict[str, list[str]] = {}
    for key in VALID_KEYS:
        value = data.get(key, [])
        if not isinstance(value, list) or not all(
            isinstance(item, str) for item in value
        ):
            message = f"{path}: {key} must be a list of strings"
            raise UsageError(message)
        lists[key] = value
    for item in lists["extensions"]:
        if not item.startswith("."):
            message = f"{path}: extension {item!r} must start with '.'"
            raise UsageError(message)
    prefixes = tuple(p.rstrip("/") + "/" for p in lists["prefixes"])
    generated = tuple(p.rstrip("/") + "/" for p in lists["generated"])
    return Config(
        extensions=tuple(lists["extensions"]) or DEFAULT_EXTENSIONS,
        prefixes=prefixes,
        skip_files=frozenset(lists["skip_files"]),
        skip_dirs=frozenset(lists["skip_dirs"]),
        generated=generated,
        siblings=frozenset(lists["siblings"]),
    )


def is_pathlike(token: str, config: Config) -> bool:
    """Decide whether a backticked token claims to be a repository path."""

    if SCHEME_RE.match(token) or token.startswith("-"):
        return False
    if PATH_CHARS_RE.fullmatch(token) is None:
        return False  # placeholders, prose, code - not paths at all
    text = normalize(token)
    if not text:
        return False
    if any(text.startswith(prefix) for prefix in config.prefixes):
        return True
    if text.lower().endswith(config.extensions):
        return True
    return "/" in text


def resolves(token: str, universe: Universe, config: Config, local: bool) -> bool:
    """Resolve one token against the selected universe."""

    text = normalize(token)
    if not text:
        return True
    if text.split("/", 1)[0] in config.siblings:
        return True  # a sibling repository, not part of this checkout
    if not local and any(text.startswith(prefix) for prefix in config.generated):
        return True  # declared generated artifact: exempt from clean-checkout truth
    if "*" in text or "?" in text:
        return any(
            fnmatch.fnmatch(name, text) or fnmatch.fnmatch(name, "*/" + text)
            for name in universe.files
        )
    if text in universe.file_set or text in universe.dir_set:
        return True
    if "/" not in text:
        return text in universe.by_basename
    return any(name.endswith("/" + text) for name in universe.files) or any(
        directory.endswith("/" + text) for directory in universe.dir_set
    )


def link_target(base_dir: str, target: str) -> str | None:
    """Resolve a Markdown link to a repo-relative path; None = not local."""

    path = urllib.parse.unquote(target.split("#", 1)[0].split("?", 1)[0]).strip()
    if len(path) >= 2 and path.startswith("<") and path.endswith(">"):
        path = path[1:-1]
    if not path or SCHEME_RE.match(path) or path.startswith("//"):
        return None
    source = (
        path.lstrip("/")
        if path.startswith("/")
        else (f"{base_dir}/{path}" if base_dir else path)
    )
    resolved: list[str] = []
    for part in (p for p in source.split("/") if p and p != "."):
        if part == "..":
            if resolved:
                resolved.pop()
        else:
            resolved.append(part)
    return "/".join(resolved)


def scanned(name: str, config: Config) -> bool:
    """False when a file or one of its directories is configured away."""

    if name in config.skip_files:
        return False
    return not any(part in config.skip_dirs for part in name.split("/")[:-1])


def run(
    root: Path,
    *,
    strict: bool = False,
    local: bool = False,
    config_path: Path | None = None,
) -> tuple[list[str], list[str], int]:
    """Check one checkout; return (findings, warnings, documents checked)."""

    root = root.resolve()
    if not root.is_dir():
        message = f"not a directory: {root}"
        raise UsageError(message)
    tracked = tracked_files(root)
    path = config_path if config_path is not None else root / CONFIG_NAME
    config = load_config(path) if path.is_file() else Config()
    targets = [
        name
        for name in tracked
        if name.endswith((".md", ".markdown")) and scanned(name, config)
    ]
    universe = disk_universe(root) if local else tracked_universe(tracked)
    findings: list[str] = []
    warnings: list[str] = []
    for name in targets:
        text = (root / name).read_text(encoding="utf-8", errors="replace")
        for lineno, line in visible_lines(text):
            for match in LINK_RE.finditer(line):
                target = link_target(
                    name.rsplit("/", 1)[0] if "/" in name else "", match.group(1)
                )
                if target is not None and not resolves(target, universe, config, local):
                    findings.append(
                        f"{name}:{lineno}: L1 broken link '{match.group(1)}'"
                    )
            for token in BACKTICK_RE.findall(line):
                stripped = token.strip()
                if not is_pathlike(stripped, config):
                    continue
                if resolves(stripped, universe, config, local):
                    continue
                warnings.append(f"{name}:{lineno}: L2 dangling reference '{stripped}'")
    if strict:
        findings.extend(warnings)
        warnings = []
    return sorted(set(findings)), sorted(set(warnings)), len(targets)


def run_git_quietly(root: Path, *args: str) -> None:
    """Run git for a disposable fixture: GIT_* stripped, identity pinned."""

    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }
    completed = subprocess.run(
        ["git", "-C", str(root), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        message = f"fixture git {args[0]} failed: {completed.stderr.strip()}"
        raise AssertionError(message)


def write_fixture(root: Path, files: dict[str, str], untracked: dict[str, str]) -> None:
    """Materialize a fixture checkout: committed files plus ignored extras."""

    for rel, text in {**files, **untracked}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    run_git_quietly(root, "init", "-q")
    run_git_quietly(
        root, "-c", "user.name=fixture", "-c", "user.email=fixture@invalid", "add", "-A"
    )
    run_git_quietly(
        root,
        "-c",
        "user.name=fixture",
        "-c",
        "user.email=fixture@invalid",
        "commit",
        "-q",
        "-m",
        "fixture",
    )


README_TEXT = """# Fixture

[ok](docs/real.md) and [root](/README.md) and [space](docs/with%20space.md)
[bad](docs/missing.md) plus [ext](https://example.com/x.md) and [anchor](#top)

The real doc is `docs/real.md`; the ghost script is `scripts/ghost.py`.
The sibling plan is `Other/plan.md`; generated is `gen/out.md` and `gen/absent.md`.
The disk-only doc is `docs/diskonly.md`; line-numbered `data.csv:12`; glob `glob-*.md`.
Placeholder `{"a": 1}` stays prose; repeated ghost `scripts/ghost.py` dedups.

```text
[fenced](fenced-missing.md) and `fenced/ghost.py` are not references
```
"""


def warnings_tokens(messages: list[str]) -> set[str]:
    """Extract the quoted token from L2 warning lines."""

    return {message.split("reference '", 1)[1].rstrip("'") for message in messages}


def selftest() -> int:
    """Prove L1/L2, truth modes, config semantics and exit codes on fixtures."""

    if shutil.which("git") is None:
        print("check-docs-refs selftest: SKIP (git not found)")
        return 77
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="check_docs_refs_") as temporary:
        base = Path(temporary)

        root = base / "repo"
        write_fixture(
            root,
            {
                "README.md": README_TEXT,
                "docs/real.md": "# Real\n",
                "docs/with space.md": "# Space\n",
                "glob-a.md": "# Glob\n",
                "data.csv": "column\n1\n",
                "archive/old.md": "# Old\n[dead](nowhere.md)\n",
                ".gitignore": "docs/diskonly.md\ngen/\n",
                CONFIG_NAME: (
                    'extensions = [".md", ".py", ".csv"]\n'
                    'siblings = ["Other"]\n'
                    'generated = ["gen/"]\n'
                    'skip_dirs = ["archive"]\n'
                ),
            },
            {"docs/diskonly.md": "# Disk only\n", "gen/out.md": "# Generated\n"},
        )

        findings, warnings, count = run(root)
        if count != 4:
            failures.append(
                f"documents checked: {count}, expected 4 (skip_dirs applied)"
            )
        if (
            len(findings) != 1
            or "docs/missing.md" not in findings[0]
            or not findings[0].startswith("README.md:")
        ):
            failures.append(f"L1 controls: {findings!r}")
        expected = {"scripts/ghost.py", "docs/diskonly.md"}
        if warnings_tokens(warnings) != expected:
            failures.append(f"L2 tracked controls: {warnings_tokens(warnings)!r}")
        if any("archive/old.md" in message for message in findings + warnings):
            failures.append("skip_dirs did not exclude the archive document")
        if any("fenced" in message for message in findings + warnings):
            failures.append("fenced code leaked into the scan")

        strict_findings, strict_warnings, _ = run(root, strict=True)
        if strict_warnings or len(strict_findings) != len(findings) + len(warnings):
            failures.append("--strict did not promote the warnings")

        local_findings, local_warnings, _ = run(root, local=True)
        if local_findings != findings:
            failures.append("--local changed the L1 verdict")
        if warnings_tokens(local_warnings) != {"scripts/ghost.py", "gen/absent.md"}:
            failures.append(f"L2 local controls: {warnings_tokens(local_warnings)!r}")

        minimal = base / "minimal"
        write_fixture(
            minimal,
            {"README.md": "Only a ghost `tools/ghost.py` here.\n"},
            {},
        )

        def quiet(argv: list[str]) -> int:
            """Run main() for its exit code, muting its report."""

            buffer = StringIO()
            with redirect_stdout(buffer), redirect_stderr(buffer):
                return main(argv)

        help_code = 0
        try:
            quiet(["-h"])
        except SystemExit as exit_code:
            help_code = int(exit_code.code or 0)
        if help_code != 0:
            failures.append("-h did not exit 0")
        if quiet([str(minimal)]) != 0:
            failures.append("warnings-only run did not exit 0")
        if quiet([str(minimal), "--strict"]) != 2:
            failures.append("--strict warnings-only run did not exit 2")
        if quiet([str(root)]) != 2:
            failures.append("findings run did not exit 2")
        if quiet([str(base / "absent")]) != 1:
            failures.append("missing root did not exit 1")

    if failures:
        print("check-docs-refs selftest: FAIL")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print("check-docs-refs selftest: PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the check over one checkout and map results to exit codes."""

    parser = argparse.ArgumentParser(
        description="dangling path references in tracked Markdown (L1 links, L2 tokens)"
    )
    parser.add_argument("root", type=Path, nargs="?", help="repository root")
    parser.add_argument(
        "--strict", action="store_true", help="promote L2 warnings to findings"
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="resolve against the working tree instead of a clean checkout",
    )
    parser.add_argument("--config", type=Path, dest="config", help="config TOML path")
    parser.add_argument(
        "--version",
        action="version",
        version=f"check-docs-refs {CHECK_DOCS_REFS_VERSION}",
    )
    parser.add_argument("--selftest", action="store_true", help="run the selftest")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()
    if args.root is None:
        parser.error("a repository root is required (or --selftest)")
    try:
        findings, warnings, count = run(
            args.root, strict=args.strict, local=args.local, config_path=args.config
        )
    except UsageError as error:
        print(f"usage: {error}", file=sys.stderr)
        return 1
    except (OSError, UnicodeError) as error:
        print(f"io error: {error}", file=sys.stderr)
        return 1
    for message in findings:
        print(message)
    for message in warnings:
        print("warning:", message)
    print(
        f"checked {count} documents, {len(findings)} findings, {len(warnings)} warnings"
    )
    return 2 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
