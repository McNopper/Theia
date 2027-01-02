#!/usr/bin/env python3
"""check_seams - the generic seam gate.

A seam is an interface two parts of the family agree on. This gate turns the
major seams of the family (Harmonia PLAN.md, "Architecture seams") into include
rules, so a seam is checked on every build instead of remembered:

  seam 1 - the scene description interface. A renderer consumes the engine's
           types and includes no header of the description library; the engine
           includes the description's reader layer (the format parsers) in the
           files of its reader module only and its plain-data layer everywhere
           else; a header never includes a reader, so a reader cannot reach a
           file through an include chain.
  seam 2 - the render interface. The hosts drive the engine through it once the
           render session exists (S3); its rule is added with that change.

Generic by design: the rules live in a per-repo contract, tools/check_seams.toml,
and nothing is per-repo hardcoded in this file:

    [[seam]]
    name = "description"                # reported with every finding
    scope = ["src/**"]                  # repo-relative fnmatch globs; the files the rule reads
    forbidden = ["aether/format/"]      # an #include whose path starts with one of these ...
    allowed = ["src/x/Reader.cpp"]      # ... is no finding in a file matching one of these ...
    permitted = ["aether/types/"]       # ... nor when the include path starts with one of these

`scope` defaults to every scanned file; `allowed` and `permitted` default to
empty. A finding is fixed in the includer or by moving the code behind the seam
(the allow-list names the one module that owns a seam, never a convenience).

The scan reads C, C++ and shader sources and walks the repository the way
check_dead does (vendor and build trees are never a seam, and a nested checkout - a
directory with its own .git - is another repository).

Exit codes: 0 = clean, 1 = findings or a broken contract, 77 = no contract or
nothing scanned (skip, per the analysis-lane SKIP_RETURN_CODE convention).
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import sys
import tomllib

CHECK_SEAMS_VERSION = "1.0.1"

SKIP_EXIT = 77

CONTRACT_NAME = "check_seams.toml"

# Top-level/vendor names never scanned (mirrors check_arch's VENDOR_DIRS idea).
DEFAULT_EXCLUDES = {
    "build", "_deps", "node_modules",
    "vendored", "extern", "external", "out", "dist", "cmake-build-debug",
    "cmake-build-release", "coverage", "third_party", "thirdparty",
}

# Excluded directory-name substrings (applied at every depth).
DEFAULT_EXCLUDE_SUBSTRINGS = ("_deps", "CMakeFiles", "__pycache__", "vcpkg_installed")

# C, C++ and shader sources: every file that can #include.
SOURCE_EXTS = {
    ".c", ".cc", ".cpp", ".cxx",
    ".h", ".hh", ".hpp", ".hxx", ".inl", ".ipp",
    ".slang", ".glsl", ".hlsl", ".vert", ".frag", ".comp", ".cu", ".cuh",
}

# `[ \t]*` after `^`, not `\s*`: the match must start on the include's own line, or a
# blank line above it would be reported (the line number is part of every finding).
INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^">]+)[>"]', re.MULTILINE)

RULE_FIELDS = ("name", "scope", "forbidden", "allowed", "permitted")


class ContractError(Exception):
    """The contract file does not speak the rule language above."""


def is_checkout(path: str) -> bool:
    """A directory with its own .git is another repository - a sibling checkout such as a CI
    job's `path: Harmonia` inside the workspace root - and never part of this repository."""
    return os.path.exists(os.path.join(path, ".git"))


def iter_sources(repo: str):
    """Yield the repo-relative POSIX paths of every scanned source file."""
    for dirpath, dirnames, filenames in os.walk(repo):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not d.startswith(".")
            and d not in DEFAULT_EXCLUDES
            and not any(s in d for s in DEFAULT_EXCLUDE_SUBSTRINGS)
            and not is_checkout(os.path.join(dirpath, d))
        )
        for name in sorted(filenames):
            if os.path.splitext(name)[1].lower() in SOURCE_EXTS:
                yield os.path.relpath(os.path.join(dirpath, name), repo).replace("\\", "/")


def includes(path: str) -> list[tuple[int, str]]:
    """The include paths of one file in file order, as (line, path)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return []
    found = []
    for m in INCLUDE_RE.finditer(text):
        found.append((text.count("\n", 0, m.start()) + 1, m.group(1).replace("\\\\", "/")))
    return found


def match_any(patterns: list[str], value: str) -> bool:
    """fnmatch with `**/` read as any depth (fnmatch's `*` already spans `/`)."""
    return any(fnmatch.fnmatchcase(value, p.replace("**/", "*")) for p in patterns)


def _string_list(raw: dict, key: str) -> list[str]:
    value = raw.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ContractError(f"{key!r} must be a list of non-empty strings")
    return list(value)


class Rule:
    """One [[seam]] table: a forbidden-include prefix set with its exceptions."""

    def __init__(self, raw: object, index: int) -> None:
        if not isinstance(raw, dict):
            raise ContractError(f"seam #{index} is not a table")
        unknown = sorted(set(raw) - set(RULE_FIELDS))
        if unknown:
            raise ContractError(f"seam #{index}: unknown key(s) {', '.join(unknown)}")
        name = raw.get("name", f"seam-{index}")
        if not isinstance(name, str) or not name:
            raise ContractError(f"seam #{index}: 'name' must be a non-empty string")
        self.name = name
        self.scope = _string_list(raw, "scope")
        self.forbidden = _string_list(raw, "forbidden")
        self.allowed = _string_list(raw, "allowed")
        self.permitted = _string_list(raw, "permitted")
        if not self.forbidden:
            raise ContractError(f"seam {self.name!r}: 'forbidden' must name at least one include prefix")

    def applies_to(self, rel: str) -> bool:
        """True when the rule reads the file `rel` (every file without a scope)."""
        return not self.scope or match_any(self.scope, rel)

    def violation(self, rel: str, inc: str) -> bool:
        """True when file `rel` including `inc` breaks this rule."""
        # `forbidden` and `permitted` are include-path prefixes; `allowed` is a file glob.
        if not any(inc.startswith(f) for f in self.forbidden):
            return False
        if any(inc.startswith(p) for p in self.permitted):
            return False
        return not match_any(self.allowed, rel)


def load_contract(path: str) -> list[Rule]:
    """Parse the [[seam]] tables of a contract file."""
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    seams = data.get("seam")
    if not isinstance(seams, list) or not seams:
        raise ContractError("no [[seam]] table")
    return [Rule(raw, i) for i, raw in enumerate(seams, 1)]


def run(repo: str, rules: list[Rule]) -> tuple[list[str], list[tuple[str, str, int, str]]]:
    """Scan `repo`: every scanned file, and (rule, file, line, include) per finding."""
    files = list(iter_sources(repo))
    findings = []
    for rel in files:
        for line, inc in includes(os.path.join(repo, rel)):
            for rule in rules:
                if rule.applies_to(rel) and rule.violation(rel, inc):
                    findings.append((rule.name, rel, line, inc))
    return files, findings


def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(
        prog="check_seams.py",
        description="the generic seam gate (include rules per repository, in tools/check_seams.toml)",
    )
    ap.add_argument("--version", action="version", version=f"check_seams {CHECK_SEAMS_VERSION}")
    ap.add_argument(
        "--repo",
        default=os.path.dirname(here),
        help="the repository to scan (default: the one this script lives in)",
    )
    ap.add_argument(
        "--contract",
        default=None,
        help="the rule file to apply (default: <repo>/tools/check_seams.toml)",
    )
    args = ap.parse_args(argv)
    repo = os.path.abspath(args.repo)
    contract = args.contract or os.path.join(repo, "tools", CONTRACT_NAME)
    if not os.path.isfile(contract):
        print(f"check_seams: no contract ({os.path.relpath(contract, repo).replace(chr(92), '/')}) - skipped")
        return SKIP_EXIT
    try:
        rules = load_contract(contract)
    except (OSError, tomllib.TOMLDecodeError, ContractError) as exc:
        print(f"check_seams: contract error - {exc}")
        return 1
    files, findings = run(repo, rules)
    if not files:
        print("check_seams: nothing scanned - skipped")
        return SKIP_EXIT
    for rule in rules:
        print(f"info  seam {rule.name}: {sum(1 for f in files if rule.applies_to(f))} files in scope")
    for name, rel, line, inc in findings:
        print(f"seam  {name}: {rel}:{line}: #include \"{inc}\"")
    if findings:
        print(
            f"check_seams: {len(findings)} finding(s) - a seam is an interface: fix the includer or move "
            "the code behind the seam; the allow-list names the module that owns a seam, nothing else"
        )
        return 1
    print(f"check_seams: clean ({len(files)} files, {len(rules)} rule(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
