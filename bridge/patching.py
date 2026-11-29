"""File-level helpers for the bridge: line slices, syntax gate (GI_3), atomic write."""
from __future__ import annotations

import base64
import difflib
import hashlib
import json
import os
import py_compile
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple


class PatchError(Exception):
    """A patch step failed. The target file has not been modified."""


def b64(s: str) -> str:
    return base64.b64encode(s.encode("utf-8")).decode("ascii")


def sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def read_lines(path: Path) -> Tuple[List[str], str]:
    """Lines with endings preserved, plus the file's newline style."""
    text = path.read_bytes().decode("utf-8")
    lines = text.splitlines(keepends=True)
    newline = "\r\n" if "\r\n" in text and text.count("\r\n") > text.count("\n") / 2 else "\n"
    return lines, newline


def apply_slice(lines: List[str], start: int, end: int, replacement: str, newline: str) -> str:
    """New file text with lines start..end replaced by `replacement`."""
    replacement = replacement.replace("\r\n", "\n").replace("\n", newline)
    slice_had_eol = lines[end - 1].endswith(("\n", "\r"))
    if replacement and slice_had_eol and not replacement.endswith(newline):
        replacement += newline
    return "".join(lines[:start - 1]) + replacement + "".join(lines[end:])


def syntax_check(path: Path, text: str) -> str:
    """GI_3. Check `text` as it would be saved at `path`. Returns a short note; raises PatchError."""
    suffix = path.suffix.lower()
    with tempfile.TemporaryDirectory(prefix="mule_check_") as d:
        # .js is checked as ESM (.mjs): the temp dir has no package.json, so Node would parse imports as CommonJS
        tmp = Path(d) / (path.stem + ".mjs" if suffix == ".js" else path.name)
        tmp.write_bytes(text.encode("utf-8"))
        if suffix == ".py":
            try:
                py_compile.compile(str(tmp), cfile=str(tmp) + "c", doraise=True)
            except py_compile.PyCompileError as e:
                raise PatchError(f"py_compile failed: {str(e).strip().splitlines()[-1]}") from None
            return "py_compile"
        if suffix in (".js", ".mjs", ".cjs"):
            try:
                r = subprocess.run(["node", "--check", str(tmp)], capture_output=True, text=True, timeout=60)
            except FileNotFoundError:
                return "node not found, syntax check SKIPPED"
            if r.returncode != 0:
                errs = r.stderr.strip().splitlines() or ["syntax error"]
                msg = next((x.strip() for x in errs if "Error" in x), errs[-1])
                raise PatchError(f"node --check failed: {msg}")
            return "node --check"
        if suffix == ".json":
            try:
                json.loads(text)
            except json.JSONDecodeError as e:
                raise PatchError(f"json.loads failed: {e}") from None
            return "json.loads"
    return "no syntax checker for this file type"


_IDENT = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_STR_OR_COMMENT = re.compile(r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`|#[^\n]*""", re.S)


_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/|#[^\n]*", re.S)


def _compound(s: str) -> bool:
    """snake_case or camelCase: a real identifier, not an English word."""
    return "_" in s or re.search(r"[a-z][A-Z]", s) is not None


def _edit_distance(a: str, b: str, cap: int = 3) -> int:
    """Levenshtein with a transposition step, bailing out above `cap`."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[-1]


def typo_check(path: Path, old_text: str, new_text: str, instruction: str = "", max_distance: int = 2) -> None:
    """GI_3 second half (JS / Python). `node --check` and `py_compile` only prove the code parses, so a misspelt name (`alief`, `saeSubscribe`) sails through.
    Any identifier the patch adds that is absent from the original file, and is within `max_distance` edits of a name the file already uses, is a likely typo:
    raise PatchError naming it and the suggestion, so the worker NAKs and self-corrects. Names spelled out in the instruction are intentional and skipped."""
    if path.suffix.lower() not in (".js", ".mjs", ".cjs", ".py"):
        return
    strip = lambda t: _STR_OR_COMMENT.sub(" ", t)
    nocomment = lambda t: _COMMENT.sub(" ", t)
    # names in code (strings and comments removed) and compound names inside string literals ("quality_rules", "getBlock"); prose in strings is ignored
    names = lambda t: set(_IDENT.findall(strip(t))) | {s for s in _IDENT.findall(nocomment(t)) if _compound(s)}
    old_ids = names(old_text)
    asked = set(_IDENT.findall(instruction))
    old_lines = set(old_text.splitlines())
    changed = "\n".join(ln for ln in new_text.splitlines() if ln not in old_lines)
    bad = []
    for ident in sorted(names(changed), key=changed.find):
        if ident in old_ids or ident in asked or len(ident) < 5:
            continue
        near = min((o for o in old_ids if len(o) >= 4 and o != ident), key=lambda o: _edit_distance(ident, o), default=None)
        if near is not None and _edit_distance(ident, near) <= max_distance:
            bad.append(f"'{ident}' (did you mean '{near}'?)")
    if bad:
        raise PatchError("identifier typo suspected, not found in the file: " + ", ".join(bad[:4]) + ". Spell names exactly as they already appear.")


def write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".mule_tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("utf-8"))
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def unified_diff(old: str, new: str, limit: int = 60) -> str:
    out = list(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                    "before", "after", n=1))
    if len(out) > limit:
        out = out[:limit] + [f"... diff truncated ({len(out) - limit} more lines)\n"]
    return "".join(out)
