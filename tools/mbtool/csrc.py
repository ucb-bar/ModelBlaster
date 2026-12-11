"""Minimal C source reading for the coverage extractor: comments blanked (line numbers kept), function bodies by
brace matching, switch-case segments, guard lines, getenv names. Heuristic by design: the authoritative answer for a
concrete plan is the backend's own preparation code (backends.placement); this gives the where-to-look view."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


def strip_comments(s: str) -> str:
    out, i, n = [], 0, len(s)
    while i < n:
        if s.startswith("/*", i):
            j = s.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", s[i:j]))
            i = j
        elif s.startswith("//", i):
            j = s.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif s[i] == '"':
            j = i + 1
            while j < n and s[j] != '"':
                j += 2 if s[j] == "\\" else 1
            out.append(s[i:j + 1])
            i = j + 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


@dataclass
class Func:
    name: str
    file: str
    line: int
    body: str            # comment-stripped, from the opening brace
    start: int           # offset of the body in the stripped file text
    text: str = field(repr=False, default="")

    def sha(self) -> str:
        return hashlib.sha1(re.sub(r"\s+", " ", self.body).encode()).hexdigest()[:12]


class Source:
    def __init__(self, paths, root: Path):
        self.root = root
        self.files = {}
        for p in paths:
            p = Path(p)
            if p.exists():
                self.files[str(p.relative_to(root))] = strip_comments(p.read_text(errors="replace"))
        self.funcs = {}
        for f, s in self.files.items():
            for m in re.finditer(r"^(?:static\s+)?(?:inline\s+)?(?:const\s+)?[a-z_][a-z0-9_ \*]*?\b([a-z_][a-z0-9_]*)\s*\([^;{]*\)\s*\{",
                                 s, re.M):
                name = m.group(1)
                if name in ("if", "for", "while", "switch", "return", "sizeof"):
                    continue
                b0 = s.index("{", m.end() - 1)
                b1 = _match(s, b0)
                self.funcs.setdefault(name, Func(name, f, s.count("\n", 0, m.start()) + 1, s[b0:b1 + 1], b0))

    def line_of(self, fn: Func, off: int) -> int:
        return self.files[fn.file].count("\n", 0, fn.start + off) + 1

    def callees(self, fn: Func) -> list[str]:
        return [c for c in dict.fromkeys(re.findall(r"\b([a-z_][a-z0-9_]*)\s*\(", fn.body))
                if c in self.funcs and c != fn.name]

    def guards(self, fn: Func, depth: int = 2, seen=None) -> list[dict]:
        """`if (COND) return 0;` (and multi-line variants) in fn and its callees, with file:line"""
        seen = set() if seen is None else seen
        if fn.name in seen:
            return []
        seen.add(fn.name)
        res = []
        for m in re.finditer(r"\bif\s*\(", fn.body):
            c0 = m.end() - 1
            c1 = _match(fn.body, c0, "(", ")")
            tail = fn.body[c1 + 1:c1 + 60]
            if re.match(r"\s*(return\s+0\s*;|return\s+-1\s*;|\{\s*return\s+0\s*;)", tail):
                cond = re.sub(r"\s+", " ", fn.body[c0 + 1:c1]).strip()
                res.append({"cond": cond, "at": f"{fn.file}:{self.line_of(fn, m.start())}", "fn": fn.name})
        if depth > 0:
            for c in self.callees(fn):
                res += self.guards(self.funcs[c], depth - 1, seen)
        return res

    def envs(self, fn: Func, depth: int = 2, seen=None) -> list[str]:
        seen = set() if seen is None else seen
        if fn.name in seen:
            return []
        seen.add(fn.name)
        r = re.findall(r'getenv\("([A-Z0-9_]+)"\)', fn.body)
        if depth > 0:
            for c in self.callees(fn):
                r += self.envs(self.funcs[c], depth - 1, seen)
        return sorted(set(r))

    def kinds_in(self, fn: Func, depth: int = 1, seen=None) -> list[str]:
        seen = set() if seen is None else seen
        if fn.name in seen:
            return []
        seen.add(fn.name)
        r = re.findall(r"\bK_([A-Z0-9_]+)\b", fn.body)
        if depth > 0:
            for c in self.callees(fn):
                r += self.kinds_in(self.funcs[c], depth - 1, seen)
        return list(dict.fromkeys(r))


def switch_cases(fn: Func) -> list[tuple[list[str], str, int]]:
    """[(kinds, statement text, offset)] of the outermost `switch (op->kind)` of fn"""
    m = re.search(r"switch\s*\(\s*op->kind\s*\)\s*\{", fn.body)
    if not m:
        return []
    s0 = m.end() - 1
    s1 = _match(fn.body, s0)
    sw = fn.body[s0 + 1:s1]
    # labels at the switch's own depth
    labels, depth = [], 0
    i = 0
    while i < len(sw):
        ch = sw[i]
        if ch in "{(":
            depth += 1
        elif ch in "})":
            depth -= 1
        elif depth == 0:
            mm = re.match(r"case\s+K_([A-Z0-9_]+)\s*:|default\s*:", sw[i:])
            if mm and (i == 0 or not (sw[i - 1].isalnum() or sw[i - 1] == "_")):
                labels.append((i, i + mm.end(), mm.group(1) if mm.group(0).startswith("case") else None))
                i += mm.end()
                continue
        i += 1
    res, pend = [], []
    for j, (a, b, k) in enumerate(labels):
        pend.append(k)
        nxt = labels[j + 1][0] if j + 1 < len(labels) else len(sw)
        stmt = sw[b:nxt].strip()
        if stmt:
            res.append(([x for x in pend if x], re.sub(r"\s+", " ", stmt), s0 + 1 + b))
            pend = []
    return res


def _match(s: str, i: int, o: str = "{", c: str = "}") -> int:
    d = 0
    for j in range(i, len(s)):
        if s[j] == o:
            d += 1
        elif s[j] == c:
            d -= 1
            if d == 0:
                return j
    return len(s) - 1
