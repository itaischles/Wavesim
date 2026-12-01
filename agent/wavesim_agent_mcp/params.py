"""PARAMS.md parser, validator, resolver and serializer.

Format (one parameter per line, grouped under ``## <Group>`` headings)::

    # PARAMS — <project_slug>

    ## Model
    CYLINDER_DIAMETER = 3 [mm]                     # feed pin diameter
    INNER_R           = CYLINDER_DIAMETER/2 [mm]   # expression of other params
    ## Sweep
    CYLINDER_DIAMETER = [2, 3, 4] [mm]

Values are a number (in the declared unit), a quoted string (unit ``[-]``) or
an expression over other parameter names with ``+ - * / ( )`` and plain
numbers. Expressions are parsed by a small recursive-descent parser and
evaluated on floats -- there is deliberately no ``eval`` anywhere. Every
problem is reported as an :class:`Issue` carrying the line number and a
sentence an LLM can act on.

Expression semantics: parameter names carry their dimension (values are
evaluated in SI, angles in degrees); numbers inside an expression are
dimensionless. An expression without any names is a constant written in the
declared unit (``2*3 [mm]`` is 6 mm). An expression with names must end up in
the dimension of its declared unit; the unit then only selects the dimension.
"""

from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Union

from . import units as U

GROUPS = ("Model", "Materials", "Excitation", "Ports", "Monitors", "Simulation", "Sweep")
SWEEP = "Sweep"

_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_NUMBER_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_TITLE_RE = re.compile(r"^#\s*PARAMS\s*(?:\u2014|\u2013|-{1,2})\s*(\S+)\s*$")
_ENTRY_HEAD_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*")

# Names must not encode their unit (the unit lives in [..]). Single-letter
# units other than m (s, A, V, F, H) are not checked: suffixes like PORT_A or
# MODE_H are legitimate names.
_UNIT_SUFFIXES = sorted(
    {u.upper().replace("/", "") for u in U.UNITS if len(u) >= 2 and u != "-"}
    | {"M", "DEG", "DEGS", "DEGREES", "RAD", "RADS", "OHM", "OHMS", "SM", "SEC",
       "SECS", "METER", "METERS", "METRE", "METRES", "VOLT", "VOLTS", "AMP", "AMPS",
       "HERTZ"}, key=len, reverse=True)

ACTIVE_ISSUE_SEVERITIES = ("error", "warning")


# --------------------------------------------------------------------------- #
# Issues
# --------------------------------------------------------------------------- #

@dataclass
class Issue:
    severity: str          # "error" | "warning"
    line: int | None
    message: str
    code: str = ""

    def __str__(self) -> str:
        prefix = "line {}: ".format(self.line) if self.line else ""
        return prefix + self.message

    def to_dict(self) -> dict:
        return {"severity": self.severity, "line": self.line,
                "message": self.message, "code": self.code}


class ParamsError(ValueError):
    """Raised when PARAMS.md cannot be used; ``issues`` holds the details."""

    def __init__(self, issues: Iterable[Issue] | str):
        if isinstance(issues, str):
            issues = [Issue("error", None, issues)]
        self.issues = list(issues)
        super().__init__("\n".join(str(i) for i in self.issues))


def _err(line, message, code=""):
    return Issue("error", line, message, code)


def _warn(line, message, code=""):
    return Issue("warning", line, message, code)


# --------------------------------------------------------------------------- #
# Expression parser (recursive descent, no eval)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Num:
    value: float


@dataclass(frozen=True)
class Name:
    name: str


@dataclass(frozen=True)
class Neg:
    operand: "Expr"


@dataclass(frozen=True)
class BinOp:
    op: str
    left: "Expr"
    right: "Expr"


Expr = Union[Num, Name, Neg, BinOp]


class ExprSyntaxError(ValueError):
    pass


_TOKEN_RE = re.compile(
    r"\s*(?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>[-+*/()]))")


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens, pos = [], 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            ch = text[pos:].lstrip()[:1]
            hint = ""
            if ch == "^" or text[pos:].lstrip().startswith("**"):
                hint = " (powers are not supported; write A*A)"
            elif ch in ",[]":
                hint = " (lists are only allowed in the ## Sweep group)"
            elif ch in "\"'":
                hint = " (strings must be the whole value: NAME = \"text\" [-])"
            raise ExprSyntaxError("unexpected character {!r} in expression {!r}{}".format(
                ch, text.strip(), hint))
        kind = m.lastgroup
        tokens.append((kind, m.group(kind)))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, text: str):
        self.text = text.strip()
        self.tokens = _tokenize(text)
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else (None, None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def parse(self) -> Expr:
        if not self.tokens:
            raise ExprSyntaxError("missing value")
        node = self.expr()
        if self.i < len(self.tokens):
            kind, val = self.peek()
            prev = self.tokens[self.i - 1]
            if kind == "name" and prev[0] == "num" and val in U.UNITS:
                raise ExprSyntaxError(
                    "unit {!r} inside the value {!r}: write the unit once in brackets "
                    "after the value, e.g. NAME = 3 [{}]".format(val, self.text, val))
            if kind == "op" and val == "(" and prev[0] == "name":
                raise ExprSyntaxError("function calls like {}(...) are not supported in {!r}; "
                                      "only + - * / and parentheses".format(prev[1], self.text))
            raise ExprSyntaxError("unexpected {!r} in expression {!r}".format(val, self.text))
        return node

    def expr(self) -> Expr:
        node = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.take()[1]
            node = BinOp(op, node, self.term())
        return node

    def term(self) -> Expr:
        node = self.unary()
        while self.peek() in (("op", "*"), ("op", "/")):
            op = self.take()[1]
            node = BinOp(op, node, self.unary())
        return node

    def unary(self) -> Expr:
        if self.peek() == ("op", "-"):
            self.take()
            return Neg(self.unary())
        if self.peek() == ("op", "+"):
            self.take()
            return self.unary()
        return self.atom()

    def atom(self) -> Expr:
        kind, val = self.take()
        if kind == "num":
            return Num(float(val))
        if kind == "name":
            return Name(val)
        if (kind, val) == ("op", "("):
            node = self.expr()
            if self.take() != ("op", ")"):
                raise ExprSyntaxError("missing ')' in expression {!r}".format(self.text))
            return node
        if kind is None:
            raise ExprSyntaxError("expression {!r} ends unexpectedly".format(self.text))
        raise ExprSyntaxError("unexpected {!r} in expression {!r}".format(val, self.text))


def parse_expression(text: str) -> Expr:
    """Parse an arithmetic expression; raises :class:`ExprSyntaxError`."""
    return _Parser(text).parse()


def expression_names(node: Expr) -> list[str]:
    """Parameter names referenced by *node*, in order of first appearance."""
    out: list[str] = []

    def walk(n):
        if isinstance(n, Name):
            if n.name not in out:
                out.append(n.name)
        elif isinstance(n, Neg):
            walk(n.operand)
        elif isinstance(n, BinOp):
            walk(n.left)
            walk(n.right)

    walk(node)
    return out


class _EvalError(ValueError):
    pass


def _evaluate(node: Expr, env: dict[str, tuple[float, dict]]) -> tuple[float, dict]:
    """Evaluate to ``(value, dimension_vector)``; names come from *env*."""
    if isinstance(node, Num):
        return node.value, {}
    if isinstance(node, Name):
        return env[node.name]
    if isinstance(node, Neg):
        v, d = _evaluate(node.operand, env)
        return -v, d
    lv, ld = _evaluate(node.left, env)
    rv, rd = _evaluate(node.right, env)
    if node.op in "+-":
        if not U.dim_equal(ld, rd):
            raise _EvalError("cannot {} a {} and a {}".format(
                "add" if node.op == "+" else "subtract",
                U.dimension_name(ld), U.dimension_name(rd)))
        return (lv + rv if node.op == "+" else lv - rv), ld
    if node.op == "*":
        return lv * rv, U.dim_mul(ld, rd)
    if rv == 0:
        raise _EvalError("division by zero")
    return lv / rv, U.dim_div(ld, rd)


# --------------------------------------------------------------------------- #
# Document model
# --------------------------------------------------------------------------- #

@dataclass
class Entry:
    name: str
    group: str
    line: int
    kind: str                          # "number" | "string" | "expr" | "list"
    value_text: str                    # normalized source text of the value
    unit: str
    description: str
    number: float | None = None
    string: str | None = None
    expr: Expr | None = None
    items: list[tuple[str, float]] = field(default_factory=list)

    @property
    def is_sweep(self) -> bool:
        return self.group == SWEEP


@dataclass
class Group:
    name: str
    line: int
    entries: list[Entry] = field(default_factory=list)


@dataclass
class ParamsDoc:
    title_slug: str | None = None
    title_line: int | None = None
    groups: list[Group] = field(default_factory=list)
    syntax_issues: list[Issue] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    @property
    def entries(self) -> list[Entry]:
        """Parameter definitions (everything except the Sweep group), in order."""
        return [e for g in self.groups if g.name != SWEEP for e in g.entries]

    @property
    def sweeps(self) -> list[Entry]:
        return [e for g in self.groups if g.name == SWEEP for e in g.entries]

    def entry(self, name: str) -> Entry | None:
        for e in self.entries:
            if e.name == name:
                return e
        return None

    def group(self, name: str) -> Group | None:
        for g in self.groups:
            if g.name == name:
                return g
        return None


@dataclass
class ResolvedParam:
    name: str
    value_si: Any                       # float (SI, angles in deg) or str
    storage_value: Any                  # float in STORAGE_UNIT or str
    unit: str
    dimension: str
    is_string: bool
    expr: str | None                    # source expression, None for literals
    group: str = ""
    line: int = 0

    def to_dict(self) -> dict:
        return {"name": self.name, "value_si": self.value_si,
                "storage_value": self.storage_value, "unit": self.unit,
                "storage_unit": U.STORAGE_UNIT.get(self.dimension, "-"),
                "dimension": self.dimension, "is_string": self.is_string,
                "expr": self.expr, "group": self.group, "line": self.line}


@dataclass
class SweepValue:
    text: str
    number: float
    unit: str
    value_si: float
    storage_value: float
    label: str                         # e.g. "3mm" -> folder "<PARAM>=3mm"


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #

class _LineError(ValueError):
    pass


def _split_value(rest: str, group: str) -> tuple[str, str, str]:
    """Split the text after ``=`` into (kind_hint, value_text, remainder)."""
    s = rest.lstrip()
    if s.startswith('"'):
        end = s.find('"', 1)
        if end < 0:
            raise _LineError("unterminated string: close the quote, e.g. NAME = \"FR4\" [-]")
        return "string", s[: end + 1], s[end + 1:]
    if s.startswith("["):
        end = s.find("]")
        if group != SWEEP:
            if end >= 0 and "," not in s[: end] and _unit_like(s[1:end]):
                raise _LineError("missing value before the unit: write NAME = <value> [unit]")
            raise _LineError("value lists are only allowed in the ## Sweep group")
        if end < 0:
            raise _LineError("missing ']' closing the value list")
        return "list", s[: end + 1], s[end + 1:]
    cut = len(s)
    for ch in "[#":
        pos = s.find(ch)
        if 0 <= pos < cut:
            cut = pos
    return "plain", s[:cut].strip(), s[cut:]


def _unit_like(text: str) -> bool:
    t = text.strip()
    return t in U.UNITS or bool(U.suggest_units(t)) or t == ""


def _parse_entry(raw: str, lineno: int, group: str) -> Entry:
    m = _ENTRY_HEAD_RE.match(raw)
    if not m:
        if "=" in raw:
            raise _LineError("invalid parameter name {!r}: use UPPER_SNAKE_CASE like "
                             "CYLINDER_DIAMETER".format(raw.split("=", 1)[0].strip()))
        raise _LineError("cannot read {!r}: expected NAME = value [unit]  # description".format(
            raw.strip()))
    name = m.group(1)
    hint, value_text, rem = _split_value(raw[m.end():], group)
    if group == SWEEP and hint != "list":
        raise _LineError("Sweep lines list explicit values: {} = [v1, v2, ...] [unit]".format(name))
    if hint == "plain" and not value_text:
        raise _LineError("missing value for {}: write {} = <value> [unit]  # description".format(
            name, name))
    rem = rem.lstrip()
    if not rem.startswith("["):
        raise _LineError("missing unit for {}: add it in brackets after the value, e.g. "
                         "{} = {} [mm]; use [-] for dimensionless values".format(
                             name, name, value_text))
    end = rem.find("]")
    if end < 0:
        raise _LineError("missing ']' after the unit")
    unit = rem[1:end].strip()
    rem = rem[end + 1:].strip()
    description = ""
    if rem:
        if not rem.startswith("#"):
            raise _LineError("unexpected text {!r} after the unit; descriptions start with "
                             "'#'".format(rem))
        description = rem[1:].strip()

    entry = Entry(name=name, group=group, line=lineno, kind="number",
                  value_text=value_text, unit=unit, description=description)
    if hint == "string":
        entry.kind = "string"
        entry.string = value_text[1:-1]
    elif hint == "list":
        entry.kind = "list"
        inner = value_text[1:-1].strip()
        items = []
        if inner:
            for part in inner.split(","):
                p = part.strip()
                if not _NUMBER_RE.match(p):
                    raise _LineError("sweep value {!r} is not a plain number; Sweep lists "
                                     "hold numbers only".format(p))
                items.append((p, float(p)))
        entry.items = items
        entry.value_text = "[" + ", ".join(t for t, _ in items) + "]"
    elif _NUMBER_RE.match(value_text):
        entry.number = float(value_text)
    else:
        entry.kind = "expr"
        entry.value_text = " ".join(value_text.split())
        try:
            entry.expr = parse_expression(value_text)
        except ExprSyntaxError as exc:
            raise _LineError(str(exc)) from None
    return entry


def parse_params(text: str) -> ParamsDoc:
    """Parse PARAMS.md text. Never raises; syntax problems land in ``syntax_issues``."""
    doc = ParamsDoc(lines=text.splitlines())
    current: Group | None = None
    seen_groups: dict[str, int] = {}
    for lineno, raw in enumerate(doc.lines, 1):
        s = raw.strip()
        if not s:
            continue
        if s.startswith("##"):
            name = s[2:].strip()
            if name.startswith("#"):
                doc.syntax_issues.append(_err(lineno, "only '# PARAMS — <slug>' and "
                                              "'## <Group>' headings are allowed", "heading"))
                continue
            if name not in GROUPS:
                close = [g for g in GROUPS if g.lower() == name.lower()]
                close = close or difflib.get_close_matches(name, GROUPS, n=1)
                msg = "unknown group {!r}; allowed groups: {}".format(name, ", ".join(GROUPS))
                if close:
                    msg += " (did you mean {!r}?)".format(close[0])
                doc.syntax_issues.append(_err(lineno, msg, "unknown_group"))
            elif name in seen_groups:
                doc.syntax_issues.append(_err(
                    lineno, "group {!r} appears twice (first on line {}); keep one heading "
                    "per group".format(name, seen_groups[name]), "duplicate_group"))
            seen_groups.setdefault(name, lineno)
            current = Group(name, lineno)
            doc.groups.append(current)
            continue
        if s.startswith("#"):
            m = _TITLE_RE.match(s)
            if m and doc.title_slug is None and not doc.groups:
                doc.title_slug = m.group(1)
                doc.title_line = lineno
            elif m:
                doc.syntax_issues.append(_err(lineno, "the '# PARAMS — <slug>' title must be "
                                              "the first line and appear once", "title"))
            else:
                doc.syntax_issues.append(_err(
                    lineno, "comment lines are not allowed; put the description after the "
                    "unit: NAME = 3 [mm]  # description", "comment"))
            continue
        if current is None:
            doc.syntax_issues.append(_err(lineno, "parameter line before any '## <Group>' "
                                          "heading; add e.g. '## Model' above it", "no_group"))
            continue
        try:
            current.entries.append(_parse_entry(raw, lineno, current.name))
        except _LineError as exc:
            doc.syntax_issues.append(_err(lineno, str(exc), "syntax"))
    return doc


# --------------------------------------------------------------------------- #
# Validation / resolution
# --------------------------------------------------------------------------- #

def _unit_suffix(name: str) -> str | None:
    for suf in _UNIT_SUFFIXES:
        if name.endswith("_" + suf) and len(name) > len(suf) + 1:
            return suf
    return None


def _analyze(doc: ParamsDoc) -> tuple[list[Issue], dict[str, ResolvedParam]]:
    issues = list(doc.syntax_issues)
    if doc.title_slug is None:
        issues.append(_warn(None, "missing title line '# PARAMS — <project_slug>'", "title"))

    defs: dict[str, Entry] = {}
    for e in doc.entries:
        if e.name in defs:
            issues.append(_err(e.line, "duplicate name {} (first defined on line {}); names "
                               "must be unique across all groups".format(
                                   e.name, defs[e.name].line), "duplicate"))
            continue
        defs[e.name] = e

    unit_ok: dict[str, bool] = {}
    for e in doc.entries + doc.sweeps:
        if not _NAME_RE.match(e.name):
            issues.append(_err(e.line, "name {!r} must be UPPER_SNAKE_CASE (e.g. {})".format(
                e.name, re.sub(r"[^A-Z0-9_]", "_", e.name.upper())), "name"))
        if not e.unit:
            issues.append(_err(e.line, "unit missing for {}: write [-] for dimensionless "
                               "values".format(e.name), "unit_missing"))
            unit_ok[id(e)] = False
        elif e.unit not in U.UNITS:
            issues.append(_err(e.line, U.unknown_unit_message(e.unit), "unit_unknown"))
            unit_ok[id(e)] = False
        else:
            unit_ok[id(e)] = True
        if e.is_sweep:
            continue
        suffix = _unit_suffix(e.name)
        if suffix:
            issues.append(_err(e.line, "name {} ends in a unit (_{}); drop the suffix and keep "
                               "the unit in brackets: {} = ... [{}]".format(
                                   e.name, suffix, e.name[: -len(suffix) - 1],
                                   e.unit or "unit"), "unit_suffix"))
        if not e.description:
            issues.append(_err(e.line, "description missing for {}: add '# what it is' after "
                               "the unit".format(e.name), "description"))
        if e.kind == "string" and e.unit and e.unit != "-":
            issues.append(_err(e.line, "string value of {} must use unit [-], not [{}]".format(
                e.name, e.unit), "string_unit"))

    # Resolve in dependency order with cycle detection.
    env: dict[str, tuple[float, dict]] = {}
    resolved: dict[str, ResolvedParam] = {}
    state: dict[str, str] = {}          # name -> "visiting" | "done" | "failed"
    reported_cycles: set[frozenset] = set()

    def fail(name):
        state[name] = "failed"
        return False

    def visit(name: str, stack: list[str]) -> bool:
        st = state.get(name)
        if st == "done":
            return True
        if st == "failed":
            return False
        if st == "visiting":
            cycle = stack[stack.index(name):] + [name]
            key = frozenset(cycle)
            if key not in reported_cycles:
                reported_cycles.add(key)
                issues.append(_err(defs[name].line, "circular definition: {}".format(
                    " -> ".join(cycle)), "cycle"))
            for n in cycle:
                state[n] = "failed"
            return False
        e = defs[name]
        state[name] = "visiting"
        stack.append(name)
        try:
            ok = _resolve_entry(e, stack)
        finally:
            stack.pop()
        if state.get(name) == "failed":
            return False
        state[name] = "done" if ok else "failed"
        return ok

    def _resolve_entry(e: Entry, stack: list[str]) -> bool:
        if not unit_ok.get(id(e)):
            return False
        dim = U.UNITS[e.unit][0]
        if e.kind == "string":
            resolved[e.name] = ResolvedParam(e.name, e.string, e.string, e.unit,
                                             "dimensionless", True, None, e.group, e.line)
            return True
        if e.kind == "number":
            v = U.to_si(e.number, e.unit)
            env[e.name] = (v, U.dim_vector(dim))
            resolved[e.name] = ResolvedParam(e.name, v, U.si_to_storage(v, dim), e.unit, dim,
                                             False, None, e.group, e.line)
            return True
        names = expression_names(e.expr)
        ok = True
        for n in names:
            if n not in defs:
                close = difflib.get_close_matches(n, list(defs), n=1)
                hint = " (did you mean {}?)".format(close[0]) if close else ""
                issues.append(_err(e.line, "unknown name {} in expression {!r}{}".format(
                    n, e.value_text, hint), "unknown_name"))
                ok = False
            elif defs[n].kind == "string":
                issues.append(_err(e.line, "{} is a string and cannot be used in the "
                                   "expression {!r}".format(n, e.value_text), "string_in_expr"))
                ok = False
        if not ok:
            return False
        for n in names:
            if not visit(n, stack):
                return False
        try:
            value, vec = _evaluate(e.expr, env)
        except _EvalError as exc:
            issues.append(_err(e.line, "{} in {} = {}".format(exc, e.name, e.value_text),
                               "dimension"))
            return False
        if not names:
            value, vec = U.to_si(value, e.unit), U.dim_vector(dim)
        elif not U.dim_equal(vec, U.dim_vector(dim)):
            issues.append(_err(e.line, "{} = {} is a {} but its unit [{}] is a {}; numbers "
                               "inside expressions are dimensionless".format(
                                   e.name, e.value_text, U.dimension_name(vec), e.unit, dim),
                               "dimension"))
            return False
        if not math.isfinite(value):
            issues.append(_err(e.line, "{} evaluates to a non-finite number".format(e.name),
                               "non_finite"))
            return False
        env[e.name] = (value, vec)
        resolved[e.name] = ResolvedParam(e.name, value, U.si_to_storage(value, dim), e.unit,
                                         dim, False, e.value_text, e.group, e.line)
        return True

    for name in defs:
        visit(name, [])

    seen_sweeps: dict[str, int] = {}
    for s in doc.sweeps:
        if s.name in seen_sweeps:
            issues.append(_err(s.line, "{} is swept twice (first on line {})".format(
                s.name, seen_sweeps[s.name]), "sweep_duplicate"))
            continue
        seen_sweeps[s.name] = s.line
        target = defs.get(s.name)
        if target is None:
            close = difflib.get_close_matches(s.name, list(defs), n=1)
            hint = " (did you mean {}?)".format(close[0]) if close else ""
            issues.append(_err(s.line, "sweep references unknown parameter {}{}; define it in "
                               "another group first".format(s.name, hint), "sweep_unknown"))
            continue
        if target.kind == "string":
            issues.append(_err(s.line, "{} is a string parameter and cannot be swept".format(
                s.name), "sweep_string"))
            continue
        if not s.items:
            issues.append(_err(s.line, "sweep list for {} is empty".format(s.name),
                               "sweep_empty"))
        if unit_ok.get(id(s)) and unit_ok.get(id(target)):
            sd, td = U.UNITS[s.unit][0], U.UNITS[target.unit][0]
            if sd != td:
                issues.append(_err(s.line, "sweep unit [{}] is a {} but {} is a {} ([{}])".format(
                    s.unit, sd, s.name, td, target.unit), "sweep_dimension"))
        if target.kind == "expr":
            issues.append(_warn(s.line, "{} is defined by an expression; sweeping it replaces "
                                "the expression with each value".format(s.name), "sweep_expr"))
        if len(set(v for _, v in s.items)) != len(s.items):
            issues.append(_warn(s.line, "sweep list for {} has duplicate values".format(s.name),
                                "sweep_duplicate_value"))

    issues.sort(key=lambda i: (i.line is None, i.line or 0, i.severity != "error"))
    return issues, resolved


def validate(doc: ParamsDoc) -> list[Issue]:
    """All errors and warnings of *doc*, sorted by line."""
    return _analyze(doc)[0]


def errors(issues: Iterable[Issue]) -> list[Issue]:
    return [i for i in issues if i.severity == "error"]


def resolve(doc: ParamsDoc) -> dict[str, ResolvedParam]:
    """Resolve every parameter; raises :class:`ParamsError` if *doc* has errors."""
    issues, resolved = _analyze(doc)
    errs = errors(issues)
    if errs:
        raise ParamsError(errs)
    return {e.name: resolved[e.name] for e in doc.entries}


def sweep_points(doc: ParamsDoc, name: str | None = None) -> tuple[str, list[SweepValue]]:
    """Values of a Sweep line (the only one when *name* is None)."""
    issues, _ = _analyze(doc)
    errs = errors(issues)
    if errs:
        raise ParamsError(errs)
    sweeps = doc.sweeps
    if name is None:
        if not sweeps:
            raise ParamsError("PARAMS.md has no ## Sweep entries")
        if len(sweeps) > 1:
            raise ParamsError("several parameters are swept ({}); choose one".format(
                ", ".join(s.name for s in sweeps)))
        entry = sweeps[0]
    else:
        matches = [s for s in sweeps if s.name == name]
        if not matches:
            raise ParamsError("{} has no ## Sweep line".format(name))
        entry = matches[0]
    dim = U.UNITS[entry.unit][0]
    unit_label = "" if entry.unit == "-" else entry.unit.replace("/", "_per_")
    values = []
    for text, number in entry.items:
        v = U.to_si(number, entry.unit)
        values.append(SweepValue(text, number, entry.unit, v, U.si_to_storage(v, dim),
                                 text + unit_label))
    return entry.name, values


# --------------------------------------------------------------------------- #
# Rendering / editing
# --------------------------------------------------------------------------- #

def _format_number(value: float) -> str:
    if isinstance(value, int) or (float(value).is_integer() and abs(value) < 1e15):
        return str(int(value))
    return format(float(value), ".15g")


def _entry_left(e: Entry, width: int) -> str:
    if e.kind == "string":
        value = '"{}"'.format(e.string)
    else:
        value = e.value_text
    return "{} = {} [{}]".format(e.name.ljust(width), value, e.unit)


def render(doc: ParamsDoc) -> str:
    """Canonical text of *doc* (``=`` and ``#`` aligned per group). Stable under re-parse."""
    if doc.syntax_issues:
        raise ParamsError(doc.syntax_issues)
    out: list[str] = []
    if doc.title_slug is not None:
        out += ["# PARAMS \u2014 {}".format(doc.title_slug), ""]
    for g in doc.groups:
        out.append("## {}".format(g.name))
        if g.entries:
            width = max(len(e.name) for e in g.entries)
            lefts = [_entry_left(e, width) for e in g.entries]
            col = max(len(s) for s in lefts)
            for e, left in zip(g.entries, lefts):
                if e.description:
                    out.append("{}  # {}".format(left.ljust(col), e.description))
                else:
                    out.append(left)
        out.append("")
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out) + "\n"


def _value_text(value: Any, existing: Entry | None) -> str:
    if isinstance(value, bool):
        raise ParamsError("a boolean is not a valid parameter value; use 0/1 [-]")
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ParamsError("value must be finite")
        return _format_number(value)
    if isinstance(value, str):
        v = value.strip()
        if not v:
            raise ParamsError("empty value")
        if v.startswith('"'):
            if len(v) < 2 or not v.endswith('"') or '"' in v[1:-1]:
                raise ParamsError("strings are written \"text\" and cannot contain quotes")
            return v
        if _NUMBER_RE.match(v):
            return v
        if existing is not None and existing.kind == "string":
            if '"' in v:
                raise ParamsError("strings cannot contain quotes")
            return '"{}"'.format(v)
        try:
            parse_expression(v)
        except ExprSyntaxError as exc:
            raise ParamsError(str(exc)) from None
        return " ".join(v.split())
    raise ParamsError("unsupported value type {}".format(type(value).__name__))


def _rewrite_line(old: str, name: str, value_text: str, unit: str, description: str) -> str:
    m = _ENTRY_HEAD_RE.match(old) if old is not None else None
    head = old[: m.end()] if m else "{} = ".format(name)
    if not head.endswith(" "):
        head += " "
    left = "{}{} [{}]".format(head, value_text, unit)
    if not description:
        return left
    col = old.find("#") if old is not None and m else -1
    if col > len(left) + 1:
        left = left.ljust(col)
    else:
        left += "  "
    return "{}# {}".format(left, description)


def set_value(text: str, name: str, value: Any, unit: str | None = None, *,
              group: str | None = None, description: str | None = None) -> str:
    """Return *text* with parameter *name* set to *value*, touching only that line.

    *value* is a number, an expression string, or a quoted string (an unquoted
    string is quoted automatically when the parameter already is a string).
    *unit* defaults to the current unit. A list/tuple *value* sets the
    ``## Sweep`` line of *name* (created if missing). A parameter that does not
    exist yet is appended to *group* (required, created if missing) with the
    required *description*.
    """
    doc = parse_params(text)
    lines = text.splitlines()
    trailing_nl = text.endswith("\n") or not text
    if not _NAME_RE.match(name):
        raise ParamsError("invalid parameter name {!r}: use UPPER_SNAKE_CASE".format(name))

    if isinstance(value, (list, tuple)):
        target_group = SWEEP
        existing = next((s for s in doc.sweeps if s.name == name), None)
        base = doc.entry(name)
        if not value:
            raise ParamsError("sweep list for {} is empty".format(name))
        items = []
        for v in value:
            if isinstance(v, bool) or not isinstance(v, (int, float, str)):
                raise ParamsError("sweep values must be numbers")
            t = _format_number(v) if not isinstance(v, str) else v.strip()
            if not _NUMBER_RE.match(t):
                raise ParamsError("sweep value {!r} is not a plain number".format(v))
            items.append(t)
        value_text = "[" + ", ".join(items) + "]"
        unit = unit or (existing.unit if existing else base.unit if base else None)
        desc = description if description is not None else (existing.description if existing
                                                            else "")
    else:
        existing = doc.entry(name)
        target_group = existing.group if existing else group
        value_text = _value_text(value, existing)
        if existing is not None and existing.kind == "string" and unit is None:
            unit = "-"
        unit = unit or (existing.unit if existing else None)
        if value_text.startswith('"'):
            unit = unit or "-"
        desc = description if description is not None else (existing.description if existing
                                                            else None)
        if existing is None:
            if group is None:
                raise ParamsError("unknown parameter {}; to add it pass group= (one of {}) and "
                                  "description=".format(name, ", ".join(GROUPS[:-1])))
            if group not in GROUPS or group == SWEEP:
                raise ParamsError("group must be one of {}".format(", ".join(GROUPS[:-1])))
            if not desc:
                raise ParamsError("a description is required for new parameter {}".format(name))
    if not unit:
        raise ParamsError("unit required for {} (use '-' for dimensionless)".format(name))
    if unit not in U.UNITS:
        raise ParamsError(U.unknown_unit_message(unit))

    if existing is not None:
        idx = existing.line - 1
        lines[idx] = _rewrite_line(lines[idx], name, value_text, unit, desc or "")
    else:
        new_line = _rewrite_line(None, name, value_text, unit, desc or "")
        g = doc.group(target_group)
        if g is not None:
            last = g.entries[-1].line if g.entries else g.line
            lines.insert(last, new_line)
        else:
            sweep = doc.group(SWEEP)
            block = ["## {}".format(target_group), new_line, ""]
            if sweep is not None and target_group != SWEEP:
                lines[sweep.line - 1: sweep.line - 1] = block
            else:
                while lines and not lines[-1].strip():
                    lines.pop()
                if lines:
                    lines.append("")
                lines += block[:2]
    new_text = "\n".join(lines) + ("\n" if trailing_nl else "")
    new_doc = parse_params(new_text)
    if new_doc.syntax_issues:
        raise ParamsError(new_doc.syntax_issues)
    return new_text


def template(slug: str) -> str:
    """A fresh PARAMS.md with every group heading and the mandatory cell cap."""
    out = ["# PARAMS \u2014 {}".format(slug), ""]
    for g in GROUPS:
        out.append("## {}".format(g))
        if g == "Simulation":
            out.append("MAX_NUM_CELLS = 1e6 [-]  # hard cap on the number of grid cells")
        out.append("")
    return "\n".join(out[:-1]) + "\n"
