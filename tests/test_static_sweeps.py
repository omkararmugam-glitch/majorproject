"""Two static sweeps that stop an error class, not one error.

1. **Signature consistency.** Every call in ``app/`` to a function that lives in ANOTHER module (``app.*`` or ``src.*``)
   is bound against the callee's real signature (``inspect.Signature.bind``). ``render() got an unexpected keyword
   argument 'prelude'`` was one of these: a caller updated without its callee.
2. **Theme token completeness.** Every token key used anywhere in ``app/`` (``token("x")``, an alias such as
   ``t = theme.token`` then ``t("x")``, a CSS ``var(--x)``, the palette map) exists in EVERY theme dictionary.

Run directly for the counts:  python tests/test_static_sweeps.py
"""
from __future__ import annotations

import ast
import importlib
import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
APP = ROOT / "app"


def _app_files() -> list[Path]:
    return sorted(p for p in APP.rglob("*.py") if "__pycache__" not in p.parts)


def _module_name(path: Path) -> str:
    return ".".join(path.relative_to(ROOT).with_suffix("").parts)


# --------------------------------------------------------------------------- 1. signatures
class _Calls(ast.NodeVisitor):
    """Collect (callee object, call node) for calls that resolve to a function in another project module."""

    def __init__(self, module: str):
        self.module = module
        self.aliases: dict[str, str] = {}          # local name -> "pkg.mod" (a module) or "pkg.mod:attr" (an object)
        self.calls: list[tuple[str, ast.Call]] = []

    @staticmethod
    def _ours(mod: str) -> bool:
        return mod.split(".")[0] in ("app", "src")

    def visit_Import(self, node):
        for a in node.names:
            if self._ours(a.name):
                self.aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]

    def visit_ImportFrom(self, node):
        if node.level or not node.module or not self._ours(node.module):
            return
        for a in node.names:
            local = a.asname or a.name
            full = f"{node.module}.{a.name}"
            try:
                importlib.import_module(full)
                self.aliases[local] = full                       # a submodule
            except ImportError:
                self.aliases[local] = f"{node.module}:{a.name}"  # an object in the module

    def visit_Call(self, node):
        target = self._resolve(node.func)
        if target:
            self.calls.append((target, node))
        self.generic_visit(node)

    def _resolve(self, f) -> str | None:
        if isinstance(f, ast.Name):
            return self.aliases.get(f.id) if ":" in self.aliases.get(f.id, "") else None
        if isinstance(f, ast.Attribute):
            parts = []
            while isinstance(f, ast.Attribute):
                parts.append(f.attr)
                f = f.value
            if not isinstance(f, ast.Name) or f.id not in self.aliases:
                return None
            base = self.aliases[f.id]
            parts.reverse()
            if ":" in base:                                       # attribute of an imported object: a method; skip
                return None
            return f"{base}:{'.'.join(parts)}"
        return None


def _lookup(target: str):
    mod, attr = target.split(":")
    obj = importlib.import_module(mod)
    for part in attr.split("."):
        if inspect.ismodule(obj) and not hasattr(obj, part):
            try:
                obj = importlib.import_module(f"{obj.__name__}.{part}")
                continue
            except ImportError:
                return None
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def signature_mismatches() -> tuple[int, list[str]]:
    """(cross-module calls checked, mismatches as 'file:line callee: reason')."""
    checked, bad = 0, []
    for path in _app_files():
        mod = _module_name(path)
        v = _Calls(mod)
        v.visit(ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path)))
        for target, call in v.calls:
            if target.split(":")[0] == mod:
                continue
            try:
                obj = _lookup(target)
            except Exception:
                continue
            if obj is None:
                if target.split(":")[1].count(".") == 0:          # a module attribute that does not exist at all
                    bad.append(f"{path.relative_to(ROOT)}:{call.lineno} {target}: no such attribute")
                continue
            if not callable(obj) or isinstance(obj, type) and issubclass(obj, BaseException):
                continue
            if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
                continue                                          # *args / **kwargs at the call: not statically bindable
            try:
                sig = inspect.signature(obj)
            except (TypeError, ValueError):
                continue
            checked += 1
            try:
                sig.bind(*[None] * len(call.args), **{k.arg: None for k in call.keywords})
            except TypeError as exc:
                bad.append(f"{path.relative_to(ROOT)}:{call.lineno} {target.replace(':', '.')}{sig}: {exc}")
    return checked, bad


def test_every_cross_module_call_in_app_matches_its_definition():
    checked, bad = signature_mismatches()
    assert checked > 200, f"the sweep resolved only {checked} calls: it is not exercising app/"
    assert not bad, "\n".join(bad)


# --------------------------------------------------------------------------- 2. theme tokens
_CALL = re.compile(r"""\b(?:theme\.)?token\(\s*["']([a-z_]+)["']""")
_VAR = re.compile(r"var\(--([a-z][a-z0-9-]*)\)")


def used_tokens() -> dict[str, set[str]]:
    """Every theme token key used in app/, with the files that use it."""
    from app import theme as T
    used: dict[str, set[str]] = {}
    non_token_vars = {f"space-{k}" for k in T.SPACE} | {"radius", "font-ui", "font-mono"}
    for path in _app_files():
        text = path.read_text(encoding="utf-8-sig")
        keys = set(_CALL.findall(text))
        # local aliases of token: ``t = theme.token`` / ``from app.theme import token as tk``
        aliases = set(re.findall(r"^\s*(\w+)\s*=\s*(?:theme\.|T\.)?token\s*$", text, re.M))
        aliases |= set(re.findall(r"from app\.theme import [^\n]*\btoken as (\w+)", text))
        for a in aliases:
            keys |= set(re.findall(rf"\b{re.escape(a)}\(\s*[\"']([a-z_]+)[\"']", text))
        keys |= {v.replace("-", "_") for v in _VAR.findall(text) if v not in non_token_vars}
        for k in keys:
            used.setdefault(k, set()).add(str(path.relative_to(ROOT)))
    for k in T.PALETTE.values():
        used.setdefault(k, set()).add("app/theme.py PALETTE")
    return used


def missing_tokens() -> list[str]:
    from app import theme as T
    return [f"{k!r} (used in {', '.join(sorted(files))}) is missing from theme {name!r}"
            for k, files in sorted(used_tokens().items()) for name, t in T.THEMES.items() if k not in t]


def test_every_used_theme_token_exists_in_every_theme():
    used = used_tokens()
    assert {"series_model", "series_data", "text_muted", "state_error"} <= set(used), "the sweep found too few tokens"
    assert not missing_tokens(), "\n".join(missing_tokens())


def test_every_theme_defines_the_same_tokens():
    from app import theme as T
    keys = {name: set(t) for name, t in T.THEMES.items()}
    union = set().union(*keys.values())
    assert all(k == union for k in keys.values()), {n: sorted(union - k) for n, k in keys.items() if k != union}


def test_a_missing_token_names_the_token_and_the_theme():
    import pytest
    from app import theme as T
    with pytest.raises(T.MissingToken) as e:
        T.token("no_such_token", theme="emerald")
    assert "no_such_token" in str(e.value) and "emerald" in str(e.value)
    assert isinstance(e.value, KeyError)                         # callers catching KeyError still do


if __name__ == "__main__":
    n, bad = signature_mismatches()
    print(f"signature sweep: {n} cross-module calls checked, {len(bad)} mismatches")
    for b in bad:
        print("  ", b)
    used = used_tokens()
    miss = missing_tokens()
    print(f"theme sweep: {len(used)} token keys used, {len(miss)} missing")
    for m in miss:
        print("  ", m)
