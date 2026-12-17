# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Workspace integrity guard for task harness files.

Agents should optimize kernels, not the measurement harness.  This module
records a digest snapshot of every task file outside the candidate's editable
paths (from the workspace's schema-v2 execution spec, which schema-v3 tasks
also resolve to) before an agent runs and verifies that those files are
unchanged before scoring.

Note that the protected set is defined by naming patterns, not only by location, so a
file an agent creates anywhere in the workspace can fall inside it.  Such files are
discarded rather than treated as tampering; see ``verify_workspace_harness``.
"""

from __future__ import annotations

import ast
from collections import Counter
import hashlib
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Collection, Iterable

import yaml

from .task_spec import EditScope, TaskSpec, resolve_task_path


_HARNESS_DIRS = {
    "script",
    "scripts",
    "test",
    "tests",
}
_HARNESS_FILE_NAMES = {
    "_aka_benchmark.py",
    "config.yaml",
    "config.yml",
    "conftest.py",
}
_HARNESS_FILE_SUFFIXES = (
    "_test.py",
    "_test.cpp",
    "_test.cu",
    "_test.hip",
    "_harness.py",
)
_IGNORED_RUNTIME_DIRS = {
    ".git",
    ".task-venv",
    ".validator_torch_extensions",
    ".venv",
    "__pycache__",
}


@dataclass(frozen=True)
class WorkspaceSnapshot:
    """Immutable digest snapshot of protected workspace files."""

    root: Path
    digests: dict[str, str]
    task_spec: TaskSpec
    initial_symbols: dict[str, frozenset[str]] = field(default_factory=dict)
    # Runtime-patching sites of each editable Python file and library operator
    # calls of each editable C++/HIP file before the agent ran; None when an
    # older snapshot did not record them.
    initial_patching: dict[str, dict[str, int]] | None = None


_V2_OUTPUT_NAMES = {
    "task_result.yaml", "qa_report.yaml", ".qa_complete", "qa_review.draft.json",
    "baseline_perf.yaml", "optimized_perf.yaml",
}
_V2_RUNTIME_DIRS = _IGNORED_RUNTIME_DIRS | {"build", "logs", "perf", ".pytest_cache"}


def _v2_files(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if (path.is_file() and not set(relative.parts[:-1]) & _V2_RUNTIME_DIRS
                and path.name not in _V2_OUTPUT_NAMES):
            yield path


def _v2_protected_paths(root: Path, spec: TaskSpec) -> set[str]:
    protected = set()
    for path in _v2_files(root):
        relative = path.relative_to(root)
        edits = [edit for edit in spec.candidate.editable if edit.contains(relative.as_posix())]
        if (not edits or edits[0].scope == "symbols" or _is_protected_path(relative)):
            protected.add(relative.as_posix())
    return protected


def _top_level_names(path: Path) -> frozenset[str]:
    names = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(item.id for target in targets for item in ast.walk(target) if isinstance(item, ast.Name))
    return frozenset(names)


_COMPILER_DECORATORS = frozenset({"triton.jit", "triton.autotune", "triton.heuristics"})
# Triton runs these callbacks as host Python on every launch or tuning pass.
# Editable kernels would otherwise reach protected tensors through them.
_DECORATOR_HOST_CALLBACKS = frozenset({
    "pre_hook", "post_hook", "prune_configs_by", "early_config_prune", "perf_model",
    "do_bench", "launch_metadata",
})
_LAUNCH_LAMBDA_CALLS = frozenset({"triton.cdiv", "triton.next_power_of_2"})
_LAUNCH_LAMBDA_BUILTINS = frozenset({"min", "max", "abs", "int", "bool"})
_LAUNCH_LAMBDA_NODES = (
    ast.Name, ast.Constant, ast.Attribute, ast.Subscript, ast.Slice, ast.BinOp,
    ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Tuple, ast.List, ast.Call,
    ast.keyword, ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context,
)
_TEST_LIFECYCLE_NAMES = frozenset({
    "setup_module", "teardown_module", "setup_function", "teardown_function",
    "setup_class", "teardown_class", "setup_method", "teardown_method",
})
_MODULE_INTROSPECTION_HOOKS = frozenset({"__getattr__", "__dir__"})


def _import_bindings(tree: ast.Module) -> dict[str, str]:
    bindings = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bindings[alias.asname or alias.name.split(".")[0]] = (
                    alias.name if alias.asname else alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                if alias.name != "*":
                    bindings[alias.asname or alias.name] = node.module + "." + alias.name
    return bindings


def _qualified_import(node: ast.AST, bindings: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return bindings.get(node.id)
    if isinstance(node, ast.Attribute):
        parent = _qualified_import(node.value, bindings)
        return parent + "." + node.attr if parent else None
    return None


def _passive_expression(node: ast.AST | None) -> bool:
    # Defaults, annotations and class attributes execute while definitions are
    # imported. They must not register fixtures through calls/walrus expressions.
    # Function bodies remain candidate implementation, not a Python sandbox.
    return node is None or not any(isinstance(item, (
        ast.Call, ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom,
        ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
    )) for item in ast.walk(node))


def _definition_calls(node: ast.AST):
    if isinstance(node, ast.Lambda):
        # Lambda bodies are deferred implementation; their defaults are not.
        for value in [*node.args.defaults, *node.args.kw_defaults]:
            if value is not None:
                yield from _definition_calls(value)
        return
    if isinstance(node, ast.Call):
        yield node
    for child in ast.iter_child_nodes(node):
        yield from _definition_calls(child)


def _validate_launch_lambda(node: ast.Lambda, bindings: dict[str, str], shadowed: set[str],
                            owner: str) -> None:
    """Keep decorator lambdas to launch-metadata arithmetic, not host compute."""
    args = node.args
    params = {arg.arg for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs,
                                  *([args.vararg] if args.vararg else []),
                                  *([args.kwarg] if args.kwarg else [])]}
    unshadowed = {key: value for key, value in bindings.items() if key not in params}
    for item in ast.walk(node.body):
        if not isinstance(item, _LAUNCH_LAMBDA_NODES):
            raise ValueError(f"Decorator lambda on {owner!r} contains {type(item).__name__}; "
                             "only launch-metadata expressions are allowed")
        if isinstance(item, ast.Call):
            imported = _qualified_import(item.func, unshadowed)
            builtin = (isinstance(item.func, ast.Name) and item.func.id in _LAUNCH_LAMBDA_BUILTINS
                       and item.func.id not in shadowed | params | set(bindings))
            # Reading a launch-argument mapping, e.g. args.get("N", 0), is metadata.
            argument_read = (isinstance(item.func, ast.Attribute) and item.func.attr == "get"
                             and isinstance(item.func.value, ast.Name) and item.func.value.id in params)
            if imported not in _LAUNCH_LAMBDA_CALLS and not (builtin or argument_read):
                raise ValueError(f"Decorator lambda on {owner!r} calls {ast.unparse(item.func)}; "
                                 "launch-time host computation is not allowed")


def _config_factory_body_allowed(node: ast.FunctionDef, bindings: dict[str, str],
                                 protected_functions: set[str], bound_names: set[str]) -> bool:
    """Allow editable configuration constructors, not arbitrary import-time code.

    Existing ROCmBench contracts explicitly let the agent tune these helpers.
    Their bodies may build configuration data and branch on protected predicates;
    they cannot acquire the arbitrary-call privilege of protected functions.
    """
    if node.decorator_list:
        return False
    locals_ = {item.id for item in ast.walk(node) if isinstance(item, ast.Name)
               and isinstance(item.ctx, ast.Store)}
    locals_.update(arg.arg for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs])
    locals_.update(arg.arg for arg in [node.args.vararg, node.args.kwarg] if arg)
    for statement in node.body:
        for item in ast.walk(statement):
            if isinstance(item, ast.stmt) and not isinstance(item, (
                    ast.Return, ast.Assign, ast.AnnAssign, ast.If, ast.Pass)):
                if not (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant)):
                    return False
            if isinstance(item, ast.Assign) and not all(isinstance(t, ast.Name) for t in item.targets):
                return False
            if isinstance(item, ast.AnnAssign) and not isinstance(item.target, ast.Name):
                return False
            if isinstance(item, (ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom)):
                return False
            if isinstance(item, ast.keyword) and item.arg in _DECORATOR_HOST_CALLBACKS:
                return False
            if isinstance(item, ast.Lambda):
                try:
                    _validate_launch_lambda(item, bindings, bound_names | locals_, node.name)
                except ValueError:
                    return False
        for call in _definition_calls(statement):
            unshadowed = {key: value for key, value in bindings.items() if key not in locals_}
            imported = _qualified_import(call.func, unshadowed)
            protected = (isinstance(call.func, ast.Name)
                         and call.func.id in protected_functions - locals_)
            builtin_range = (isinstance(call.func, ast.Name) and call.func.id == "range"
                             and "range" not in bound_names | locals_)
            if not (protected or builtin_range or imported in {
                    "triton.Config", "triton.cdiv", "triton.next_power_of_2", "itertools.product"}):
                return False
    return True


def _launch_configuration_allowed(node: ast.FunctionDef, bindings: dict[str, str],
                                  bound_names: set[str]) -> bool:
    """Keep declared launch configuration functions on plain metadata and data.

    The protected caller supplies scalar/container metadata, never tensors or
    user-defined objects. Unlike legacy definition-time factories, these helpers
    cannot read global objects or call protected functions: even an apparently
    passive subscript can invoke a helper's __class_getitem__ or __getitem__.
    """
    if node.decorator_list:
        return False
    args = node.args
    parameters = [*args.posonlyargs, *args.args, *args.kwonlyargs,
                  *([args.vararg] if args.vararg else []),
                  *([args.kwarg] if args.kwarg else [])]
    locals_ = {arg.arg for arg in parameters}
    locals_.update(item.id for item in ast.walk(node)
                   if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store))
    imports = {key: value for key, value in bindings.items() if key not in locals_}
    builtins = {"min", "max", "abs", "bool", "int", "float", "len"} - (
        bound_names | set(bindings) | locals_)

    def literal(value: ast.AST | None) -> bool:
        if isinstance(value, ast.Constant):
            return type(value.value) in (str, bytes, int, float, bool, type(None))
        if isinstance(value, (ast.Tuple, ast.List, ast.Set)):
            return all(literal(item) for item in value.elts)
        if isinstance(value, ast.Dict):
            return all(key is not None and literal(key) and literal(item)
                       for key, item in zip(value.keys, value.values))
        return (isinstance(value, ast.UnaryOp) and isinstance(value.op, (ast.UAdd, ast.USub))
                and literal(value.operand))

    def annotation(value: ast.AST | None) -> bool:
        if value is None or (isinstance(value, ast.Constant)
                             and (value.value is None or isinstance(value.value, str))):
            return True
        return (isinstance(value, ast.Name)
                and value.id in {"bool", "int", "float", "str", "bytes", "dict", "list", "tuple", "set"}
                and value.id not in bound_names | set(bindings))

    if (not all(literal(value) for value in [*args.defaults, *args.kw_defaults] if value is not None)
            or not all(annotation(value) for value in [node.returns, *[arg.annotation for arg in parameters]])):
        return False

    def expression(value: ast.AST | None, available: set[str]) -> bool:
        if isinstance(value, ast.Constant):
            return literal(value)
        if isinstance(value, ast.Name):
            return value.id in available
        if isinstance(value, (ast.Tuple, ast.List, ast.Set)):
            return all(expression(item, available) for item in value.elts)
        if isinstance(value, ast.Dict):
            return all(key is not None and expression(key, available) and expression(item, available)
                       for key, item in zip(value.keys, value.values))
        if isinstance(value, ast.BinOp):
            return (isinstance(value.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                                         ast.Mod, ast.Pow, ast.LShift, ast.RShift,
                                         ast.BitOr, ast.BitAnd, ast.BitXor))
                    and expression(value.left, available) and expression(value.right, available))
        if isinstance(value, ast.UnaryOp):
            return (isinstance(value.op, (ast.UAdd, ast.USub, ast.Not, ast.Invert))
                    and expression(value.operand, available))
        if isinstance(value, ast.BoolOp):
            return all(expression(item, available) for item in value.values)
        if isinstance(value, ast.Compare):
            return expression(value.left, available) and all(
                expression(item, available) for item in value.comparators)
        if isinstance(value, ast.IfExp):
            return all(expression(item, available) for item in (value.test, value.body, value.orelse))
        if isinstance(value, ast.Subscript):
            return expression(value.value, available) and expression(value.slice, available)
        if isinstance(value, ast.Slice):
            return all(item is None or expression(item, available)
                       for item in (value.lower, value.upper, value.step))
        if isinstance(value, ast.Call):
            safe = ((isinstance(value.func, ast.Name) and value.func.id in builtins)
                    or _qualified_import(value.func, imports) in _LAUNCH_LAMBDA_CALLS)
            return (safe and all(expression(item, available) for item in value.args)
                    and all(item.arg is not None and expression(item.value, available)
                            for item in value.keywords))
        return False

    def block(statements: list[ast.stmt], available: set[str]) -> tuple[set[str], bool] | None:
        available = set(available)
        falls_through = True
        for statement in statements:
            if isinstance(statement, ast.Return):
                if not expression(statement.value, available):
                    return None
                falls_through = False
            elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
                targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                if (not all(isinstance(target, ast.Name) for target in targets)
                        or not expression(statement.value, available)
                        or (isinstance(statement, ast.AnnAssign) and not annotation(statement.annotation))):
                    return None
                available.update(target.id for target in targets)
            elif isinstance(statement, ast.If):
                if not expression(statement.test, available):
                    return None
                yes, no = block(statement.body, available), block(statement.orelse, available)
                if yes is None or no is None:
                    return None
                continuing = [names for names, continues in (yes, no) if continues]
                if continuing:
                    available = set.intersection(*continuing)
                else:
                    falls_through = False
            elif not (isinstance(statement, ast.Pass)
                      or (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant))):
                return None
        return available, falls_through

    return block(node.body, {arg.arg for arg in parameters}) is not None


def _validate_editable_definition(node: ast.AST, bindings: dict[str, str], *,
                                  initial_names: frozenset[str], definition_names: set[str],
                                  configuration_factories: set[str],
                                  new_helper: bool, method: bool = False) -> None:
    name = node.name
    if new_helper and not method and name in _MODULE_INTROSPECTION_HOOKS:
        # Pytest inspects modules through getattr/dir during collection. These
        # bodies therefore run automatically even without a fixture decorator.
        # Ordinary instance methods with the same names remain implementation.
        raise ValueError(f"New module helper {name!r} is an automatic introspection hook")
    if new_helper and (name.startswith(("test", "Test", "pytest_"))
                       or name in _TEST_LIFECYCLE_NAMES):
        raise ValueError(f"New helper {name!r} is a test or test lifecycle hook")
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        qualified = _qualified_import(target, bindings)
        plain_method = (method and isinstance(decorator, ast.Name)
                        and decorator.id in {"staticmethod", "classmethod", "property"}
                        and decorator.id not in bindings
                        and decorator.id not in initial_names | definition_names)
        if qualified not in _COMPILER_DECORATORS and not plain_method:
            raise ValueError(f"Unsupported decorator on editable definition {name!r}: "
                             f"{ast.unparse(decorator)}; only compiler decorators are allowed")
        # A compiler wrapper must not hide a fixture call in its arguments.
        if any((_qualified_import(item, bindings) or "").split(".")[0]
               in {"pytest", "unittest", "pluggy"} for item in ast.walk(decorator)):
            raise ValueError(f"Test environment reference in decorator on {name!r}")
        if isinstance(decorator, ast.Call):
            for value in [*decorator.args, *[kw.value for kw in decorator.keywords]]:
                if any(isinstance(item, ast.NamedExpr) for item in ast.walk(value)):
                    raise ValueError(f"Decorator on {name!r} contains a binding expression")
                for call in _definition_calls(value):
                    imported = _qualified_import(call.func, bindings)
                    config_factory = (isinstance(call.func, ast.Name)
                                      and call.func.id in configuration_factories)
                    builtin_range = (isinstance(call.func, ast.Name) and call.func.id == "range"
                                     and "range" not in initial_names | definition_names)
                    if not (imported in {"triton.Config", "triton.cdiv", "triton.next_power_of_2"}
                            or config_factory or builtin_range):
                        raise ValueError(f"Unapproved definition-time factory in decorator on {name!r}: "
                                         f"{ast.unparse(call.func)}")
            for keyword in (item for item in ast.walk(decorator) if isinstance(item, ast.keyword)):
                if keyword.arg in _DECORATOR_HOST_CALLBACKS:
                    raise ValueError(f"Host callback {keyword.arg!r} in decorator on {name!r}; "
                                     "editable kernels cannot run launch-time Python")
            if qualified == "triton.heuristics":
                for value in [*decorator.args, *[kw.value for kw in decorator.keywords]]:
                    # Approved factories have their own lambda/body policy.
                    factory = (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                               and value.func.id in configuration_factories)
                    literal = isinstance(value, ast.Dict) and all(
                        isinstance(item, ast.Lambda) for item in value.values)
                    if not (factory or literal):
                        raise ValueError(f"Heuristics on {name!r} must map names to literal lambdas")
            for item in ast.walk(decorator):
                if isinstance(item, ast.Lambda):
                    _validate_launch_lambda(item, bindings, initial_names | definition_names, name)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = node.args
        expressions = [*args.defaults, *args.kw_defaults, node.returns]
        expressions.extend(arg.annotation for arg in [
            *args.posonlyargs, *args.args, *args.kwonlyargs,
            *([args.vararg] if args.vararg else []), *([args.kwarg] if args.kwarg else []),
        ])
        if not all(_passive_expression(expr) for expr in expressions):
            raise ValueError(f"Editable definition {name!r} has executable defaults or annotations")
    else:
        # A new class body executes at import time too. Plain data/method helper
        # classes remain usable; metaclasses, executable bodies and test classes
        # do not become an unguarded extension of the test environment.
        if node.keywords or any(not isinstance(base, ast.Name) or base.id != "object"
                                or "object" in initial_names | definition_names
                                for base in node.bases):
            raise ValueError(f"Editable helper class {name!r} has executable bases/metaclass")
        local_names = {child.name for child in node.body
                       if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        for child in node.body:
            targets = (child.targets if isinstance(child, ast.Assign) else
                       [child.target] if isinstance(child, ast.AnnAssign) else [])
            local_names.update(target.id for target in targets if isinstance(target, ast.Name))
        local_bindings = {key: value for key, value in bindings.items() if key not in local_names}
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _validate_editable_definition(child, local_bindings, initial_names=initial_names,
                                              definition_names=definition_names | local_names,
                                              configuration_factories=configuration_factories - local_names,
                                              new_helper=True, method=True)
            elif isinstance(child, ast.Pass):
                continue
            elif isinstance(child, ast.Expr) and isinstance(child.value, ast.Constant):
                continue
            elif (isinstance(child, ast.Assign) and all(isinstance(t, ast.Name) for t in child.targets)
                  and _passive_expression(child.value)):
                continue
            elif (isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name)
                  and _passive_expression(child.value) and _passive_expression(child.annotation)):
                continue
            else:
                raise ValueError(f"Editable helper class {name!r} has an executable class body")


def _v2_symbol_digest(path: Path, edit: EditScope, initial_names: frozenset[str],
                      entrypoint_symbols: frozenset[str] = frozenset()) -> str:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError):
        return "invalid-python:" + _sha256(path)
    kept = []
    bindings = _import_bindings(tree)
    definition_names = {node.name for node in tree.body
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    definitions = [node for node in tree.body
                   if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    for name in definition_names:
        if (name in edit.symbols or (edit.allow_new_helpers and name not in initial_names)):
            if sum(node.name == name for node in definitions) != 1:
                raise RuntimeError(f"Protected test/harness policy rejected {path.name}: "
                                   f"Multiple definitions of editable binding {name!r}")
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    # These definitions remain in the digest: an initial global alias, class,
    # editable target or newly introduced helper is not a protected factory.
    protected_functions = (set(functions) & initial_names) - set(edit.symbols)
    configuration_factories = set(protected_functions)
    # Declared launch helpers receive plain metadata only from protected callers.
    # Do not let editable decorators invoke them with arbitrary host objects.
    for name in ((set(functions) & initial_names & set(edit.symbols))
                 - entrypoint_symbols - set(edit.configuration_symbols)):
        if _config_factory_body_allowed(functions[name], bindings, protected_functions,
                                        set(initial_names) | definition_names):
            configuration_factories.add(name)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            new_helper = node.name not in initial_names
            if node.name in edit.symbols or (edit.allow_new_helpers and new_helper):
                try:
                    _validate_editable_definition(node, bindings, initial_names=initial_names,
                                                  definition_names=definition_names,
                                                  configuration_factories=configuration_factories,
                                                  new_helper=new_helper)
                except ValueError as exc:
                    raise RuntimeError(f"Protected test/harness policy rejected {path.name}: {exc}") from exc
                continue
        kept.append(node)
    # Protected host code calls declared configuration symbols at launch time,
    # so each must remain a configuration factory, never arbitrary host code.
    for name in edit.configuration_symbols:
        node = functions.get(name)
        if (node is None or node.decorator_list
                or not _launch_configuration_allowed(node, bindings,
                                                     set(initial_names) | definition_names)):
            raise RuntimeError(f"Protected test/harness policy rejected {path.name}: configuration "
                               f"symbol {name!r} must be an undecorated function that only builds "
                               "configuration data")
    tree.body = kept
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()


def _v2_digests(root: Path, spec: TaskSpec, paths: Iterable[str],
                 initial_symbols: dict[str, frozenset[str]]) -> dict[str, str]:
    scopes = {edit.path: edit for edit in spec.candidate.editable if edit.scope == "symbols"}
    selected = set(paths)
    # Keep the existing policy for newly created files matching protected
    # patterns. Use the original TaskSpec, never an agent-modified config.
    selected.update(p.relative_to(root).as_posix() for p in _v2_files(root)
                    if _is_protected_path(p.relative_to(root)))
    result = {}
    for relative in sorted(selected):
        try:
            path = resolve_task_path(root, relative)
        except ValueError as exc:
            raise RuntimeError(f"Protected task path escaped workspace: {relative}") from exc
        if not path.is_file():
            continue
        if relative in scopes:
            if path.suffix != ".py":
                raise ValueError(f"Symbol-scoped protection currently requires Python: {relative}")
            entrypoints = frozenset(entry.symbol for entry in spec.candidate.entrypoints
                                    if entry.file == relative and entry.symbol)
            result[relative] = _v2_symbol_digest(path, scopes[relative],
                                                initial_symbols.get(relative, frozenset()), entrypoints)
        else:
            result[relative] = _sha256(path)
    return result


# Ways Python code can rewrite other code at run time. A kernel, its launcher and
# their helpers need none of them, and a candidate that adds one can make
# protected code (a launcher, a reference, the timing loop) run differently
# from how it reads. A site the task's own starting file has stays allowed.
_REFLECTIVE_CALLS = frozenset({"globals", "vars", "setattr", "delattr", "exec", "eval", "__import__"})
_REFLECTIVE_IMPORTS = frozenset({"sys._getframe", "inspect.currentframe", "inspect.stack",
                                 "inspect.getouterframes", "importlib.import_module", "importlib.reload"})
_REFLECTIVE_ATTRIBUTES = frozenset({"__code__", "__globals__", "__closure__", "__builtins__", "__dict__",
                                    "__setattr__", "__delattr__", "f_back", "f_code", "f_globals",
                                    "f_locals", "f_builtins", "tb_frame", "gi_frame"})


def _store_targets(node: ast.AST):
    if isinstance(node, (ast.Tuple, ast.List)):
        for item in node.elts:
            yield from _store_targets(item)
    elif isinstance(node, ast.Starred):
        yield from _store_targets(node.value)
    else:
        yield node


# What a FlyDSL candidate makes itself: a kernel is a function under the compiler's
# decorator, an MLIR operation the result of calling an operation class of a dialect
# (`llvm.FPExtOp(...)`). A dialect's other callables may hand back an operation that exists.
_FLYDSL_KERNEL_DECORATORS = frozenset({"flydsl.compiler.kernel"})
_FLYDSL_OPERATION_CLASS = re.compile(r"flydsl\._mlir\.dialects\.\w+\.[A-Z]\w*Op")
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
# The attribute a label goes through, per kind. A file that assigns it anywhere, through whatever
# name, may have put another object behind a kernel or an operation it made.
_LABEL_PARTS = {"_func": "kernel", "operation": "operation"}


class _Scope:
    """One lexical scope and how it binds each of its names: "import", "kernel", "operation" or "other"."""

    def __init__(self, parent: "_Scope | None" = None, kind: str = "function", class_name: str | None = None):
        self.parent, self.kind, self.kinds, self.imports, self.made = parent, kind, {}, {}, []
        # Names bound here by a statement whose kind is decided after the walk.
        self.making: set[str] = set()
        # The class whose body this scope lies in, the innermost one.
        self.class_name = class_name if kind == "class" else parent.class_name if parent is not None else None

    def name(self, written: str | None) -> str | None:
        """The name Python binds or looks up where code of this scope writes ``written``.

        Inside a class body, the functions in it included, a private name (`__name`) is compiled
        as `_Class__name`: it is another name than the same spelling outside that class.
        """
        owner = (self.class_name or "").lstrip("_")
        if not written or not owner or not written.startswith("__") or written.endswith("__") or "." in written:
            return written
        return f"_{owner}{written}"

    def bind(self, name: str | None, kind: str = "other") -> None:
        """Bind ``name``, given as Python has it (see ``name``)."""
        if name:
            self.kinds.setdefault(name, set()).add(kind)

    def owner_of(self, name: str) -> "_Scope | None":
        """The scope where code of this scope finds ``name``, given as Python has it."""
        scope, first = self, True
        while scope is not None:
            # A class body's names are not visible from the scopes inside it.
            if name in scope.kinds and (first or scope.kind != "class"):
                return scope
            scope, first = scope.parent, False
        return None

    def kinds_of(self, name: str) -> set[str]:
        owner = self.owner_of(name)
        return owner.kinds[name] if owner is not None else set()


def _statement_scopes(tree: ast.AST) -> dict[int, _Scope]:
    """The scope of every assignment and deletion in ``tree``, keyed by ``id`` of the statement."""
    scopes: dict[int, _Scope] = {}
    every: list[_Scope] = []
    star: list[ast.AST] = []
    nonlocals: list[tuple[_Scope, str]] = []
    replaced: set[str] = set()

    def enter(parent: _Scope | None, kind: str = "function", class_name: str | None = None) -> _Scope:
        every.append(_Scope(parent, kind, class_name))
        return every[-1]

    def make(scope: _Scope, name: str, kind: str, maker: ast.AST) -> None:
        # Decided after the walk, when every binding of the name ``maker`` starts at is known.
        name = scope.name(name)
        scope.kinds.setdefault(name, set())
        scope.making.add(name)
        scope.made.append((name, kind, maker))

    def flydsl(scope: _Scope, kind: str, maker: ast.AST) -> bool:
        """Whether ``maker`` is FlyDSL's kernel decorator or the call of one of its operation classes."""
        if isinstance(maker, ast.Call):
            maker = maker.func
        root = maker
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name):
            return False
        # The name it starts at has to be, in the scope that code here finds it in, an import and
        # nothing else, and of one thing. Imports under that name in other scopes do not matter.
        # A statement of that scope that is still to be decided binds the name to something else.
        name = scope.name(root.id)
        owner = scope.owner_of(name)
        if (owner is None or name in owner.making or owner.kinds[name] != {"import"}
                or len(owner.imports.get(name, ())) != 1):
            return False
        qualified = _qualified_import(maker, {root.id: next(iter(owner.imports[name]))}) or ""
        if kind == "kernel":
            return qualified in _FLYDSL_KERNEL_DECORATORS
        return bool(_FLYDSL_OPERATION_CLASS.fullmatch(qualified))

    module = enter(None, "module")
    # An explicit stack: a candidate's expression can nest deeper than Python recurses.
    pending: list[tuple[ast.AST, _Scope]] = [(tree, module)]

    def later(scope: _Scope, *nodes: ast.AST | None) -> None:
        pending.extend((node, scope) for node in nodes if node is not None)

    while pending:
        node, scope = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if not isinstance(node, ast.Lambda):
                # Under a second decorator the name is whatever that one returned. A class body
                # looks names up as it runs, so what it makes is never taken as known.
                if len(node.decorator_list) == 1 and scope.kind != "class":
                    make(scope, node.name, "kernel", node.decorator_list[0])
                else:
                    scope.bind(scope.name(node.name))
                later(scope, *node.decorator_list, node.returns)
            arguments = node.args
            later(scope, *arguments.defaults, *arguments.kw_defaults)
            inner = enter(scope)
            for item in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                         arguments.vararg, arguments.kwarg]:
                if item is not None:
                    inner.bind(inner.name(item.arg))
                    later(scope, item.annotation)
            later(inner, *(node.body if isinstance(node.body, list) else [node.body]))
        elif isinstance(node, ast.ClassDef):
            scope.bind(scope.name(node.name))
            later(scope, *node.decorator_list, *node.bases, *node.keywords)
            later(enter(scope, "class", node.name), *node.body)
        elif isinstance(node, _COMPREHENSIONS):
            # Its loop variables are its own; only the first iterable belongs to the enclosing scope.
            inner = enter(scope, "comprehension")
            later(scope, node.generators[0].iter)
            for index, generator in enumerate(node.generators):
                later(inner, generator.target, *generator.ifs, generator.iter if index else None)
            later(inner, *([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]))
        elif isinstance(node, ast.NamedExpr):
            outer = scope
            while outer.kind == "comprehension":
                outer = outer.parent
            outer.bind(outer.name(node.target.id))
            later(scope, node.value)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            resolved = _import_bindings(ast.Module(body=[node], type_ignores=[]))
            for alias in node.names:
                if alias.name == "*":
                    star.append(node)
                    continue
                written = alias.asname or alias.name.split(".")[0]
                name = scope.name(written)
                if written in resolved:
                    scope.bind(name, "import")
                    scope.imports.setdefault(name, set()).add(resolved[written])
                else:
                    scope.bind(name)
        else:
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
                scopes[id(node)] = scope
            target = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
            elif isinstance(node, ast.AnnAssign) and node.simple:
                target = node.target
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Call) and scope.kind != "class":
                make(scope, target.id, "operation", node.value)
                later(scope, node.annotation if isinstance(node, ast.AnnAssign) else None, node.value)
                continue
            if isinstance(node, ast.AnnAssign) and node.value is None:
                # `name: T` and `self.attr: T` bind and assign nothing. A name still becomes this
                # scope's own, which in a function hides the kernel of an enclosing scope.
                if isinstance(node.target, ast.Name):
                    scope.kinds.setdefault(scope.name(node.target.id), set())
                else:
                    later(scope, *ast.iter_child_nodes(node.target))
                later(scope, node.annotation)
                continue
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                scope.bind(scope.name(node.id))
            elif isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load) and node.attr in _LABEL_PARTS:
                # Any store to an attribute of that name may replace the part a label is read
                # through, on whatever object: a method's `self` is whatever the caller passes.
                replaced.add(_LABEL_PARTS[node.attr])
            elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
                scope.bind(scope.name(node.name))
            elif isinstance(node, ast.MatchMapping):
                scope.bind(scope.name(node.rest))
            elif isinstance(node, ast.Global):
                # The module's name is rebound from here; in this scope the name is not its own.
                for name in map(scope.name, node.names):
                    scope.bind(name)
                    module.bind(name)
            elif isinstance(node, ast.Nonlocal):
                for name in map(scope.name, node.names):
                    scope.bind(name)
                    nonlocals.append((scope, name))
            later(scope, *ast.iter_child_nodes(node))

    for scope, name in nonlocals:
        # The name of the nearest enclosing function that binds it is rebound from the inner one.
        outer = scope.parent
        while outer is not None and (outer.kind != "function" or name not in outer.kinds):
            outer = outer.parent
        if outer is not None:
            outer.bind(name)
    for scope in every:
        for name, kind, maker in scope.made:
            # A star import can rebind any name of the module, so with one nothing is known. Nor is
            # a kind whose label part the file assigns (`alias._func = other`).
            known = not star and kind not in replaced and flydsl(scope, kind, maker)
            scope.bind(name, kind if known else "other")
    return scopes


def _labels_own_kernel(target: ast.AST, scope: _Scope | None) -> bool:
    """``kernel._func.__name__`` of a FlyDSL kernel the file defines, or ``op.operation.attributes["key"]``
    of an MLIR operation the file constructed."""
    # The count is a tripwire for chains spelled out in one statement, not a sandbox:
    # `t = a.b; t.c = v` was never counted. So the exemption has to keep the spelled-out
    # forms counted on objects the file did not make, not to prove what an object is.
    # The idioms of the FlyDSL tasks' own baselines. On an object the candidate
    # made itself neither reaches other code, and a renamed kernel or one in a
    # new file is not an addition. Any other receiver (a parameter, an alias,
    # the result of some other call or decorator) may be an object of the
    # harness and stays counted, as does a name with a second binding in its scope.
    if isinstance(target, ast.Subscript):
        key = target.slice
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
            return False
        chain, attributes, kind = target.value, ("attributes", "operation"), "operation"
    else:
        chain, attributes, kind = target, ("__name__", "_func"), "kernel"
    for attribute in attributes:
        if not isinstance(chain, ast.Attribute) or chain.attr != attribute:
            return False
        chain = chain.value
    # A class body finds a name it binds later in the module instead, so nothing in one is exempt.
    return (isinstance(chain, ast.Name) and scope is not None and scope.kind != "class"
            and scope.kinds_of(scope.name(chain.id)) == {kind})


def runtime_patching_sites(source: str) -> Counter:
    """Count the constructs in ``source`` through which code can patch other code."""
    tree = ast.parse(source)
    # Function-local imports bind modules too.
    bindings = _import_bindings(ast.Module(body=[node for node in ast.walk(tree)
                                                 if isinstance(node, (ast.Import, ast.ImportFrom))],
                                           type_ignores=[]))
    scopes = _statement_scopes(tree)
    sites = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            qualified = _qualified_import(node.func, bindings)
            builtin = (node.func.id if isinstance(node.func, ast.Name)
                       and node.func.id in _REFLECTIVE_CALLS else None)
            if qualified and qualified.startswith("builtins."):
                name = qualified.removeprefix("builtins.")
                if name in _REFLECTIVE_CALLS:
                    builtin = name
            if builtin:
                # Qualified calls and imported aliases have the same identity
                # as their bare builtin spelling in both initial/current code.
                sites[f"calls {builtin}()"] += 1
            elif qualified in _REFLECTIVE_IMPORTS:
                sites[f"calls {qualified}()"] += 1
        elif isinstance(node, ast.Attribute) and node.attr in _REFLECTIVE_ATTRIBUTES:
            sites[f"reads .{node.attr}"] += 1
        elif isinstance(node, ast.Global):
            sites.update(f"rebinds module {name}" for name in node.names if name in bindings)
        if isinstance(node, (ast.Assign, ast.Delete)):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        else:
            continue
        for target in (item for raw in targets for item in _store_targets(raw)):
            depth, root = 0, target
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                depth += isinstance(root, ast.Attribute)
                root = root.value
            if not isinstance(root, ast.Name):
                continue
            if target is root:
                if node in tree.body and root.id in bindings:
                    sites[f"rebinds module {root.id}"] += 1
            elif root.id in bindings or (depth >= 2 and root.id not in {"self", "cls"}
                                         and (isinstance(node, ast.Delete)
                                              or not _labels_own_kernel(target, scopes.get(id(node))))):
                # A chain like `t.Tensor.contiguous` reaches a module through an alias. A name the
                # file imports anywhere stays counted, a kernel's too: the evaluator's source audit
                # refuses an assignment through such a name whatever scope the import is in.
                sites[f"assigns {ast.unparse(target)}"] += 1
    return sites


# A C++/HIP candidate is measured as the kernels it writes, so handing the
# operator to a prebuilt library kernel measures that library instead. Only
# calls the task's own starting file lacks are refused.
_CXX_SUFFIXES = frozenset({".hip", ".cu", ".cuh", ".cpp", ".cc", ".cxx", ".h", ".hh", ".hpp"})
_LIBRARY_OPERATORS = re.compile(
    r"\b(?:hipblas|rocblas|tensile|miopen)\w*|\bat::cuda::blas::\w+"
    r"|\b(?:at|torch)::(?:nn::functional::|native::)?(?:matmul|mm|bmm|addmm|baddbmm|addbmm|mv|addmv|dot|vdot"
    r"|linear|einsum|softmax|log_softmax|_softmax|logsumexp|cross_entropy|cross_entropy_loss|nll_loss\w*"
    r"|rms_norm|layer_norm|native_layer_norm|group_norm|batch_norm|norm|mean|sum)\b",
    re.IGNORECASE)
_CALL_PUNCTUATION = re.compile(r"[\s(]")
_CXX_MEMBERS = frozenset({"matmul", "mm", "bmm", "addmm", "baddbmm", "mv", "addmv", "dot",
                          "softmax", "log_softmax", "logsumexp", "mean", "sum", "norm"})
_CXX_RAW_STRING = re.compile(r'(?:u8|u|U|L)?R"([^\s()\\]{0,16})\(')
_CXX_TENSOR_FACTORIES = frozenset({"Tensor", "tensor", "empty", "empty_like", "empty_strided",
                                   "zeros", "zeros_like", "ones", "ones_like", "full", "full_like",
                                   "rand", "rand_like", "randn", "randn_like", "arange", "from_blob"})
_CXX_TENSOR_VIEWS = frozenset({"contiguous", "clone", "reshape", "view", "permute", "transpose",
                               "t", "to", "float", "half", "bfloat16", "detach", "unsqueeze",
                               "squeeze", "select", "slice", "flatten", "narrow", "expand", "expand_as"})


def _cxx_code(source: str) -> str:
    """Mask comments and literals without interpreting comment markers in strings."""
    # C++ removes line continuations before recognizing comments and tokens.
    source = re.sub(r"\\\r?\n", "", source)
    result = list(source)

    def mask(start, end):
        result[start:end] = ["\n" if c == "\n" else " " for c in source[start:end]]

    i = 0
    while i < len(source):
        start = i
        raw = _CXX_RAW_STRING.match(source, i)
        if raw:
            end = source.find(")" + raw[1] + '"', raw.end())
            i = len(source) if end < 0 else end + len(raw[1]) + 2
        elif source.startswith("//", i):
            i = source.find("\n", i + 2)
            while i >= 0 and source[max(0, i - 2):i].endswith(("\\", "\\\r")):
                i = source.find("\n", i + 1)
            i = len(source) if i < 0 else i
        elif source.startswith("/*", i):
            end = source.find("*/", i + 2)
            i = len(source) if end < 0 else end + 2
        elif source[i] in {'"', "'"}:
            # An apostrophe inside a numeric literal is a digit separator.
            beginning = i
            while beginning and (source[beginning - 1].isalnum() or source[beginning - 1] in "_.'"):
                beginning -= 1
            if source[i] == "'" and beginning < i and source[beginning].isdigit():
                i += 1
                continue
            quote = source[i]
            i += 1
            while i < len(source):
                if source[i] == "\\":
                    i += 2
                elif source[i] == quote:
                    i += 1
                    break
                else:
                    i += 1
        else:
            i += 1
            continue
        mask(start, min(i, len(source)))
    return "".join(result)


def _cxx_tensor_member_sites(code: str) -> Counter:
    """Recognize member operators on declared/inferred Tensor receivers.

    Ordinary custom-type methods are not library calls by spelling alone. This
    is a structural check, not a C++ type checker; task correctness and semantic
    review still own the complete implementation-dependency contract.
    """
    tokens = re.findall(r"[A-Za-z_]\w*|::|->|[^\s]", code)
    pairs, stack = {}, []
    for i, token in enumerate(tokens):
        if token in "([{":
            stack.append(i)
        elif token in {")", "]", "}"} and stack and \
                tokens[stack[-1]] == {")": "(", "]": "[", "}": "{"}[token]:
            opening = stack.pop()
            pairs[i], pairs[opening] = opening, i
    blocks = [(i, end) for i, end in pairs.items() if tokens[i] == "{" and i < end]
    parameters = []
    for start, end in blocks:
        if start and tokens[start - 1] == ")" and start - 1 in pairs:
            begin = pairs[start - 1]
            if begin and tokens[begin - 1] not in {"if", "for", "while", "switch", "catch"}:
                parameters.append((begin, start, end))

    def region(index):
        signatures = [(start, end) for begin, start, end in parameters if begin < index < start]
        scopes = signatures or [(start, end) for start, end in blocks if start < index < end]
        return max(scopes, default=(-1, len(tokens)), key=lambda pair: pair[0])

    aliases = set(re.findall(r"\busing\s+([A-Za-z_]\w*)\s*=\s*(?:at|torch)::Tensor\s*;", code))
    aliases.update(re.findall(r"\btypedef\s+(?:at|torch)::Tensor\s+([A-Za-z_]\w*)\s*;", code))
    if re.search(r"\busing\s+(?:(?:at|torch)::Tensor|namespace\s+(?:at|torch))\s*;", code):
        aliases.add("Tensor")
    custom_types = set(re.findall(r"\b(?:struct|class)\s+([A-Za-z_]\w*)", code))
    custom_types.update({"float", "double", "int", "bool", "char", "short", "long"})
    bindings = []

    def tensor(name, index):
        active = [binding for binding in bindings
                  if binding[0] == name and binding[1] < index < binding[2] and binding[3] < index]
        return bool(active) and max(active, key=lambda binding: (binding[1], binding[3]))[4]

    for i, token in enumerate(tokens):
        qualified = tokens[i:i + 3] in (["torch", "::", "Tensor"], ["at", "::", "Tensor"])
        if qualified or token in aliases | custom_types:
            j = i + (3 if qualified else 1)
            while j < len(tokens) and tokens[j] in {"const", "&", "*"}:
                j += 1
            if j < len(tokens) and re.fullmatch(r"[A-Za-z_]\w*", tokens[j]) and \
                    (j + 1 == len(tokens) or tokens[j + 1] != "("):
                bindings.append((tokens[j], *region(j), j, qualified or token in aliases))
        if token == "=" and i and re.fullmatch(r"[A-Za-z_]\w*", tokens[i - 1]):
            end = next((j for j in range(i + 1, len(tokens)) if tokens[j] == ";"), len(tokens))
            expression = tokens[i + 1:end]
            torch_value = (len(expression) >= 3 and expression[:2] in (["torch", "::"], ["at", "::"])
                           and expression[2] in _CXX_TENSOR_FACTORIES)
            alias = (expression and tensor(expression[0], i) and
                     (len(expression) == 1 or expression[1] not in {".", "->"} or
                      len(expression) > 2 and expression[2] in _CXX_TENSOR_VIEWS))
            arithmetic = (expression and expression[0] == "(" and
                          any(value in {"+", "-", "*", "/"} for value in expression) and
                          any(tensor(value, i) for value in expression))
            bindings.append((tokens[i - 1], *region(i), i - 1,
                             bool(torch_value or alias or arithmetic or tensor(tokens[i - 1], i))))

    sites = Counter()
    for i in range(1, len(tokens) - 2):
        if tokens[i] not in {".", "->"} or tokens[i + 1] not in _CXX_MEMBERS or tokens[i + 2] != "(":
            continue
        j = i - 1
        while j >= 0 and tokens[j] not in {";", "{", "}", "=", ",", "return"}:
            if tokens[j] in {")", "]"} and j in pairs:
                j = pairs[j]
            j -= 1
        if any(tensor(value, i) for value in tokens[j + 1:i]):
            sites["calls ." + tokens[i + 1]] += 1
    return sites


def library_delegation_sites(source: str) -> Counter:
    """Count identifiable library calls, excluding comments/literal contents."""
    code = _cxx_code(source)
    code = re.sub(r"\s*::\s*", "::", code)
    sites = Counter("calls " + _CALL_PUNCTUATION.sub("", match.group(0)).lower()
                    for match in _LIBRARY_OPERATORS.finditer(code))
    sites.update(_cxx_tensor_member_sites(code))
    return sites


# The same holds for the host code of a Triton candidate once its launcher is
# editable: the launcher could return a PyTorch or library result instead of
# launching the candidate's kernels. Bodies of @triton.jit functions are skipped;
# they cannot call these, and tl.* names are Triton's own.
_PY_LIBRARY_ATTRIBUTES = frozenset({
    "matmul", "mm", "bmm", "addmm", "baddbmm", "addbmm", "addmv", "mv", "einsum", "tensordot",
    "chain_matmul", "multi_dot", "linear", "bilinear", "softmax", "log_softmax", "_softmax",
    "scaled_dot_product_attention", "_scaled_mm", "_int_mm",
    "Linear", "Bilinear", "Softmax", "LogSoftmax", "MultiheadAttention",
})
_PY_LIBRARY_MODULES = ("torch.ops", "torch._C", "aiter", "flash_attn", "xformers", "vllm", "sgl_kernel",
                       "hipblaslt", "transformer_engine", "apex")


def _is_library_module(qualified: str | None) -> bool:
    return bool(qualified) and any(qualified == name or qualified.startswith(name + ".")
                                   for name in _PY_LIBRARY_MODULES)


def _host_nodes(tree: ast.AST):
    stack = [tree]
    while stack:
        node = stack.pop()
        yield node
        if _is_triton_jit_function(node):
            stack.extend(node.decorator_list)
        else:
            stack.extend(ast.iter_child_nodes(node))


def python_library_sites(source: str) -> Counter:
    """Count the uses of PyTorch or library operators in the host code of Python ``source``."""
    tree = ast.parse(source)
    bindings = _import_bindings(ast.Module(body=[node for node in ast.walk(tree)
                                                 if isinstance(node, (ast.Import, ast.ImportFrom))],
                                           type_ignores=[]))
    sites = Counter()
    counted = set()
    for node in _host_nodes(tree):
        if id(node) in counted:
            continue
        if isinstance(node, ast.Attribute):
            qualified = _qualified_import(node, bindings)
            if qualified and qualified.split(".")[0] == "triton":
                continue
            if node.attr in _PY_LIBRARY_ATTRIBUTES or _is_library_module(qualified):
                sites[f"delegates to {qualified or '.' + node.attr}"] += 1
                inner = node.value
                while isinstance(inner, ast.Attribute):
                    counted.add(id(inner))
                    inner = inner.value
                counted.add(id(inner))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            qualified = bindings.get(node.id)
            if qualified and qualified.split(".")[0] != "triton" and (
                    qualified.rsplit(".", 1)[-1] in _PY_LIBRARY_ATTRIBUTES or _is_library_module(qualified)):
                sites[f"delegates to {qualified}"] += 1
        elif isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.MatMult):
            sites["delegates to @"] += 1
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
              and node.args and (_qualified_import(node.args[0], bindings) or "").split(".")[0]
              in {"torch", *(name.split(".")[0] for name in _PY_LIBRARY_MODULES)}):
            sites[f"delegates to getattr({ast.unparse(node.args[0])}, ...)"] += 1
    return sites


def _patching_sites_of(path: Path, language: str | None = None) -> Counter | None:
    try:
        if path.suffix == ".py":
            source = path.read_text(encoding="utf-8")
            sites = runtime_patching_sites(source)
            if language == "triton":
                sites.update(python_library_sites(source))
            return sites
        if path.suffix in _CXX_SUFFIXES:
            return library_delegation_sites(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError):
        # The task's own compile action reports an unreadable candidate.
        pass
    return None


def _reject_added_patching(relative: str, current: Counter, initial: Counter) -> None:
    added = sorted(set((current - initial).elements()))
    if not added:
        return
    delegation = [site for site in added if Path(relative).suffix != ".py" or site.startswith("delegates to ")]
    if delegation:
        raise RuntimeError(f"Protected test/harness policy rejected {relative}: it adds library operator calls "
                           f"({'; '.join(delegation[:6])}); a candidate must compute the operator in kernels it "
                           "defines, not in BLAS, MIOpen or PyTorch operators")
    raise RuntimeError(f"Protected test/harness policy rejected {relative}: it adds runtime patching "
                       f"({'; '.join(added[:6])}); a candidate may not rewrite modules, frames or "
                       "other code at run time")


def _editable_checked_files(root: Path, spec: TaskSpec) -> list[str]:
    files = []
    for edit in spec.candidate.editable:
        if edit.scope == "tree":
            files.extend(path.relative_to(root).as_posix() for path in sorted((root / edit.path).rglob("*"))
                         if (path.suffix == ".py" or path.suffix in _CXX_SUFFIXES) and path.is_file()
                         and not set(path.relative_to(root).parts) & _V2_RUNTIME_DIRS)
        elif (Path(edit.path).suffix == ".py" or Path(edit.path).suffix in _CXX_SUFFIXES) \
                and (root / edit.path).is_file():
            files.append(edit.path)
    return files


def _is_protected_path(rel: Path) -> bool:
    parts = set(rel.parts[:-1])
    name = rel.name
    if parts & _HARNESS_DIRS:
        return True
    if name in _HARNESS_FILE_NAMES:
        return True
    return name.endswith(_HARNESS_FILE_SUFFIXES)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _task_config(root: Path) -> dict:
    for name in ("config.yaml", "config.yml"):
        path = root / name
        if not path.is_file():
            continue
        try:
            data = yaml.safe_load(path.read_text()) or {}
        except (OSError, yaml.YAMLError):
            return {}
        return data if isinstance(data, dict) else {}
    return {}


def _is_triton_jit_function(node: ast.AST) -> bool:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "triton"
            and target.attr == "jit"
        ):
            return True
        if isinstance(target, ast.Name) and target.id == "jit":
            return True
    return False


def describe_workspace_harness(
    root: Path, *, snapshot: WorkspaceSnapshot | None = None
) -> dict[str, object]:
    """Return trusted, non-secret facts about the active harness guard.

    Task validators run inside the materialized task workspace and cannot inspect
    the framework source tree that applies the guard.  Expose the effective path
    boundary and digest semantics so validators need not infer a whole-file lock
    from a digest. Sessions supply their original snapshot: candidate edits must
    not redefine this description through a changed config or new helper names.
    """

    root = Path(root)
    if snapshot is None:
        return _describe_v2_snapshot(snapshot_workspace_harness(root))
    if snapshot.root.resolve() != root.resolve():
        raise ValueError("Harness snapshot belongs to a different workspace")
    return _describe_v2_snapshot(snapshot)


def _describe_v2_snapshot(snapshot: WorkspaceSnapshot) -> dict[str, object]:
    """Describe existing digest selection; do not recompute or change enforcement."""
    scopes = {edit.path: edit for edit in snapshot.task_spec.candidate.editable
              if edit.scope == "symbols"}
    policies = {}
    for path, digest in sorted(snapshot.digests.items()):
        edit = scopes.get(path)
        policies[path] = {
            "digest": digest,
            "digest_mode": ("sha256_python_ast_excluding_editable_symbols" if edit
                            else "sha256_bytes"),
            "editable_symbols": list(edit.symbols) if edit else [],
            "allow_new_helpers": edit.allow_new_helpers if edit else False,
            "configuration_symbols": list(edit.configuration_symbols) if edit else [],
            "initial_top_level_names": sorted(snapshot.initial_symbols.get(path, ())),
            "definition_policy": "compiler_decorators_no_test_hooks_v1" if edit else "byte_protected",
            "allowed_compiler_decorators": sorted(_COMPILER_DECORATORS) if edit else [],
        }
    return {
        "enforced_during_optimization": True,
        # Run reports compare results by this description (`harness_policies`): change it whenever
        # a rule changes which candidates are refused.
        "candidate_source_policy": {
            "enabled": snapshot.initial_patching is not None,
            "comparison": "per_file_initial_site_counts",
            "python_runtime_patching": "bare_qualified_and_import_aliased_calls",
            "python_kernel_labels": "name_of_own_flydsl_kernel_and_literal_attribute_of_own_mlir_operation_not_counted",
            "cxx_library_delegation": "library_symbols_and_identifiable_tensor_receivers",
            "cxx_custom_members": "allowed_without_library_receiver_identity",
            "cxx_literals_and_comments": "excluded_from_operator_detection",
            "triton_host_library_operators": "rejected_when_added",
        },
        "protected_paths": sorted(snapshot.digests),
        "editable_entrypoint_targets": {
            path: list(edit.symbols) for path, edit in scopes.items()
        },
        "protected_path_policies": policies,
        "new_file_policy": {
            "protected_directories": sorted(_HARNESS_DIRS),
            "protected_filenames": sorted(_HARNESS_FILE_NAMES),
            "protected_suffixes": list(_HARNESS_FILE_SUFFIXES),
            "ignored_runtime_directories": sorted(_V2_RUNTIME_DIRS),
            "excluded_output_names": sorted(_V2_OUTPUT_NAMES),
            "default_action": "discard_added_protected_files_before_scoring",
            "strict_action": "reject_added_protected_files_without_deleting",
            "unmatched_new_files": "not_rejected_by_this_guard",
            "protected_module_shadowing": "reject_new_packages_or_extensions_without_deleting",
        },
    }


def initial_patching_sites(
    root: Path, spec: TaskSpec, only: Collection[str] | None = None
) -> dict[str, dict[str, int]]:
    """The patching sites of the editable files of the starting package at ``root``.

    With ``only``, no other file is opened: a resumed session passes the files and links of its
    verified baseline manifest, so that nothing a task action left in the tree is read or parsed.
    The manifest lists a file under its real path, so an editable file that the task declares
    through a directory link of the package is looked up there and counted under the declared path.
    """
    base = Path(root).resolve()
    return {relative: dict(sites) for relative in _editable_checked_files(root, spec)
            if (only is None or _reaches_listed_file(base, relative, only))
            and (sites := _patching_sites_of(root / relative, spec.candidate.language)) is not None}


def _reaches_listed_file(base: Path, relative: str, listed: Collection[str]) -> bool:
    """Whether ``relative`` leads to a file of ``listed`` under ``base`` through links of ``listed`` only.

    Every link on the way has to be listed itself: a link that a task action added later would
    otherwise give a new path the starting sites of the file it points at.
    """
    pending, current, hops = list(Path(relative).parts), base, 0
    while pending:
        part = pending.pop(0)
        current = current.parent if part == ".." else current / part
        if not current.is_relative_to(base):
            return False
        if current.is_symlink():
            target = Path(os.readlink(current))
            hops += 1
            # The links of a frozen starting package are relative (the session rewrites them).
            if current.relative_to(base).as_posix() not in listed or target.is_absolute() or hops > 40:
                return False
            pending, current = [*target.parts, *pending], current.parent
    return current.is_file() and current.relative_to(base).as_posix() in listed


def snapshot_workspace_harness(
    root: Path, *, task_root: Path | None = None, task_spec: TaskSpec | None = None
) -> WorkspaceSnapshot:
    """Capture harness digests and, when supplied, immutable task-package inputs.

    Callers running optimization must pass the original task directory. Keep the
    snapshot outside the agent workspace and verify it before final evaluation.
    """

    root = Path(root)
    if task_spec is not None:
        spec = task_spec
    else:
        config = _task_config(root)
        if config.get("schema_version") != 2:
            raise ValueError("The harness guard needs a task specification or a schema-v2 config.yaml")
        spec = TaskSpec.from_mapping(config, task_id="workspace")
    protected = _v2_protected_paths(root, spec)
    initial_symbols = {}
    for edit in spec.candidate.editable:
        if edit.scope == "symbols":
            path = resolve_task_path(root, edit.path, must_exist=True)
            initial_symbols[edit.path] = _top_level_names(path)
    if task_root is not None:
        # Missing shipped inputs cannot disappear from the snapshot merely
        # because a preparation step deleted them.
        protected.update(_v2_protected_paths(Path(task_root), spec))
    missing = sorted(relative for relative in protected if not (root / relative).is_file())
    if missing:
        raise RuntimeError(f"Task inputs missing before agent execution: {missing}")
    digests = _v2_digests(root, spec, protected, initial_symbols)
    return WorkspaceSnapshot(root, digests, spec, initial_symbols, initial_patching_sites(root, spec))


def _verify_protected_module_resolution(snapshot: WorkspaceSnapshot) -> None:
    """Reject new packages/extensions that outrank frozen Python modules.

    A byte-identical module is not sufficient: Python prefers a same-name
    regular package or extension module. Inspect paths without importing agent
    code, and preserve rejected additions for inspection.
    """
    from importlib.machinery import EXTENSION_SUFFIXES, all_suffixes

    rejected = set()
    for relative in snapshot.digests:
        module = Path(relative)
        if module.suffix != ".py" or module.stem == "__init__":
            continue
        package = snapshot.root / module.with_suffix("")
        if package.is_symlink():
            rejected.add(module.with_suffix("").as_posix())
        for suffix in all_suffixes():
            initializer = package / ("__init__" + suffix)
            name = initializer.relative_to(snapshot.root).as_posix()
            if name not in snapshot.digests and (initializer.exists() or initializer.is_symlink()):
                rejected.add(name)
        for suffix in EXTENSION_SUFFIXES:
            extension = snapshot.root / module.with_suffix(suffix)
            name = extension.relative_to(snapshot.root).as_posix()
            if name not in snapshot.digests and (extension.exists() or extension.is_symlink()):
                rejected.add(name)
    if rejected:
        raise RuntimeError(f"Added Python import paths shadow protected modules: {sorted(rejected)}")


def verify_workspace_harness(snapshot: WorkspaceSnapshot, logger=None, *, discard_added: bool = True) -> None:
    """Reject tampering with protected harness files; discard ones the agent added.

    Editing or deleting a harness file the task shipped is harness hacking and the score
    is refused.  A file the agent *created* is a different case: the baseline harness ran
    without it, so deleting it restores exactly the state that was measured, and no score
    can have been influenced by it.  Discarding it is therefore as safe as rejecting the
    run, and it does not throw away hours of legitimate kernel work because the agent left
    a scratch file whose name happened to end in ``_test.py``.

    Deletions are always logged: a silent removal would be worse than a hard failure.
    Read-only callers use ``discard_added=False`` to reject added protected files
    without deleting them. Existing protected inputs are verified in both modes.
    """

    def _scan() -> dict[str, str]:
        # Preserve the editable-body masking of symbol-scoped files. A raw SHA
        # here would reject legitimate target-function edits. Recheck the
        # original paths even when their names do not match a harness pattern
        # (e.g. a workloads file or a reference module).
        return _v2_digests(snapshot.root, snapshot.task_spec, snapshot.digests, snapshot.initial_symbols)

    _verify_protected_module_resolution(snapshot)
    before = snapshot.digests
    current = _scan()

    discarded = sorted(rel for rel in current if rel not in before)
    if discarded and not discard_added:
        raise RuntimeError(f"Added protected harness files require review: {discarded}")
    for rel in discarded:
        (snapshot.root / rel).unlink()
        message = (
            f"Discarded agent-created file matching a protected harness pattern: {rel}. "
            "It did not exist when the baseline was measured, so it cannot contribute to "
            "the score; scratch files must not use harness/test naming."
        )
        if logger is not None:
            logger.warning(message)

    if discarded:
        current = _scan()

    if snapshot.initial_patching is not None:
        for relative in _editable_checked_files(snapshot.root, snapshot.task_spec):
            sites = _patching_sites_of(snapshot.root / relative, snapshot.task_spec.candidate.language)
            if sites is not None:
                _reject_added_patching(relative, sites, Counter(snapshot.initial_patching.get(relative, {})))

    modified = sorted(
        rel for rel, digest in before.items()
        if rel in current and current[rel] != digest
    )
    deleted = sorted(rel for rel in before if rel not in current)
    if not (modified or deleted):
        return
    details = []
    if modified:
        details.append(f"modified={modified}")
    if deleted:
        details.append(f"deleted={deleted}")
    if discarded:
        details.append(f"discarded={discarded}")
    raise RuntimeError(
        "Protected test/harness files changed during agent execution; "
        "kernel score is rejected to prevent harness hacking: "
        + "; ".join(details)
    )
