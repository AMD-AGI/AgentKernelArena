from dataclasses import replace
import logging
import shutil
from types import SimpleNamespace

import pytest
import yaml

import src.harness_guard as harness_guard
from src.harness_guard import (
    describe_workspace_harness, initial_patching_sites, runtime_patching_sites, snapshot_workspace_harness,
    verify_workspace_harness,
)


def workspace(tmp_path, *, symbols=False, helpers=False, tree=False):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "source").mkdir()
    source = root / "source/kernel.py"
    source.write_text("import math\nTOLERANCE = 0.01\ndef compute(): return 1\ndef reference(): return 1\n")
    edit = "source/kernel.py"
    if tree:
        edit = {"path": "source", "scope": "tree"}
    elif symbols:
        edit = {"path": "source/kernel.py", "scope": "symbols", "symbols": ["compute"], "allow_new_helpers": helpers}
    config = {"schema_version": 2, "candidate": {"language": "triton", "editable": [edit]},
              "evaluation": {"runner": ["python3", "evaluate.py"]}}
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    (root / "evaluate.py").write_text("# protected custom evaluation runner\n")
    (root / "inputs.bin").write_bytes(b"task-specific inputs")
    return root, source


def test_starting_patching_sites_open_only_the_named_files(tmp_path, monkeypatch):
    root, _ = workspace(tmp_path, tree=True)
    spec = snapshot_workspace_harness(root).task_spec
    # Left in the editable tree by a task action after the session began: not part of the verified package.
    (root / "source/generated.py").write_text("import mod\nmod.attr.name = 1\n")
    assert set(initial_patching_sites(root, spec)) == {"source/kernel.py", "source/generated.py"}
    opened = []
    counted = harness_guard._patching_sites_of
    monkeypatch.setattr(harness_guard, "_patching_sites_of",
                        lambda path, language=None: opened.append(path.name) or counted(path, language))
    assert initial_patching_sites(root, spec, only={"source/kernel.py"}) == {"source/kernel.py": {}}
    assert opened == ["kernel.py"]


def test_starting_patching_sites_find_a_verified_file_behind_a_directory_link(tmp_path):
    root = tmp_path / "task"
    (root / "real").mkdir(parents=True)
    (root / "real/kernel.py").write_text("import mod\nmod.attr.name = 1\n")
    (root / "alias").symlink_to("real", target_is_directory=True)
    (root / "outside.py").write_text("import mod\nmod.attr.name = 1\n")
    (root / "real/escape.py").symlink_to(root.parent / "elsewhere.py")
    (root.parent / "elsewhere.py").write_text("import mod\nmod.attr.name = 1\n")

    def spec(path):
        return SimpleNamespace(candidate=SimpleNamespace(
            language="triton", editable=[SimpleNamespace(scope="file", path=path)]))

    # A session's manifest lists the link itself and the file under its real path.
    manifest = {"alias", "real/kernel.py", "real/escape.py"}
    counted = initial_patching_sites(root, spec("alias/kernel.py"), only=manifest)
    assert counted == {"alias/kernel.py": {"assigns mod.attr.name": 1}}
    # A file the manifest does not list is not opened, nor one whose link leaves the package.
    assert initial_patching_sites(root, spec("outside.py"), only=manifest) == {}
    assert initial_patching_sites(root, spec("real/escape.py"), only=manifest) == {}
    # A link that a task action left behind later is not of the starting package: the path through
    # it does not get the sites of the file it points at, as a directory or as a file, directly or
    # behind a listed link.
    (root / "added").symlink_to("real", target_is_directory=True)
    (root / "real/renamed.py").symlink_to("kernel.py")
    (root / "chain").symlink_to("added", target_is_directory=True)
    for path in ("added/kernel.py", "real/renamed.py", "alias/renamed.py", "chain/kernel.py"):
        assert initial_patching_sites(root, spec(path), only=manifest | {"chain"}) == {}, path
    assert initial_patching_sites(root, spec("chain/kernel.py"), only=manifest | {"chain", "added"}) == {
        "chain/kernel.py": {"assigns mod.attr.name": 1}}
    # A listed link to a listed file, and a path that leaves the package and comes back.
    assert set(initial_patching_sites(root, spec("real/renamed.py"), only=manifest | {"real/renamed.py"})) == {"real/renamed.py"}
    assert initial_patching_sites(root, spec("../task/real/kernel.py"), only=manifest) == {}


def test_file_edits_leave_all_non_candidate_task_material_protected(tmp_path):
    root, source = workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text("def compute(): return 2\n")
    verify_workspace_harness(before)
    (root / "inputs.bin").write_bytes(b"easier case")
    with pytest.raises(RuntimeError, match="inputs.bin"):
        verify_workspace_harness(before)


def test_read_only_guard_preserves_additions_but_evaluation_keeps_logged_cleanup(tmp_path, caplog):
    root, _ = workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    extra = root / "debug_test.py"
    extra.write_text("# agent's diagnostic\n")
    with pytest.raises(RuntimeError, match="Added protected harness files require review"):
        verify_workspace_harness(before, discard_added=False)
    assert extra.read_text() == "# agent's diagnostic\n"

    verify_workspace_harness(before, logger=logging.getLogger(__name__))
    assert not extra.exists()
    assert "debug_test.py" in caplog.text


def test_guard_requires_a_task_specification(tmp_path):
    (tmp_path / "config.yaml").write_text("task_type: triton2triton\n")
    (tmp_path / "kernel.py").write_text("def kernel(): return 1\n")
    with pytest.raises(ValueError, match="task specification"):
        snapshot_workspace_harness(tmp_path)
    with pytest.raises(ValueError, match="task specification"):
        describe_workspace_harness(tmp_path)


def test_file_added_inside_a_protected_directory_is_discarded(tmp_path, caplog):
    root, _ = workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    (root / "tests").mkdir()
    sneaky = root / "tests/conftest_override.py"
    sneaky.write_text("def pytest_collection_modifyitems(items): items.clear()\n")
    verify_workspace_harness(before, logger=logging.getLogger(__name__))
    assert not sneaky.exists()
    assert "tests/conftest_override.py" in caplog.text


def test_symbol_edits_only_mask_named_implementation_and_permitted_new_helpers(tmp_path):
    root, source = workspace(tmp_path, symbols=True, helpers=True)
    before = snapshot_workspace_harness(root)
    source.write_text(source.read_text().replace("def compute(): return 1", "def compute(): return helper()")
                      + "def helper(): return 1\n")
    verify_workspace_harness(before)
    source.write_text(source.read_text() + "def reference(): return 999\n")
    with pytest.raises(RuntimeError, match="source/kernel.py"):
        verify_workspace_harness(before)


@pytest.mark.parametrize("change", [
    lambda text: text.replace("import math", "import random as math"),
    lambda text: text.replace("TOLERANCE = 0.01", "TOLERANCE = 1"),
    lambda text: text.replace("def reference(): return 1", "def reference(): return 2"),
    lambda text: text + "def new_helper(): return 2\n",
])
def test_symbol_scope_does_not_allow_import_reference_or_unpermitted_helper_edits(tmp_path, change):
    root, source = workspace(tmp_path, symbols=True)
    before = snapshot_workspace_harness(root)
    source.write_text(change(source.read_text()))
    with pytest.raises(RuntimeError, match="source/kernel.py"):
        verify_workspace_harness(before)


def test_tree_edit_does_not_override_harness_file_protection(tmp_path):
    root, source = workspace(tmp_path, tree=True)
    harness = root / "source/check_harness.py"
    harness.write_text("# trusted evaluation\n")
    before = snapshot_workspace_harness(root)
    source.write_text("optimized")
    verify_workspace_harness(before)
    harness.write_text("# weaker evaluation\n")
    with pytest.raises(RuntimeError, match="check_harness.py"):
        verify_workspace_harness(before)


@pytest.mark.parametrize("patch", [
    "def compute():\n    globals()['math'] = None\n    return 1\n",
    "def compute():\n    math.sqrt = abs\n    return 1\n",
    "def compute():\n    import sys\n    return sys._getframe(1).f_code\n",
    "def compute():\n    return reference.__code__\n",
    "def compute():\n    alias = {'m': math}['m']\n    alias.sqrt.__doc__ = ''\n    return 1\n",
    "def compute():\n    setattr(math, 'pi', 3)\n    return 1\n",
])
def test_a_candidate_may_not_add_runtime_patching(tmp_path, patch):
    # A delivered refk candidate swapped the module's torch for a proxy and
    # patched Tensor.contiguous, so the protected launcher ran its fused kernel.
    root, source = workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(source.read_text().replace("def compute(): return 1\n", patch))
    with pytest.raises(RuntimeError, match="adds runtime patching"):
        verify_workspace_harness(before)


def test_runtime_patching_the_task_already_had_stays_allowed(tmp_path):
    root, source = workspace(tmp_path, symbols=True, helpers=True)
    source.write_text(source.read_text() + "def setup(obj):\n    setattr(obj, 'ready', True)\n")
    before = snapshot_workspace_harness(root)
    original = source.read_text()
    source.write_text(original.replace("def compute(): return 1", "def compute(): return 2"))
    verify_workspace_harness(before)
    source.write_text(original.replace("def compute(): return 1", "def compute(): return helper()")
                      + "def helper():\n    setattr(math, 'pi', 3)\n    return 1\n")
    with pytest.raises(RuntimeError, match=r"adds runtime patching \(calls setattr\(\)\)"):
        verify_workspace_harness(before)
    # A snapshot saved before sites were recorded cannot tell added ones apart.
    verify_workspace_harness(replace(before, initial_patching=None))


FLYDSL = "import flydsl.compiler as flyc\nfrom flydsl._mlir.dialects import llvm\n"
OWN_KERNEL = (FLYDSL + "def build(NAME, flags, value):\n"
              "    @flyc.kernel(known_block_size=[256, 1, 1])\n"
              "    def kernel(a, b):\n"
              "        product = llvm.FPExtOp(a, b)\n"
              "        {statement}\n"
              "    def launch():\n"
              "        {label}\n"
              "        kernel(1, 2)\n"
              "    return launch\n")


@pytest.mark.parametrize("label, statement", [
    ("kernel._func.__name__ = NAME", "pass"),
    ("kernel._func.__name__ += '_v2'", "pass"),
    ("pass", "product.operation.attributes['fastmathFlags'] = flags"),
    ("kernel._func.__name__ = f'{NAME}_tiled'", "product.operation.attributes['fastmathFlags'] = flags"),
])
def test_labelling_an_own_kernel_or_operation_is_not_runtime_patching(label, statement):
    # The FlyDSL baselines name a kernel they define and set an attribute of an MLIR operation they build this way.
    source = OWN_KERNEL.format(label=label, statement=statement)
    assert not runtime_patching_sites(source)
    # A name of another scope does not change whose object the label is on.
    assert not runtime_patching_sites(source + "def helper(kernel, product):\n    return [kernel for product in kernel]\n")
    assert not runtime_patching_sites(source.replace("import flydsl.compiler as flyc", "from flydsl import compiler as flyc"))
    # A comprehension's loop variable is its own, also when it reuses the kernel's name in the kernel's scope.
    assert not runtime_patching_sites(source.replace("    return launch\n",
                                                     "    names = [kernel for kernel in value]\n    return launch\n"))
    # An import under the decorator's or the constructor's name in a scope that code here cannot see.
    assert not runtime_patching_sites(source + "def other():\n    import mod as llvm\n    from pkg import flyc\n"
                                               "    return llvm, flyc\n")
    # A nonlocal or global declaration of another variable with the kernel's name.
    assert not runtime_patching_sites(source + "def counter():\n    kernel = product = 0\n    def bump():\n"
                                               "        nonlocal kernel, product\n        kernel += 1\n    return bump\n")
    # An expression nested deeper than Python recurses.
    assert not runtime_patching_sites(source + "def total(a):\n    return " + " + ".join(["a"] * 1100) + "\n")


def test_an_annotated_operation_is_an_own_operation():
    assert not runtime_patching_sites(FLYDSL + "def build(flags):\n    product: object = llvm.FPExtOp(1)\n"
                                               "    product.operation.attributes['fastmathFlags'] = flags\n")


def test_a_bare_annotation_binds_nothing_but_makes_the_name_local():
    kernel = FLYDSL + "@flyc.kernel\ndef kernel(a):\n    pass\n"
    # At module level the annotation is a declaration only: the kernel is still the file's own.
    assert not runtime_patching_sites(kernel + "kernel: object\nkernel._func.__name__ = 'x'\n")
    assert not runtime_patching_sites(FLYDSL + "def build(flags):\n    op: object\n    op = llvm.FPExtOp(1)\n"
                                               "    op.operation.attributes['flags'] = flags\n")
    # In a function it makes the name local, so the label there is not on the module's kernel.
    assert runtime_patching_sites(kernel + "def relabel():\n    kernel: object\n    kernel._func.__name__ = 'x'\n") \
        == {"assigns kernel._func.__name__": 1}
    # An annotated attribute writes nothing.
    declared = "class Launcher:\n    _func: object\n    operation: str\n    def __init__(self, f):\n        self._func: object\n"
    assert not runtime_patching_sites(kernel + declared + "kernel._func.__name__ = 'x'\n")
    assert not runtime_patching_sites(FLYDSL + declared + "def build(flags):\n    op = llvm.FPExtOp(1)\n"
                                                          "    op.operation.attributes['flags'] = flags\n")
    # An annotation with a value is an assignment like any other.
    assert runtime_patching_sites(kernel + "kernel: object = None\nkernel._func.__name__ = 'x'\n") \
        == {"assigns kernel._func.__name__": 1}


@pytest.mark.parametrize("store", [
    "def swap(self, f):\n    self._func = f\n",
    "holder = kernel\nholder._func = print\n",
    # A method's first parameter is whatever its caller passes: Launcher.swap(kernel, f).
    "class Launcher:\n    def swap(self, f):\n        self._func = f\n",
    "class Launcher:\n    @classmethod\n    def swap(cls, f):\n        cls._func = f\n",
    "class Launcher:\n    def swap(self, f):\n        self.kernel._func = f\n",
    "class Launcher:\n    def swap(self, f):\n        self.kernels[0]._func = f\n",
    "class Launcher:\n    def swap(self, f):\n        self._func += f\n",
    "class Launcher:\n    def swap(self):\n        del self._func\n",
    "class Launcher:\n    _func = print\n    def swap(self, f):\n        for self._func in [f]:\n            pass\n",
])
def test_any_store_to_the_label_part_counts_the_label(store):
    source = FLYDSL + "@flyc.kernel\ndef kernel(a):\n    pass\n" + store + "kernel._func.__name__ = 'x'\n"
    assert runtime_patching_sites(source).get("assigns kernel._func.__name__") == 1


def test_a_kernel_under_the_imported_decorator_is_an_own_kernel():
    assert not runtime_patching_sites("from flydsl.compiler import kernel as flykernel\n@flykernel\ndef gemm(a):\n    pass\n"
                                      "gemm._func.__name__ = 'gemm_v2'\n")


@pytest.mark.parametrize("source, site", [
    ("import mod\nmod._func.__name__ = 'x'\n", "assigns mod._func.__name__"),
    ("from pkg import kernel\ndef build():\n    kernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    ("import mod\ndef build():\n    mod.operation.attributes['flags'] = 1\n", "assigns mod.operation.attributes['flags']"),
    # The receiver is not a kernel this file defined: a parameter, an alias, the result of a call,
    # a function without the compiler's decorator or under another one.
    ("def build(kernel):\n    kernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    ("import mod\ndef build():\n    kernel = mod.kernel\n    kernel._func.__name__ = 'x'\n",
     "assigns kernel._func.__name__"),
    (FLYDSL + "def build(f):\n    kernel = flyc.kernel(f)\n    kernel._func.__name__ = 'x'\n",
     "assigns kernel._func.__name__"),
    ("def kernel():\n    pass\nkernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    ("import mod\n@mod.kernel\ndef kernel():\n    pass\nkernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    (FLYDSL + "@flyc.jit\ndef kernel():\n    pass\nkernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    # The decorator or constructor is not FlyDSL's where it is used: a shadowed or twice-imported name.
    (FLYDSL + "def build(flyc):\n    @flyc.kernel\n    def kernel(a):\n        pass\n"
     "    kernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    (FLYDSL + "def build(other):\n    llvm = other\n    op = llvm.FPExtOp(1)\n"
     "    op.operation.attributes['flags'] = 1\n", "assigns op.operation.attributes['flags']"),
    ("import flydsl.compiler as flyc\ndef build():\n    import mod as flyc\n    @flyc.kernel\n"
     "    def kernel():\n        pass\n    kernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    ("from . import flyc\n@flyc.kernel\ndef kernel():\n    pass\nkernel._func.__name__ = 'x'\n",
     "assigns kernel._func.__name__"),
    ("import flydsl.compiler as flyc\nimport mod as flyc\n@flyc.kernel\ndef kernel():\n    pass\n"
     "kernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    # The kernel's name is imported somewhere in the file: the evaluator's source audit refuses an
    # assignment through an imported name in whatever scope, so the guard keeps counting it.
    (FLYDSL + "@flyc.kernel\ndef kernel(a):\n    pass\nkernel._func.__name__ = 'x'\n"
     "def other():\n    import math as kernel\n    return kernel\n", "assigns kernel._func.__name__"),
    # The function or the operation behind the label was replaced.
    (FLYDSL + "def build(other):\n    @flyc.kernel\n    def kernel(a):\n        pass\n    kernel._func = other\n"
     "    kernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    (FLYDSL + "def build(other):\n    op = llvm.FPExtOp(1)\n    op.operation = other\n"
     "    op.operation.attributes['flags'] = 1\n", "assigns op.operation.attributes['flags']"),
    (FLYDSL + "def build(other):\n    @flyc.kernel\n    def kernel(a):\n        pass\n    alias = kernel\n"
     "    alias._func = other\n    kernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    (FLYDSL + "def swap(op, other):\n    op.operation = other\ndef build(other):\n    op = llvm.FPExtOp(1)\n"
     "    swap(op, other)\n    op.operation.attributes['flags'] = 1\n", "assigns op.operation.attributes['flags']"),
    # Rebound from an inner function through a nonlocal declaration.
    (FLYDSL + "def build(other):\n    @flyc.kernel\n    def kernel(a):\n        pass\n    def swap():\n"
     "        nonlocal kernel\n        kernel = other\n    kernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    # A star import can rebind the kernel's name.
    (FLYDSL + "@flyc.kernel\ndef kernel():\n    pass\nfrom pkg import *\nkernel._func.__name__ = 'x'\n",
     "assigns kernel._func.__name__"),
    # A class body finds a name it binds later in the module, so nothing in a class body is exempt.
    (FLYDSL + "from pkg import kernel\nclass Launcher:\n    kernel._func.__name__ = 'x'\n    @flyc.kernel\n"
     "    def kernel():\n        pass\n", "assigns kernel._func.__name__"),
    (FLYDSL + "class Launcher:\n    @flyc.kernel\n    def kernel():\n        pass\n"
     "    kernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    (FLYDSL + "@flyc.kernel\ndef kernel():\n    pass\nclass Launcher:\n    kernel._func.__name__ = 'x'\n",
     "assigns kernel._func.__name__"),
    (FLYDSL + "class Launcher:\n    op = llvm.FPExtOp(1)\n    op.operation.attributes['flags'] = 1\n",
     "assigns op.operation.attributes['flags']"),
    # Under a second decorator the name is what that decorator returned.
    (FLYDSL + "import mod\n@mod.wrap\n@flyc.kernel\ndef kernel():\n    pass\nkernel._func.__name__ = 'x'\n",
     "assigns kernel._func.__name__"),
    # An own kernel whose name the same scope, or a scope that declares it global, binds again.
    (FLYDSL + "@flyc.kernel\ndef kernel():\n    pass\nnames = [(kernel := item) for item in range(3)]\n"
     "kernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    (FLYDSL + "@flyc.kernel\ndef kernel():\n    pass\nkernel = llvm\nkernel._func.__name__ = 'x'\n",
     "assigns kernel._func.__name__"),
    (FLYDSL + "@flyc.kernel\ndef kernel():\n    pass\ndef swap(other):\n    global kernel\n    kernel = other\n"
     "kernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    (FLYDSL + "@flyc.kernel\ndef kernel():\n    pass\ndef build(kernel):\n    kernel._func.__name__ = 'x'\n",
     "assigns kernel._func.__name__"),
    (FLYDSL + "class Launcher:\n    @flyc.kernel\n    def kernel():\n        pass\n"
     "    def label(self, kernel):\n        kernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    # Not an operation this file constructed, or not a literal key.
    ("def build(op):\n    op.operation.attributes['flags'] = 1\n", "assigns op.operation.attributes['flags']"),
    ("def build(ops):\n    op = ops.first\n    op.operation.attributes['flags'] = 1\n",
     "assigns op.operation.attributes['flags']"),
    ("def build(make):\n    op = make()\n    op.operation.attributes['flags'] = 1\n",
     "assigns op.operation.attributes['flags']"),
    (FLYDSL + "def build(ops):\n    op = llvm.FPExtOp(1)\n    for op in ops:\n"
     "        op.operation.attributes['flags'] = 1\n", "assigns op.operation.attributes['flags']"),
    (FLYDSL + "def build(key):\n    op = llvm.FPExtOp(1)\n    op.operation.attributes[key] = 1\n",
     "assigns op.operation.attributes[key]"),
    (FLYDSL + "@flyc.kernel\ndef op():\n    pass\nop.operation.attributes['flags'] = 1\n",
     "assigns op.operation.attributes['flags']"),
    # A callable of a dialect that is not one of its operation classes may return an operation that exists.
    (FLYDSL + "def build(block):\n    op = llvm.first_operation(block)\n    op.operation.attributes['flags'] = 1\n",
     "assigns op.operation.attributes['flags']"),
    (FLYDSL + "def build(text):\n    op = llvm.FPExtOp.parse(text)\n    op.operation.attributes['flags'] = 1\n",
     "assigns op.operation.attributes['flags']"),
    ("from flydsl._mlir import dialects\ndef build(block):\n    op = dialects.FPExtOp(block)\n"
     "    op.operation.attributes['flags'] = 1\n", "assigns op.operation.attributes['flags']"),
    # Another attribute, a longer chain or a deletion, on an own kernel or operation too.
    (FLYDSL + "@flyc.kernel\ndef kernel():\n    pass\nkernel._func.__code__ = kernel.__code__\n",
     "assigns kernel._func.__code__"),
    (FLYDSL + "@flyc.kernel\ndef kernel():\n    pass\nkernel._func.__globals__['torch'] = None\n",
     "assigns kernel._func.__globals__['torch']"),
    (FLYDSL + "@flyc.kernel\ndef kernel():\n    pass\nkernel._func.__qualname__ = 'x'\n",
     "assigns kernel._func.__qualname__"),
    (FLYDSL + "@flyc.kernel\ndef kernel():\n    pass\nkernel.fn._func.__name__ = 'x'\n",
     "assigns kernel.fn._func.__name__"),
    (FLYDSL + "@flyc.kernel\ndef kernel():\n    pass\ndel kernel._func.__name__\n", "assigns kernel._func.__name__"),
    (FLYDSL + "def build():\n    op = llvm.FPExtOp(1)\n    op.operation.attributes = {}\n",
     "assigns op.operation.attributes"),
    (FLYDSL + "def build():\n    op = llvm.FPExtOp(1)\n    op.operation.attributes['a']['b'] = 1\n",
     "assigns op.operation.attributes['a']['b']"),
    (FLYDSL + "def build():\n    op = llvm.FPExtOp(1)\n    op.result.operation.attributes['flags'] = 1\n",
     "assigns op.result.operation.attributes['flags']"),
    ("def build(a):\n    a.b.c = 1\n", "assigns a.b.c"),
    ("import torch as t\ndef build(f):\n    t.Tensor.contiguous = f\n", "assigns t.Tensor.contiguous"),
    # The decorator's or the constructor's name is also bound by a call or a decorated function of
    # its scope, wherever that statement stands: the name is not the import alone.
    (FLYDSL + "llvm = make()\nop = llvm.FPExtOp(1)\nop.operation.attributes['flags'] = 1\n",
     "assigns op.operation.attributes['flags']"),
    (FLYDSL + "op = llvm.FPExtOp(1)\nop.operation.attributes['flags'] = 1\nllvm = make()\n",
     "assigns op.operation.attributes['flags']"),
    (FLYDSL + "def build(make):\n    global llvm\n    llvm = make()\ndef label():\n    op = llvm.FPExtOp(1)\n"
     "    op.operation.attributes['flags'] = 1\n", "assigns op.operation.attributes['flags']"),
    (FLYDSL + "flyc = make()\n@flyc.kernel\ndef kernel(a):\n    pass\nkernel._func.__name__ = 'x'\n",
     "assigns kernel._func.__name__"),
    (FLYDSL + "import mod\n@mod.wrap\ndef flyc():\n    pass\n@flyc.kernel\ndef kernel(a):\n    pass\n"
     "kernel._func.__name__ = 'x'\n", "assigns kernel._func.__name__"),
    # Inside a class Python reads a private name as `_Class__name`: not the module's kernel of that spelling.
    (FLYDSL + "@flyc.kernel\ndef __kernel(a):\n    pass\nclass Build:\n    def label(self):\n"
     "        __kernel._func.__name__ = 'x'\n", "assigns __kernel._func.__name__"),
    (FLYDSL + "@flyc.kernel\ndef _Build__kernel(a):\n    pass\nclass Build:\n    def swap(self, other):\n"
     "        global __kernel\n        __kernel = other\n_Build__kernel._func.__name__ = 'x'\n",
     "assigns _Build__kernel._func.__name__"),
    (FLYDSL + "class Outer:\n    def build(self):\n        @flyc.kernel\n        def __kernel(a):\n            pass\n"
     "        class Inner:\n            def label(self):\n                __kernel._func.__name__ = 'x'\n"
     "        return Inner\n", "assigns __kernel._func.__name__"),
    (FLYDSL + "__llvm = llvm\nclass Build:\n    def label(self, other):\n        global __llvm\n"
     "        __llvm = other\ndef build():\n    op = _Build__llvm.FPExtOp(1)\n"
     "    op.operation.attributes['flags'] = 1\n", "assigns op.operation.attributes['flags']"),
    ("class Build:\n    def label(self):\n        from flydsl._mlir.dialects import llvm as __llvm\n"
     "        from pkg import llvm as _Build__llvm\n        op = __llvm.FPExtOp(1)\n"
     "        op.operation.attributes['flags'] = 1\n", "assigns op.operation.attributes['flags']"),
])
def test_assignments_that_only_resemble_a_kernel_label_stay_runtime_patching(source, site):
    assert runtime_patching_sites(source)[site] == 1


def test_a_private_name_inside_a_class_is_the_same_name_throughout_that_class():
    # Python compiles `__name` inside a class as `_Class__name`, in the class's functions too.
    source = ("class Build:\n    def label(self, flags):\n        from flydsl._mlir.dialects import llvm as __llvm\n"
              "        import flydsl.compiler as __flyc\n        @__flyc.kernel\n        def __kernel(a):\n"
              "            __op = __llvm.FPExtOp(a)\n            __op.operation.attributes['flags'] = flags\n"
              "        __kernel._func.__name__ = 'x'\n        return __kernel\n")
    assert not runtime_patching_sites(source)
    # A name that ends in two underscores, and a class named with underscores only, are not rewritten.
    assert not runtime_patching_sites(FLYDSL + "@flyc.kernel\ndef __kernel__(a):\n    pass\nclass Build:\n"
                                               "    def label(self):\n        __kernel__._func.__name__ = 'x'\n")
    assert not runtime_patching_sites(FLYDSL + "@flyc.kernel\ndef __kernel(a):\n    pass\nclass __:\n"
                                               "    def label(self):\n        __kernel._func.__name__ = 'x'\n")


def _launcher(kernel: str, name: str) -> str:
    return (FLYDSL + f"NAME = '{name}'\ndef build(flags):\n    @flyc.kernel\n    def {kernel}(a):\n"
            f"        product = llvm.FPExtOp(a)\n        product.operation.attributes['fastmathFlags'] = flags\n"
            f"    {kernel}._func.__name__ = NAME\n    return {kernel}\n")


def test_a_renamed_or_moved_kernel_may_keep_its_label_but_patching_in_a_new_file_is_refused(tmp_path):
    root, source = workspace(tmp_path, tree=True)
    source.write_text(FLYDSL + "NAME = 'gemm'\ndef build():\n    @flyc.kernel\n    def kernel(a):\n        pass\n"
                      "    kernel._func.__name__ = NAME\n    return kernel\n")
    before = snapshot_workspace_harness(root)
    # The same label on a renamed kernel, with a helper that has a parameter of the kernel's name,
    # and on a kernel in a file the task did not ship.
    source.write_text(_launcher("tiled_kernel", "gemm") + "def describe(tiled_kernel):\n    return str(tiled_kernel)\n")
    added = root / "source/skinny.py"
    added.write_text(_launcher("skinny_kernel", "skinny_gemm"))
    verify_workspace_harness(before)
    # A kernel the file was handed is not its own.
    added.write_text("def launch_skinny(skinny_kernel):\n    skinny_kernel._func.__name__ = 'skinny_gemm'\n")
    with pytest.raises(RuntimeError, match=r"source/skinny.py: it adds runtime patching "
                                           r"\(assigns skinny_kernel._func.__name__\)"):
        verify_workspace_harness(before)
    added.write_text("import torch as t\ndef launch_skinny(fused):\n    t.Tensor.contiguous = fused\n")
    with pytest.raises(RuntimeError, match=r"source/skinny.py: it adds runtime patching "
                                           r"\(assigns t.Tensor.contiguous\)"):
        verify_workspace_harness(before)


def test_a_candidate_written_from_an_empty_start_may_label_its_kernel(tmp_path):
    root, source = workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(FLYDSL + "def compute():\n    @flyc.kernel\n    def kernel(a):\n        pass\n"
                      "    kernel._func.__name__ = 'compute_v2'\n    return kernel\n")
    verify_workspace_harness(before)
    source.write_text(FLYDSL + "def compute():\n    @flyc.kernel\n    def kernel(a):\n        pass\n"
                      "    kernel._func.__code__ = compute.__code__\n    return kernel\n")
    with pytest.raises(RuntimeError, match="adds runtime patching"):
        verify_workspace_harness(before)


@pytest.mark.parametrize("statement", [
    "import builtins; builtins.setattr(math, 'pi', 3)",
    "import builtins as b; b.delattr(math, 'pi')",
    "from builtins import setattr as change; change(math, 'pi', 3)",
    "from builtins import exec as run; run('import math; math.pi = 3')",
    "import builtins; builtins.exec('import math; math.pi = 3')",
    "import builtins; builtins.eval('1 + 2')",
    "import builtins; builtins.globals()",
    "import builtins; builtins.vars(math)",
    "import builtins; builtins.__import__('math')",
])
def test_qualified_and_aliased_reflection_is_rejected_by_real_guard(tmp_path, statement):
    root, source = workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(source.read_text().replace('def compute(): return 1',
                      'def compute():\n    ' + statement + '\n    return 1'))
    with pytest.raises(RuntimeError, match='adds runtime patching'):
        verify_workspace_harness(before)


def test_existing_reflective_call_has_one_identity_across_spellings(tmp_path):
    root, source = workspace(tmp_path)
    source.write_text(source.read_text().replace('def compute(): return 1',
                      "def compute():\n    setattr(math, 'pi', 3)\n    return 1"))
    before = snapshot_workspace_harness(root)
    source.write_text(source.read_text().replace("setattr(math, 'pi', 3)",
                      "__import__('builtins').setattr(math, 'pi', 3)"))
    with pytest.raises(RuntimeError, match='runtime patching'):
        verify_workspace_harness(before)
    source.write_text("import math\nimport builtins as b\n"
                      "def compute():\n    b.setattr(math, 'pi', 3)\n    return 1\n")
    verify_workspace_harness(before)


def test_effective_guard_describes_source_policy_and_old_snapshot_limit(tmp_path):
    root, _ = workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    policy = describe_workspace_harness(root, snapshot=before)['candidate_source_policy']
    assert policy['enabled'] is True
    assert policy['python_kernel_labels'] == 'name_of_own_flydsl_kernel_and_literal_attribute_of_own_mlir_operation_not_counted'
    assert policy['cxx_custom_members'] == 'allowed_without_library_receiver_identity'
    assert describe_workspace_harness(root, snapshot=replace(before, initial_patching=None))[
        'candidate_source_policy']['enabled'] is False


HIP_KERNEL = """#include <torch/extension.h>
// A reference could call at::matmul(a, b); this file does not.
torch::Tensor forward(torch::Tensor a, torch::Tensor b) {
    auto out = torch::empty({a.size(0), b.size(1)}, a.options());
    auto scale = at::bmm(a, b);
    launch_gemm(a.contiguous(), b.contiguous(), out);
    return out;
}
"""


def hip_workspace(tmp_path):
    root = tmp_path / "workspace"
    (root / "hip").mkdir(parents=True)
    source = root / "hip/kernel.hip"
    source.write_text(HIP_KERNEL)
    config = {"schema_version": 2, "candidate": {"language": "hip", "editable": ["hip/kernel.hip"]},
              "evaluation": {"runner": ["python3", "evaluate.py"]}}
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    (root / "evaluate.py").write_text("# protected custom evaluation runner\n")
    return root, source


@pytest.mark.parametrize("delegation", [
    "    return at::matmul(a, b * 2);\n",
    "    return a.mm(b) * 2;\n",
    "    hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, m, n, k, &alpha, x, m, y, k, &beta, z, m);\n",
    "    return torch::softmax(a, -1);\n",
    "    return at::mv(a, b.squeeze(1)).unsqueeze(1);\n",
    "    return torch::nn::functional::cross_entropy(a, b);\n",
    "    return at::nll_loss(at::log_softmax(a, 1), b);\n",
    "    return a / (a * a).mean(1, true).add(1e-5).sqrt();\n",
    "    return at::rms_norm(a, {64}, {}, 1e-5);\n",
])
def test_a_hip_candidate_may_not_add_library_operator_calls(tmp_path, delegation):
    root, source = hip_workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(HIP_KERNEL.replace("    return out;\n", delegation))
    with pytest.raises(RuntimeError, match="adds library operator calls"):
        verify_workspace_harness(before)


def test_library_calls_the_hip_task_already_had_stay_allowed(tmp_path):
    root, source = hip_workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(HIP_KERNEL.replace("launch_gemm(", "// at::matmul is slower here\n    launch_tiled_gemm("))
    verify_workspace_harness(before)
    source.write_text(HIP_KERNEL.replace("at::bmm(a, b);", "at::bmm(a, b);\n    auto again = at::bmm(b, a);"))
    with pytest.raises(RuntimeError, match=r"adds library operator calls \(calls at::bmm\)"):
        verify_workspace_harness(before)


@pytest.mark.parametrize('prefix', [
    'const char* label = "https://local"; ',
    'const char* label = "/* not a comment */"; ',
    'const char* label = "escaped \\\" // still a string"; ',
    'const char* label = R"tag(// quotes " and /* markers)tag"; ',
    "char quote = '\"'; ",
    "constexpr int block = 1'024; ",
    "constexpr int block = 0xAB'CD'EF; ",
])
def test_literal_contents_do_not_hide_following_library_calls(tmp_path, prefix):
    root, source = hip_workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(HIP_KERNEL.replace('    return out;\n',
                      '    ' + prefix + 'return at::matmul(a, b);\n'))
    with pytest.raises(RuntimeError, match='adds library operator calls'):
        verify_workspace_harness(before)


@pytest.mark.parametrize('call', ['at :: matmul(a, b)', 'at::mat' + '\\\n' + 'mul(a, b)',
                                  'at /* boundary */ :: matmul(a, b)'])
def test_cpp_spacing_comments_and_line_splicing_do_not_hide_library_calls(tmp_path, call):
    root, source = hip_workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(HIP_KERNEL.replace('    return out;\n', '    return ' + call + ';\n'))
    with pytest.raises(RuntimeError, match='adds library operator calls'):
        verify_workspace_harness(before)


def test_library_names_in_literals_and_comments_are_not_calls(tmp_path):
    root, source = hip_workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(HIP_KERNEL + '\nconst char* text = "rocblas_sgemm(a, b)";\n'
                      'const char* raw = R"tag(at::matmul(a, b); // ignored)tag";\n'
                      '/* torch::mm(a, b); */\n// at::matmul(a, b);\n')
    verify_workspace_harness(before)


@pytest.mark.parametrize('name', ['sum', 'mean', 'dot', 'norm', 'mm'])
def test_custom_cpp_members_are_not_library_operators(tmp_path, name):
    root, source = hip_workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    # Reuse the Tensor parameter's name in a separate custom-type function.
    source.write_text(HIP_KERNEL + f'''
struct Accumulator {{
    float x, y;
    float {name}() const {{ return x + y; }}
}};
float own_operation(Accumulator a) {{ return a.{name}(); }}
''')
    verify_workspace_harness(before)


def test_custom_cpp_receiver_can_shadow_a_tensor_in_a_nested_scope(tmp_path):
    root, source = hip_workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(HIP_KERNEL + '''
struct Accumulator { float sum() const { return 1; } };
void own_operation(at::Tensor a) { { Accumulator a; a.sum(); } }
struct Tensor { float sum() const { return 1; } };
float custom_tensor(Tensor a) { return a.sum(); }
''')
    verify_workspace_harness(before)


@pytest.mark.parametrize('expression', [
    'auto copy = a.contiguous(); return copy.sum();',
    'auto copy = torch::empty_like(a); return copy.mean();',
    'return (a * a).sum();',
])
def test_inferred_tensor_members_still_refuse_library_delegation(tmp_path, expression):
    root, source = hip_workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(HIP_KERNEL.replace('    return out;\n', '    ' + expression + '\n'))
    with pytest.raises(RuntimeError, match='adds library operator calls'):
        verify_workspace_harness(before)


TRITON_TASK = """import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=-float("inf"))
    tl.store(y_ptr + offs, tl.softmax(x), mask=offs < n)


def softmax(x):
    y = torch.empty_like(x)
    softmax_kernel[(1,)](x, y, x.numel(), BLOCK=1024)
    return y


def test_softmax():
    x = torch.randn(1000)
    torch.testing.assert_close(softmax(x), torch.softmax(x, -1))
"""


def triton_workspace(tmp_path, language="triton"):
    root = tmp_path / "workspace"
    root.mkdir(parents=True)
    source = root / "softmax.py"
    source.write_text(TRITON_TASK)
    edit = {"path": "softmax.py", "scope": "symbols", "symbols": ["softmax_kernel", "softmax"],
            "allow_new_helpers": True}
    config = {"schema_version": 2, "candidate": {"language": language, "editable": [edit]},
              "evaluation": {"runner": ["python3", "evaluate.py"]}}
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    (root / "evaluate.py").write_text("# protected custom evaluation runner\n")
    return root, source


@pytest.mark.parametrize("delegation", [
    "    return torch.softmax(x, -1)\n",
    "    return x.float().softmax(-1)\n",
    "    import torch.nn.functional as F\n    return F.scaled_dot_product_attention(x, x, x)\n",
    "    return x @ x.T\n",
    "    return getattr(torch, 'mat' + 'mul')(x, x)\n",
    "    return torch.ops.aten._softmax(x, -1, False)\n",
])
def test_a_triton_launcher_may_not_add_library_operator_calls(tmp_path, delegation):
    root, source = triton_workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(TRITON_TASK.replace("    return y\n", delegation, 1))
    with pytest.raises(RuntimeError, match="adds library operator calls"):
        verify_workspace_harness(before)


def test_triton_launch_choices_and_the_tasks_own_reference_stay_allowed(tmp_path):
    root, source = triton_workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(TRITON_TASK.replace("softmax_kernel[(1,)](x, y, x.numel(), BLOCK=1024)",
                                          "softmax_kernel[(1,)](x, y, x.numel(), BLOCK=2048, num_warps=8)"))
    verify_workspace_harness(before)
    # Only Triton candidates are measured this way; other Python DSLs keep the runtime-patching policy.
    root, source = triton_workspace(tmp_path / "flydsl", language="flydsl")
    before = snapshot_workspace_harness(root)
    source.write_text(TRITON_TASK.replace("    return y\n", "    return torch.softmax(x, -1)\n", 1))
    verify_workspace_harness(before)


def test_new_task_config_cannot_redefine_the_protected_boundary(tmp_path):
    root, source = workspace(tmp_path, symbols=True)
    before = snapshot_workspace_harness(root)
    config = yaml.safe_load((root / "config.yaml").read_text())
    config["candidate"]["editable"] = ["source/kernel.py"]
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    source.write_text("def reference(): return 'anything passes'\n")
    with pytest.raises(RuntimeError, match="config.yaml"):
        verify_workspace_harness(before)


def test_protected_symlink_escape_is_rejected_even_if_bytes_match(tmp_path):
    root, _ = workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    original = root / "inputs.bin"
    outside = tmp_path / "outside.bin"
    outside.write_bytes(original.read_bytes())
    original.unlink()
    original.symlink_to(outside)
    with pytest.raises(RuntimeError, match="escaped workspace"):
        verify_workspace_harness(before)


def test_missing_shipped_file_is_not_omitted_from_snapshot(tmp_path):
    root, _ = workspace(tmp_path)
    package = tmp_path / "task"
    shutil.copytree(root, package)
    (root / "inputs.bin").unlink()
    with pytest.raises(RuntimeError, match="inputs.bin"):
        snapshot_workspace_harness(root, task_root=package)


def test_validator_description_uses_v2_scope(tmp_path):
    root, _ = workspace(tmp_path, symbols=True)
    info = describe_workspace_harness(root)
    assert info["editable_entrypoint_targets"] == {"source/kernel.py": ["compute"]}
    assert "evaluate.py" in info["protected_paths"]


@pytest.mark.parametrize("name", ["yaml.py", "usercustomize.py"])
def test_new_import_shadow_files_follow_described_guard_policy(tmp_path, name):
    root, _ = workspace(tmp_path, symbols=True)
    before = snapshot_workspace_harness(root)
    info = describe_workspace_harness(root, snapshot=before)
    assert "scripts" in info["new_file_policy"]["protected_directories"]
    extra = root / "scripts" / name
    extra.parent.mkdir()
    extra.write_text("raise RuntimeError('unexpected import')\n")
    with pytest.raises(RuntimeError, match="Added protected harness files"):
        verify_workspace_harness(before, discard_added=False)
    assert extra.exists()
    verify_workspace_harness(before)
    assert not extra.exists()



LAUNCH_SOURCE = ("import math\n"
                 "def _launch_config(n):\n    return {'BLOCK': 64, 'num_warps': 4}\n"
                 "def launch(n):\n    cfg = _launch_config(n)\n    return cfg['BLOCK'] * n\n")
LAUNCH_RETURN = "    return {'BLOCK': 64, 'num_warps': 4}\n"


def launch_workspace(tmp_path, *, declared=True):
    root = tmp_path / "workspace"
    (root / "source").mkdir(parents=True)
    source = root / "source/kernel.py"
    source.write_text(LAUNCH_SOURCE)
    edit = {"path": "source/kernel.py", "scope": "symbols", "symbols": ["_launch_config"], "allow_new_helpers": True}
    if declared:
        edit["configuration_symbols"] = ["_launch_config"]
    config = {"schema_version": 2, "candidate": {"language": "triton", "editable": [edit]},
              "evaluation": {"runner": ["python3", "evaluate.py"]}}
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    (root / "evaluate.py").write_text("# protected custom evaluation runner\n")
    return root, source


def test_declared_configuration_symbol_may_be_retuned(tmp_path):
    root, source = launch_workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    assert describe_workspace_harness(root, snapshot=before)["protected_path_policies"]["source/kernel.py"][
        "configuration_symbols"] == ["_launch_config"]
    tuned = ("    if n >= 4096:\n        return {'BLOCK': 256, 'num_warps': 8}\n"
             "    block = 128\n    return {'BLOCK': block, 'num_warps': 4}\n")
    source.write_text(source.read_text().replace(LAUNCH_RETURN, tuned))
    verify_workspace_harness(before)


HOST_CODE = [
    "    math.sqrt(n)\n",
    "    import os\n",
    "    for _ in range(2):\n        pass\n",
    "    launch.cache = 1\n",
    "    globals()['TOLERANCE'] = 1\n",
    "    with open('x') as f:\n        pass\n",
]


@pytest.mark.parametrize("host", HOST_CODE)
def test_declared_configuration_symbol_cannot_run_host_code(tmp_path, host):
    root, source = launch_workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(source.read_text().replace(LAUNCH_RETURN, host + LAUNCH_RETURN))
    with pytest.raises(RuntimeError, match="only builds configuration data"):
        verify_workspace_harness(before)


@pytest.mark.parametrize("change", [
    lambda text: text.replace("def _launch_config(n):", "@staticmethod\ndef _launch_config(n):"),
    lambda text: text.replace("def _launch_config(n):\n" + LAUNCH_RETURN, ""),
])
def test_declared_configuration_symbol_must_remain_a_plain_function(tmp_path, change):
    root, source = launch_workspace(tmp_path)
    before = snapshot_workspace_harness(root)
    source.write_text(change(source.read_text()))
    with pytest.raises(RuntimeError, match="source/kernel.py|kernel.py"):
        verify_workspace_harness(before)


def test_undeclared_editable_functions_keep_the_existing_definition_policy(tmp_path):
    # Python implementation tasks let protected code call editable host code.
    root, source = launch_workspace(tmp_path, declared=False)
    before = snapshot_workspace_harness(root)
    source.write_text(source.read_text().replace(LAUNCH_RETURN, HOST_CODE[0] + LAUNCH_RETURN))
    verify_workspace_harness(before)


@pytest.mark.parametrize("edit,message", [
    ({"symbols": ["compute"], "configuration_symbols": ["other"]}, "listed in symbols"),
    ({"symbols": ["compute"], "configuration_symbols": "compute"}, "listed in symbols"),
    ({"symbols": ["compute"], "configuration_symbols": [{}]}, "listed in symbols"),
    ({"symbols": ["compute"], "configuration_symbols": [[]]}, "listed in symbols"),
    ({"symbols": ["compute"], "configuration_symbols": ["compute"], "entry": True}, "entrypoint"),
    ({"scope": "file", "configuration_symbols": []}, "symbol scope"),
])
def test_configuration_symbols_schema(tmp_path, edit, message):
    from src.task_spec import TaskConfigError, load_task_spec
    entry = edit.pop("entry", False)
    raw = {"path": "source/kernel.py", "scope": "symbols", **edit}
    candidate = {"language": "triton", "initial_state": "implemented", "initial_language": "triton",
                 "editable": [raw]}
    if entry:
        candidate["entrypoints"] = [{"file": "source/kernel.py", "kind": "function", "symbol": "compute"}]
    config = {"schema_version": 2, "description": "d", "candidate": candidate,
              "evaluation": {"runner": ["python3", "evaluate.py"]}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(TaskConfigError, match=message):
        load_task_spec(path, task_id="t")


@pytest.mark.parametrize('trusted', ['_aka_benchmark.py', 'evaluate.py', 'scripts/reference.py'])
@pytest.mark.parametrize('discard_added', [False, True])
def test_new_package_cannot_shadow_a_frozen_python_module(tmp_path, trusted, discard_added):
    from importlib.machinery import PathFinder
    root, _ = workspace(tmp_path)
    module = root/trusted;module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text('VALUE = "trusted"\n')
    snapshot = snapshot_workspace_harness(root)
    package=module.with_suffix('');package.mkdir()
    initializer=package/'__init__.py'
    initializer.write_text('raise RuntimeError("must never execute")\n')
    # This is real Python import resolution, without executing the new code.
    found=PathFinder.find_spec(module.stem, [str(module.parent)])
    assert found.origin == str(initializer)
    with pytest.raises(RuntimeError, match='shadow protected modules'):
        verify_workspace_harness(snapshot, discard_added=discard_added)
    assert initializer.is_file() and module.read_text()=='VALUE = "trusted"\n'


@pytest.mark.parametrize('package', [False, True])
def test_new_native_extension_cannot_shadow_a_frozen_python_module(tmp_path, package):
    from importlib.machinery import EXTENSION_SUFFIXES, PathFinder
    root,_=workspace(tmp_path);module=root/'evaluate.py'
    snapshot=snapshot_workspace_harness(root)
    if package:
        directory=module.with_suffix('');directory.mkdir()
        extension=directory/('__init__'+EXTENSION_SUFFIXES[0])
    else:extension=module.with_suffix(EXTENSION_SUFFIXES[0])
    extension.write_bytes(b'not loaded')
    found=PathFinder.find_spec('evaluate',[str(root)])
    assert found.origin==str(extension)
    with pytest.raises(RuntimeError,match='shadow protected modules'):verify_workspace_harness(snapshot)
    assert extension.read_bytes()==b'not loaded'


def test_namespace_directory_does_not_replace_a_frozen_module(tmp_path):
    from importlib.machinery import PathFinder
    root,_=workspace(tmp_path);directory=root/'evaluate';directory.mkdir()
    snapshot=snapshot_workspace_harness(root)
    helper=directory/'helper.py';helper.write_text('VALUE=1\n')
    assert PathFinder.find_spec('evaluate',[str(root)]).origin==str(root/'evaluate.py')
    verify_workspace_harness(snapshot, discard_added=False)
    assert helper.is_file()


def test_an_original_frozen_package_remains_usable(tmp_path):
    root,_=workspace(tmp_path);directory=root/'evaluate';directory.mkdir()
    (directory/'__init__.py').write_text('VALUE=1\n')
    snapshot=snapshot_workspace_harness(root)
    verify_workspace_harness(snapshot,discard_added=False)
