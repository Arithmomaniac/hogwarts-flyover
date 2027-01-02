"""Which test modules a run on a raised or lowered world (tools.testrun --shift) need not repeat.

The shift reaches a test only through the environment (HOG_DATUM_SHIFT_M, which src/assets_testing.py reads), and the
world only through a file. So a module is not repeated when neither it nor any repository module it can import, through
any depth and inside functions too, reads the environment, reads a file or starts a process: its tests would do exactly
what they did on the registered world. That is worked out from the code on every run, never from a list of test modules,
so a module that starts to use the world is repeated from then on. So is one that uses anything this cannot judge: a
package outside OUTSIDE, an import whose name is made as the code runs, or a file that does not parse."""
import ast
from pathlib import Path

from tools.stages import _module_file, rel

# packages from outside the repository that only compute, but for the names in READS
OUTSIDE = {"__future__", "collections", "copy", "dataclasses", "functools", "itertools", "math", "numpy", "pathlib", "PIL", "random",
           "re", "scipy", "shapely", "sys", "typing", "unittest"}
# names through which those packages reach a file, the environment or a module named by a string
READS = {"open", "read_text", "read_bytes", "load", "loadtxt", "genfromtxt", "fromfile", "fromregex", "memmap", "open_memmap",
         "DataSource", "ctypeslib", "io", "datasets", "os", "modules", "patch", "TestLoader", "defaultTestLoader"}
BUILTINS = {"eval", "exec", "compile", "__import__", "__builtins__", "__loader__", "__spec__"}
BY_NAME = {"importlib", "pkgutil"}      # allowed only where a package imports its own modules (own_modules)


def own_modules(tree, path):
    """(whether the package at `path` imports all of its own modules by name, the nodes that do), as src/materials does:
    importlib.import_module(f"{__name__}.{...}") over pkgutil.iter_modules(__path__)."""
    nodes, imports = set(), False
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call) and len(n.args) == 1 and not n.keywords):
        function, given = ast.unparse(call.func), call.args[0]
        if function == "pkgutil.iter_modules" and ast.unparse(given) == "__path__":
            nodes.add(id(call.func.value))
        elif function == "importlib.import_module" and path.name == "__init__.py" and isinstance(given, ast.JoinedStr) \
                and ast.unparse(given).startswith(("f'{__name__}.", 'f"{__name__}.')):
            nodes.add(id(call.func.value))
            imports = True
    return imports, nodes


def look(path):
    """(the repository files that the code in `path` can import, why it may read the world, or None)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, SyntaxError) as e:
        return [], f"cannot be read ({e})"
    whole, known = own_modules(tree, path)
    files = sorted(path.parent.rglob("*.py")) if whole else []
    for n in ast.walk(tree):
        names = []
        if isinstance(n, ast.Import):
            names = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                return files, "has a relative import"
            names = [n.module]
        for name in names:
            parts = name.split(".")
            found = [f for k in range(len(parts)) if (f := _module_file(".".join(parts[:k + 1])))]
            files += found
            if not found and name not in BY_NAME and (parts[0] not in OUTSIDE or READS & set(parts)):
                return files, f"imports {name}"
        if isinstance(n, ast.ImportFrom):
            files += [f for a in n.names if (f := _module_file(f"{n.module}.{a.name}"))]
        used = {n.id} if isinstance(n, ast.Name) else {n.attr} if isinstance(n, ast.Attribute) else \
            {a.name for a in n.names} if isinstance(n, ast.ImportFrom) else set()
        if isinstance(n, ast.Import) and any(a.name in BY_NAME and a.asname for a in n.names):
            return files, "imports modules by name"
        if isinstance(n, ast.Name) and (n.id in BUILTINS or n.id in BY_NAME and id(n) not in known):
            return files, f"uses {n.id}"
        if used & READS:
            return files, f"uses {min(used & READS)}"
    return files, None


def judge(path):
    """(whether tests in the module at `path` may depend on the world, why or why not)."""
    path = Path(path)
    seen, todo = set(), [path]
    while todo:
        file = todo.pop(0)
        if file in seen:
            continue
        seen.add(file)
        files, why = look(file)
        if why:
            return True, f"{file.name} {why}"
        todo += files
    others = ", ".join(sorted(rel(f) for f in seen - {path}))
    return False, ("not repeated on the shifted world: neither the module nor what it imports reads the world or its shift, so "
                   f"the run on the registered world is its verdict ({others or 'it imports nothing of the repository'})")
