"""The page's WebGL programs, assembled on the CPU as the page assembles them, for the glslang check (test_shaders.py).

The page builds its programs in JavaScript (template_b.html), one statement each: from the raymarcher's fragment source
with the #defines and the lamp glow put in, a pass chosen by #define lines, or from a shader literal of the pass's own.
This module reads that script through assemble.py and takes the same steps. A step it does not recognise raises
ValueError, so a change in the page's shader plumbing stops the check rather than leaving it checking something else.
test_render_core.py compares the result with the sources the page hands to WebGL.
"""
import ast
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from typing import NamedTuple

import assemble

STRING = r'"(?:[^"\\\n]|\\.)*"'
LITERAL = rf"(?:{STRING}|`[^`]*`)"
GROUND_KEYS = ()                     # defines the page samples from its terrain (none since the raymarched objects went)
ESCAPES = {"n": "\n", "t": "\t", "\\": "\\", '"': '"', "'": "'"}


class Program(NamedTuple):
    name: str                # the page's variable for it
    vertex: str
    fragment: str


def fl(x):
    """JavaScript's (+x).toFixed(4): the exact binary value rounded half away from zero, with no sign on zero."""
    x = float(x)
    if x < 0:
        return "-" + fl(-x)
    return str(Decimal(abs(x)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def js_number(x):
    """String(x) for a finite JavaScript number."""
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def js_replace(text, old, new, what):
    """String.prototype.replace with string arguments, which replaces the first occurrence: here it must be the only one,
    and the replacement may hold no '$', which the method would interpret."""
    if text.count(old) != 1:
        raise ValueError(f"{what}: {old!r} occurs {text.count(old)} times, not once")
    if "$" in new:
        raise ValueError(f"{what}: the replacement holds '$', which String.replace interprets")
    return text.replace(old, new, 1)


class Source:
    """template_b.html, the script that builds the programs, with the registry's sections filled in."""

    def __init__(self):
        self.text = assemble.part_b()

    def one(self, pattern, what):
        found = re.findall(pattern, self.text, re.S)
        if len(found) != 1:
            raise ValueError(f"{what}: {len(found)} matches in template_b.html, expected one")
        return found[0]

    def number(self, name):
        return float(self.one(rf"\b{name} = (-?\d+(?:\.\d+)?)[,;]", f"the number {name}"))


class Script(Source):
    """The script evaluated for one set of #defines, with the fragment source as the page builds it."""

    def __init__(self, defs):
        super().__init__()
        self.defs = dict(defs)
        self.used = set()
        self._check_fragment_statement()
        self.fragment = js_replace(js_replace(assemble.fragment(), "//__DEFINES__",
                                              "\n".join(f"#define {k} {v}" for k, v in self.defs.items()), "fragSrc"),
                                   "//__LAMPS__", self.literal("lampGlsl"), "fragSrc")

    def _check_fragment_statement(self):
        self.one(re.escape('const fragSrc = $("fragSrc").textContent.replace("//__DEFINES__", Object.entries(defs).map('
                           '([k, v]) => `#define ${k} ${v}`).join("\\n"))\n    .replace("//__LAMPS__", lampGlsl);'),
                 "the fragSrc statement")

    def string(self, literal):
        """The value of a JavaScript string or template literal."""
        if literal.startswith('"'):
            return re.sub(r"\\(.)", lambda m: ESCAPES[m.group(1)], literal[1:-1])
        body = literal[1:-1]
        if "\\" in body:
            raise ValueError("a template literal with escapes")
        return re.sub(r"\$\{([^}]*)\}", lambda m: self.value(m.group(1).strip()), body)

    def literal(self, name):
        self.used.add(name)
        return self.string(self.one(rf"\bconst {name} = ({LITERAL});", f"the {name} literal"))

    def arithmetic(self, expr):
        def run(node):
            if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
                return OPERATORS[type(node.op)](run(node.left), run(node.right))
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return -run(node.operand)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.Name):
                return self.number(node.id)
            raise ValueError(f"shaders.py cannot evaluate {expr!r}")
        return run(ast.parse(expr, mode="eval").body)

    def define(self, name):
        found = re.search(rf"#define {name} (\S+)", self.fragment)
        if found is None:
            raise ValueError(f"defOf({name!r}): no such #define in the fragment source")
        return found.group(1)

    def value(self, expr):
        """The text of one ${expr} in the page's shader literals."""
        if m := re.fullmatch(r"defs\.(\w+)", expr):
            return str(self.defs[m.group(1)])
        if m := re.fullmatch(r'defOf\("(\w+)"\)', expr):
            return self.define(m.group(1))
        if m := re.fullmatch(r"fl\((.*)\)", expr):
            return fl(self.arithmetic(m.group(1)))
        if re.fullmatch(r"[A-Za-z_]\w*", expr):
            return self.literal(expr) if re.search(rf"\bconst {expr} = `", self.text) else js_number(self.number(expr))
        raise ValueError(f"shaders.py does not know how the page evaluates ${{{expr}}}")

    def source(self, ref):
        """A shader source the page names: a literal, one derived from another by String.replace calls
        (`const x = base.replace(old, new)...;`), or a string written in place."""
        if ref.startswith('"'):
            return self.string(ref)
        if ref == "vsSrc":
            return self.string(self.one(rf"\bconst vsSrc = ({STRING});", "vsSrc"))
        if re.search(rf"\bconst {ref} = \w+\.replace\(", self.text):
            base, chain = self.one(rf"\bconst {ref} = (\w+)((?:\.replace\({LITERAL},\s*{LITERAL}\))+);", ref)
            text = self.source(base)
            for old, new in re.findall(rf"\.replace\(({LITERAL}),\s*({LITERAL})\)", chain, re.S):
                text = js_replace(text, self.string(old), self.string(new), ref)
            return text
        return self.literal(ref)


OPERATORS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
             ast.Div: lambda a, b: a / b}


PASS = """  const pass = (...names) => fragSrc.replace("#version 300 es", ["#version 300 es", ...names.map((n) => `#define ${n} 1`)].join("\\n"));
  const treeProgram = (fs, vs) => (TREES_ON ? program(fs, vs) : null);
"""


def programs(defs):
    """Every program the page links, in the order it hands their sources to WebGL (vertex shader, then fragment). The
    mesh trees' programs (treeProgram) are among them when MESH_TREES is among the #defines: the default, which
    ?trees=raymarched turns off."""
    s = Script(defs)
    s.one(re.escape(PASS), "the pass and treeProgram helpers")
    fragment = (rf'pass\(({STRING}(?:, {STRING})*)\)(?:\.replace\(({STRING}), (\w+)\))?|(\w+|{STRING})')
    call = re.compile(rf"^  const (\w+) = (program|treeProgram)\((?:{fragment})(?:, (\w+))?\);$", re.M)
    made = s.text.replace(PASS, "").replace("  function program(fs, vs = vsSrc) {\n", "")
    rest = call.sub("", made)
    if found := re.search(r".*\b(?:program|treeProgram)\(.*", rest):
        raise ValueError(f"shaders.py does not know this call: {found.group(0).strip()[:120]!r}")
    vertex, out = s.source("vsSrc"), []
    for name, kind, names, marker, insert, ref, vs in call.findall(made):
        if names:
            text = "\n".join(["#version 300 es", *(f"#define {n} 1" for n in re.findall(r'"([^"]*)"', names))])
            source = js_replace(s.fragment, "#version 300 es", text, name)
            if marker:
                source = js_replace(source, s.string(marker), s.source(insert), name)
        else:
            source = s.source(ref)
        if kind == "program" or "MESH_TREES" in s.defs:
            out.append(Program(name, s.source(vs) if vs else vertex, source))
        elif vs:
            s.source(vs)                             # its literal is read, though this page builds no such program
    shaders = set(re.findall(r"\bconst (\w+) = `#version", s.text))
    if shaders - s.used:
        raise ValueError(f"shader literals no program uses: {sorted(shaders - s.used)}")
    return out


def cpu_defs(data, float_linear=True, trees=True):
    """The page's #define values (template_b.html's `defs`), from the registered world; `trees`: with mesh trees, as the
    page opens (False: with ?trees=raymarched)."""
    s = Source()
    meta, extras = data["meta"], data["meta"]["extras"]
    v2 = lambda a: f"vec2({fl(a[0])},{fl(a[1])})"
    poi = lambda name: next(p for p in extras["poi"] if p["name"] == name)["p"]
    brg, towers = meta["pitch"]["brg"] * math.pi / 180, meta["towers"]
    tree_n = s.number("TREE_N")
    defs = {
        "LAKE": fl(meta["lake"]), "PITCH_C": v2(meta["pitch"]["c"]), "PITCH_DIR": v2([math.sin(brg), math.cos(brg)]),
        "PITCH_FIELD": v2(meta["pitch"]["field"]), "FPATH_N": str(len(meta["forest_path"])),
        "FPATH": ",".join(v2(p) for p in meta["forest_path"]),
        "FPATH_LO": v2([min(c) for c in zip(*meta["forest_path"])]), "FPATH_HI": v2([max(c) for c in zip(*meta["forest_path"])]),
        "STATION": v2(poi("Hogsmeade station")), "GRAWP": v2(poi("Grawp's clearing")), "NTW": str(len(towers)),
        "CAS_CLS": f"vec2[6]({','.join(v2(c) for c in meta['castle']['cls'])})", "TREE_N": js_number(tree_n),
        "TREE_G0": fl(tree_n / 2),
    }
    defs.update(re.findall(r'\b([A-Z_]+): "([^"]*)"', s.one(r"TREE_G0: fl\(TREE_N / 2\),(.*?)\n  \};", "the fixed defs")))
    grids = s.one(r"const CG = \[(.*?)\];", "the cone grids")
    for key, grid in zip(("CG_FINE", "CG_MID", "CG_FAR"), re.findall(r"\{([^}]*)\}", grids)):
        g = dict((k, float(v)) for k, v in re.findall(r"(\w): (-?\d+)", grid))
        defs[key] = f"vec4({fl(g['c'])},{fl(g['o'])},{fl(g['s'])},{fl(g['n'])})"
    if not float_linear:
        defs["MANUAL_BILERP"] = "1"
    if trees:
        defs["MESH_TREES"] = "1"
    return defs
