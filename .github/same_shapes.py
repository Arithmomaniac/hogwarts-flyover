"""Temporary check: builds every family's part under each processor's OpenBLAS routines and prints their hashes.
    same_shapes.py ROOT GROUND OUT      from anywhere, with the locked packages' Python"""
import concurrent.futures, hashlib, json, os, platform, subprocess, sys, time, winreg
from pathlib import Path
from numpy._core._multiarray_umath import __cpu_features__ as cpu

root, ground, out = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve()
out.mkdir(parents=True, exist_ok=True)
with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
    processor = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
print(processor, "| AVX512:", bool(cpu["AVX512F"]), "| Windows", platform.version(), "| Python", platform.python_version(), flush=True)
WIDE = "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR"
SETTINGS = {"as it is": {}, "Haswell": {"OPENBLAS_CORETYPE": "Haswell"}, "Zen": {"OPENBLAS_CORETYPE": "Zen"}, "Nehalem": {"OPENBLAS_CORETYPE": "Nehalem"},
            "SkylakeX": {"OPENBLAS_CORETYPE": "SkylakeX"}, "Cooperlake": {"OPENBLAS_CORETYPE": "Cooperlake"},
            "NumPy plain": {"NPY_DISABLE_CPU_FEATURES": " ".join(f for f in (WIDE + " AVX2 FMA3").split() if cpu.get(f))}}
if not cpu["AVX512F"]:
    for name in ("SkylakeX", "Cooperlake"):
        print(f"{name}: not run, this processor has no AVX-512")
        del SETTINGS[name]
CORE = """
import ctypes, glob, os, numpy
g = ctypes.CDLL(glob.glob(os.path.join(os.path.dirname(os.path.dirname(numpy.__file__)), "numpy.libs", "*openblas*.dll"))[0]).scipy_openblas_get_corename64_
g.restype = ctypes.c_char_p; print(g().decode())"""
environ = lambda name: {**os.environ, "PYTHONUTF8": "1", "OPENBLAS_NUM_THREADS": "1", **SETTINGS[name]}
for name in SETTINGS:
    core = subprocess.run([sys.executable, "-c", CORE], capture_output=True, text=True, check=True, env=environ(name)).stdout.strip()
    print(f"{name}: OpenBLAS uses {core}", flush=True)
families = json.loads((root / "src/mesh_scene.json").read_text(encoding="utf-8"))["families"]

def build(job):
    family, name = job
    part = out / f"{family}-{name.replace(' ', '_')}.json"
    cmd = ["-m", "tools.shifted_part", family, ground, part] if float(ground) else ["src/build_meshes.py", "--family", family, "--part", part]
    began = time.time()
    r = subprocess.run([sys.executable, "-X", "utf8", *map(str, cmd)], cwd=root, capture_output=True, text=True, encoding="utf-8", env=environ(name))
    if r.returncode:
        return family, name, f"FAILED: {r.stderr[-600:]}", time.time() - began
    return family, name, hashlib.sha256(part.read_bytes()).hexdigest()[:12], time.time() - began

jobs = [(f, n) for f in sorted(families, key=["village", "castle"].__contains__, reverse=True) for n in SETTINGS]
hashes = {}
with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
    for family, name, got, took in pool.map(build, jobs):
        hashes.setdefault(family, {})[name] = got
        print(f"{family:12} {name:12} {got}  {took:.0f} s", flush=True)
bad = 0
for family, by in hashes.items():
    kinds = sorted(set(by.values()))
    bad += len(kinds) > 1 or kinds[0].startswith("FAILED")
    print(f"{family:12} {'SAME under all ' + str(len(by)) if len(kinds) == 1 else 'DIFFERS: ' + '; '.join(k + ' under ' + ', '.join(n for n in by if by[n] == k) for k in kinds)}")
    for name, got in by.items():                       # keep one file of each kind, to compare the shapes
        if name != next(n for n in by if by[n] == got):
            (out / f"{family}-{name.replace(' ', '_')}.json").unlink(missing_ok=True)
(out / "hashes.json").write_text(json.dumps({"processor": processor, "ground": ground, "hashes": hashes}, indent=1))
sys.exit(bool(bad) and os.environ.get("MUST_AGREE") == "1")
