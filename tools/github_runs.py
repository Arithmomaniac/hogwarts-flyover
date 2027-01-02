"""The report of a suite's run on GitHub's machines, for a run here to take up (tools.testrun --github).

The workflow that runs the processor suites there uploads each run's testrun report, whatever its verdict, as an artifact
named for the suite and the first 16 characters of its input key, such as assets+140m-cpu-161b6655eeb6ab10. Artifacts are
deleted after 90 days."""
import io
import json
import subprocess
from urllib.parse import quote
import zipfile

from tools.paths import ROOT


def api(path):
    """What GitHub answers for `path` of this repository's API; OSError when it can't be asked or refuses."""
    run = subprocess.run(["gh", "api", f"repos/{{owner}}/{{repo}}/{path}"], cwd=ROOT, capture_output=True, timeout=120)
    if run.returncode:
        raise OSError(run.stderr.decode("utf-8", "replace").strip() or f"gh ended with status {run.returncode}")
    return run.stdout


def report(stem, key):
    """(report, address of its run) of the newest run under `key`, or None. `stem` names the suite, its shift and "cpu"."""
    found = json.loads(api(f"actions/artifacts?per_page=100&name={quote(f'{stem}-{key[:16]}', safe='')}"))["artifacts"]
    for artifact in sorted(found, key=lambda a: a["created_at"], reverse=True):
        run = artifact["workflow_run"]
        if artifact["expired"] or run["head_repository_id"] != run["repository_id"]:    # anyone's fork can upload any name
            continue
        with zipfile.ZipFile(io.BytesIO(api(f"actions/artifacts/{artifact['id']}/zip"))) as z:
            name, = z.namelist()
            held = json.loads(z.read(name))
        if held["key"] == key:
            repository = artifact["url"].split("/actions/")[0].replace("//api.github.com/repos/", "//github.com/")
            return held, f"{repository}/actions/runs/{run['id']}"
    return None
