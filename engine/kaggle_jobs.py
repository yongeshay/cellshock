"""Run GPU work on Kaggle's free tier: push a notebook, check on it later, download its outputs.
Needs KAGGLE_USERNAME and a token (KAGGLE_API_TOKEN env var, or ~/.kaggle/access_token)."""
import json, os, re, subprocess, tempfile

USER = os.environ.get("KAGGLE_USERNAME", "shaygill")


def _setup():
    tok = os.environ.get("KAGGLE_API_TOKEN")
    p = os.path.expanduser("~/.kaggle/access_token")
    if tok and not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(tok.strip()); os.chmod(p, 0o600)


def _kaggle(*args, timeout=600):
    _setup()
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()


def push(slug, cells, gpu=True):
    """cells: list of code strings. Returns the kernel id."""
    kid = f"{USER}/{slug}"
    d = tempfile.mkdtemp()
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c} for c in cells],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    json.dump(nb, open(f"{d}/job.ipynb", "w"))
    json.dump({"id": kid, "title": slug, "code_file": "job.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
               "enable_gpu": gpu, "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": []},
              open(f"{d}/kernel-metadata.json", "w"))
    out = _kaggle("kernels", "push", "-p", d)
    if "successfully" not in out.lower():
        raise SystemExit(f"Kaggle push failed: {out}")
    return kid


def status(kid):
    """Returns one of: queued, running, complete, error, unknown (plus the raw text)."""
    out = _kaggle("kernels", "status", kid, timeout=120)
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out)
    s = (m.group(1).lower() if m else "unknown")
    return {"queued": "queued", "running": "running", "complete": "complete", "error": "error", "cancelacknowledged": "error"}.get(s, "unknown"), out


def download(kid, dest, pattern):
    os.makedirs(dest, exist_ok=True)
    out = _kaggle("kernels", "output", kid, "-p", dest, "--file-pattern", pattern, timeout=900)
    if "rate limit" in out.lower() or "429" in out:
        return False
    return True
