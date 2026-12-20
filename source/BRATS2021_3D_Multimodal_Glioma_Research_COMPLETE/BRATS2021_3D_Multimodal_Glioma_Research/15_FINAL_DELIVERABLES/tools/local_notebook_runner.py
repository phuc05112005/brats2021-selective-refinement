"""LOCAL TEST HARNESS ONLY - executes the code cells of a notebook in-process so that the notebook code can be smoke-tested without Kaggle.
It may monkeypatch split verification and shrink hyper-parameters: results produced this way are NOT research results.
Usage (python): run_notebook(path, env={...}, replace={old: new}, prelude="python code")"""
import io, json, os, sys, time, traceback, contextlib
from pathlib import Path
import nbformat


def run_notebook(path, env=None, replace=None, prelude="", stop_on_error=True, quiet=False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "10_SHARED_SOURCE"))   # harness convenience (Kaggle uses the attached dataset)
    env = env or {}; replace = replace or {}
    for k, v in env.items():
        os.environ[k] = str(v)
    nb = nbformat.read(str(path), as_version=4); ns = {"__name__": "__main__", "display": print}
    exec(compile("import matplotlib; matplotlib.use('Agg')\n" + prelude, "prelude", "exec"), ns)
    log, ok = [], True
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code":
            continue
        src = "\n".join(l for l in c.source.splitlines() if not l.lstrip().startswith(("!", "%")))
        for a, b in replace.items():
            src = src.replace(a, b)
        buf = io.StringIO(); t = time.time()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"{Path(path).stem}[cell {i}]", "exec"), ns)
            log.append((i, "ok", time.time() - t, buf.getvalue()))
        except BaseException:
            log.append((i, "ERROR", time.time() - t, buf.getvalue() + "\n" + traceback.format_exc()[-2500:])); ok = False
            if stop_on_error:
                break
    if not quiet:
        for i, st, dt, out in log:
            print(f"--- cell {i}: {st} ({dt:.1f}s)"); print(out[-1800:])
    return ok, ns, log
