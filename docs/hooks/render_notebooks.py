"""MkDocs hook that executes documentation notebooks into Markdown pages and assets.

Source notebooks under ``docs/notebooks/`` stay unexecuted in Git. At build time,
each notebook is executed in an isolated Python subprocess (cached outside the
repository by notebook, hook, and ``okapi/`` source fingerprint). The hook removes
the raw source notebook from the built site and registers:

- the rendered Markdown page with fenced code blocks, captured stdout, and figures,
- each SVG figure referenced via cell metadata ``okapi_figures``,
- the executed ``.ipynb`` copy for download.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from mkdocs.config.defaults import MkDocsConfig
from mkdocs.structure.files import File, Files

log = logging.getLogger("mkdocs.hooks.render_notebooks")

NOTEBOOKS: tuple[tuple[str, str, str], ...] = (
    ("notebooks/getting-started.ipynb", "getting-started.md", "assets/notebooks/getting-started.ipynb"),
)

_CACHE_ROOT = Path(tempfile.gettempdir()) / "okapi-docs-notebook-cache"

_RUNNER_SCRIPT = r"""
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

nb_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
fig_dir = out_dir / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

nb = json.loads(nb_path.read_text(encoding="utf-8"))
namespace: dict = {}
results = []
exec_count = 0

for cell in nb.get("cells", []):
    if cell.get("cell_type") != "code":
        continue
    exec_count += 1
    source = "".join(cell.get("source", []))
    buf = io.StringIO()
    with redirect_stdout(buf):
        exec(compile(source, f"{nb_path.name}#cell-{exec_count}", "exec"), namespace)
    stdout = buf.getvalue()

    outputs = []
    if stdout:
        outputs.append(
            {
                "name": "stdout",
                "output_type": "stream",
                "text": stdout.splitlines(keepends=True),
            }
        )

    cell_figures = []
    for spec in cell.get("metadata", {}).get("okapi_figures", []):
        filename = spec["file"]
        src_svg = Path(filename)
        if not src_svg.is_file():
            raise FileNotFoundError(
                f"Cell {exec_count} declared figure {filename!r}, but it was not created in {Path.cwd()}"
            )
        svg_bytes = src_svg.read_bytes()
        (fig_dir / filename).write_bytes(svg_bytes)
        cell_figures.append(spec)
        outputs.append(
            {
                "data": {
                    "image/svg+xml": svg_bytes.decode("utf-8").splitlines(keepends=True),
                    "text/plain": [f"<Figure: {filename}>"],
                },
                "metadata": {},
                "output_type": "display_data",
            }
        )

    cell["execution_count"] = exec_count
    cell["outputs"] = outputs
    results.append(
        {
            "source": source,
            "stdout": stdout,
            "figures": cell_figures,
        }
    )

(out_dir / "executed.ipynb").write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
(out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
"""


def _compute_cache_key(nb_path: Path, repo_root: Path) -> str:
    hasher = hashlib.sha256()
    hasher.update(sys.executable.encode("utf-8"))
    hasher.update(Path(__file__).read_bytes())
    hasher.update(nb_path.read_bytes())

    pkg_root = repo_root / "okapi"
    if pkg_root.is_dir():
        for py_file in sorted(pkg_root.rglob("*.py")):
            stat = py_file.stat()
            rel = py_file.relative_to(repo_root).as_posix()
            hasher.update(f"{rel}:{stat.st_mtime_ns}:{stat.st_size}\n".encode("utf-8"))

    return hasher.hexdigest()[:20]


def _render_markdown(nb: dict[str, Any], code_results: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    code_iter = iter(code_results)

    for cell in nb.get("cells", []):
        cell_type = cell.get("cell_type")
        if cell_type == "markdown":
            text = "".join(cell.get("source", "")).rstrip("\n")
            if text:
                parts.append(text)
        elif cell_type == "code":
            res = next(code_iter)
            source = res["source"].rstrip("\n")
            parts.append(f"```python\n{source}\n```")

            stdout = res["stdout"].rstrip("\n")
            if stdout:
                escaped = html.escape(stdout, quote=False)
                # Keep blank lines from splitting raw HTML blocks in Python-Markdown.
                escaped = escaped.replace("\n\n", "\n&#10;\n")
                parts.append(
                    f'<div class="ok-output">\n'
                    f'  <div class="ok-output-label">Output</div>\n'
                    f"  <pre><code>{escaped}</code></pre>\n"
                    f"</div>"
                )

            for spec in res["figures"]:
                filename = spec["file"]
                alt = spec.get("alt", "")
                caption = spec.get("caption", "")
                css_class = spec.get("class", "ok-figure")
                parts.append(
                    f'<figure class="{html.escape(css_class, quote=True)}" markdown="span">\n'
                    f"  ![{alt}](assets/figures/{filename})\n"
                    f'  <figcaption markdown="span">{caption}</figcaption>\n'
                    f"</figure>"
                )

    return "\n\n".join(parts) + "\n"


def _execute_or_load_cache(nb_path: Path, repo_root: Path) -> tuple[str, bytes, dict[str, bytes]]:
    cache_key = _compute_cache_key(nb_path, repo_root)
    cache_dir = _CACHE_ROOT / cache_key
    manifest_path = cache_dir / "manifest.json"

    if not manifest_path.is_file():
        log.info("Executing notebook %s (cache miss: %s)", nb_path.name, cache_key)
        _CACHE_ROOT.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(tempfile.mkdtemp(prefix=f"{cache_key}-", dir=_CACHE_ROOT))
        try:
            with tempfile.TemporaryDirectory(prefix="okapi-nb-cwd-") as exec_cwd:
                env = os.environ.copy()
                env["OKAPI_LOG_LEVEL"] = "WARNING"
                env["MPLBACKEND"] = "Agg"
                existing_pp = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)

                proc = subprocess.run(
                    [sys.executable, "-c", _RUNNER_SCRIPT, str(nb_path), str(staging_dir)],
                    cwd=exec_cwd,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Failed to execute notebook {nb_path}:\n"
                        f"STDOUT:\n{proc.stdout}\n"
                        f"STDERR:\n{proc.stderr}"
                    )

            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            results = json.loads((staging_dir / "results.json").read_text(encoding="utf-8"))
            page_md = _render_markdown(nb, results)
            (staging_dir / "page.md").write_text(page_md, encoding="utf-8")

            figure_names = sorted(p.name for p in (staging_dir / "figures").glob("*.svg"))
            manifest_path_staging = staging_dir / "manifest.json"
            manifest_path_staging.write_text(json.dumps({"figures": figure_names}), encoding="utf-8")

            if cache_dir.exists():
                shutil.rmtree(cache_dir)
            staging_dir.rename(cache_dir)
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise
    else:
        log.info("Using cached notebook output for %s (%s)", nb_path.name, cache_key)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    page_md = (cache_dir / "page.md").read_text(encoding="utf-8")
    executed_ipynb = (cache_dir / "executed.ipynb").read_bytes()
    figures = {name: (cache_dir / "figures" / name).read_bytes() for name in manifest["figures"]}
    return page_md, executed_ipynb, figures


def on_files(files: Files, config: MkDocsConfig) -> Files:
    docs_dir = Path(config.docs_dir).resolve()
    repo_root = docs_dir.parent

    for src_uri, page_uri, download_uri in NOTEBOOKS:
        nb_path = docs_dir / src_uri
        if not nb_path.is_file():
            raise FileNotFoundError(f"Configured notebook does not exist: {nb_path}")

        raw_file = files.get_file_from_path(src_uri)
        if raw_file is not None:
            files.remove(raw_file)

        page_md, executed_ipynb, figures = _execute_or_load_cache(nb_path, repo_root)

        files.append(File.generated(config, page_uri, content=page_md))
        files.append(File.generated(config, download_uri, content=executed_ipynb))
        for fig_name, fig_bytes in figures.items():
            files.append(File.generated(config, f"assets/figures/{fig_name}", content=fig_bytes))

    return files
