"""Run every recipe and write its notebook, with the real output inlined.

    python cookbook/build_notebooks.py

Run this after changing a recipe. The ``.py`` files are the source of truth.
"""
import ast
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

COOKBOOK = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(COOKBOOK)


def split_docstring(source: str):
    """Return (module_docstring, body_without_docstring)."""
    mod = ast.parse(source)
    doc = ast.get_docstring(mod, clean=False)
    if doc is None:
        return "", source
    # Remove the leading docstring node from the source text.
    first = mod.body[0]
    end = first.end_lineno  # 1-indexed, inclusive
    lines = source.splitlines()
    body = "\n".join(lines[end:]).lstrip("\n")
    return doc, body


def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(code, stdout_text):
    outputs = []
    if stdout_text:
        outputs.append({
            "output_type": "stream",
            "name": "stdout",
            "text": stdout_text.splitlines(keepends=True),
        })
    return {
        "cell_type": "code",
        "execution_count": 1 if stdout_text else None,
        "metadata": {},
        "outputs": outputs,
        "source": code.splitlines(keepends=True),
    }


def build(path):
    with open(path, encoding="utf-8") as fh:
        doc, body = split_docstring(fh.read())
    env = {**os.environ, "PYTHONPATH": ROOT}
    done = subprocess.run([sys.executable, path], cwd=ROOT, env=env, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"{path} failed:\n{done.stderr}")
    stem = os.path.splitext(os.path.basename(path))[0]
    first, _, rest = doc.strip().partition("\n")
    intro = (f"# {first}\n\n{rest.strip()}\n\n---\n\n"
             f"Run it as a script: `PYTHONPATH=. python cookbook/{stem}.py`")
    # Lets the notebook find the repository when it is opened from cookbook/.
    setup = "import os, sys\nif os.path.basename(os.getcwd()) == \"cookbook\":\n    os.chdir(\"..\")\nsys.path.insert(0, os.getcwd())"
    nb = {
        "cells": [{"id": "intro", **md_cell(intro)}, {"id": "setup", **code_cell(setup, "")},
                  {"id": "recipe", **code_cell(body, done.stdout.rstrip("\n") + "\n")}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    with open(os.path.join(COOKBOOK, stem + ".ipynb"), "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    return stem


if __name__ == "__main__":
    recipes = sorted(glob.glob(os.path.join(COOKBOOK, "[0-9][0-9]_*.py")))
    with ThreadPoolExecutor(4) as pool:
        for name in pool.map(build, recipes):
            print("wrote", name + ".ipynb")
