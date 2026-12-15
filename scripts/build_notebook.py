"""Generate the single runnable notebook from the project source and explicit data."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
TITLE = "# EMILIA AI 2.0 — koreys tili o‘qituvchisi"
BASE_FILES = ("emilia/__init__.py", "emilia/runtime.py", "emilia/notebook.py")


def embedded_files(names):
    return {
        name: {"base64": base64.b64encode((ROOT / name).read_bytes()).decode(),
               "sha256": hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}
        for name in names
    }


def build(mode, files, output, extra_files=None):
    embedded = embedded_files(files)
    for name, value in (extra_files or {}).items():
        data = json.dumps(value, ensure_ascii=False).encode()
        embedded[name] = {"base64": base64.b64encode(data).decode(),
                          "sha256": hashlib.sha256(data).hexdigest()}
    bundle = json.dumps(embedded)
    storage = f"""import base64, hashlib, json, os, sys
from pathlib import Path

BUNDLE = json.loads({bundle!r})
KAGGLE = Path("/kaggle/working").is_dir()
COLAB = not KAGGLE and "COLAB_RELEASE_TAG" in os.environ and Path("/content").is_dir()
REMOTE = Path("/content/emilia/source") if COLAB else Path("/kaggle/working/emilia/source")
ROOT = REMOTE if COLAB or KAGGLE else Path.cwd()
for name, entry in BUNDLE.items():
    data = base64.b64decode(entry["base64"], validate=True)
    assert hashlib.sha256(data).hexdigest() == entry["sha256"], name
    path = ROOT / name
    if path.is_file() and path.read_bytes() == data:
        continue
    if ROOT != REMOTE:
        raise RuntimeError(f"Source changed: {{name}}. Rebuild the notebook.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
sys.path.insert(0, str(ROOT))
"""
    def heading(text):
        return nb.v4.new_markdown_cell(text)
    def code(text):
        return nb.v4.new_code_cell(text)
    notebook = nb.v4.new_notebook(cells=[
        heading(TITLE + "\n\nSozlamalar · saqlash · ma’lumot · model · baholash · qidiruv · javob · trening · eksport · suhbat"),
        heading("## Sozlamalar\n\nOddiy Run All xavfsiz tekshiruvni bajaradi. Ish rejimi EMILIA_MODE bilan tanlanadi."),
        code(f"import os\nMODE = os.environ.get('EMILIA_MODE', {mode!r})"),
        heading("## Saqlash va tiklash"),
        code(storage),
        heading("## Ma’lumot va muhit tekshiruvi"),
        code("from emilia.notebook import configure, run\nconfig = configure(ROOT, MODE)\nconfig['environment']"),
        heading("## Model\n\nModel faqat so‘rov yoki aniq baholash rejimi talab qilganda yuklanadi."),
        code("from emilia.runtime import Generator, ModelSpec"),
        heading("## Baholash"),
        code("result = run(config) if MODE in ('baseline', 'evaluate_dev', 'evaluate_final', 'methods', 'integration', 'compare', 'candidate', 'regression') else None"),
        heading("## Qidiruv va javob"),
        code("from importlib.util import find_spec\nif find_spec('emilia.tutor') is not None:\n    from emilia.tutor import emilia"),
        heading("## Shartli trening"),
        code("if MODE in ('train_smoke', 'train', 'resume'):\n    result = run(config)"),
        heading("## Eksport va tekshiruv"),
        code("if MODE in ('smoke', 'verify_release'):\n    result = run(config)\n    print(result)"),
        heading("## Suhbat\n\nMahsulot moduli tayyor bo‘lganda emilia funksiyasiga Koreys tili bo‘yicha savol berish mumkin."),
        code("if MODE == 'chat':\n    emilia = run(config)"),
    ], metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    for index, cell in enumerate(notebook.cells):
        cell.id = f"emilia-{index:02}"
        if cell.cell_type == "code":
            compile(cell.source, f"cell-{index}", "exec")
    nb.validate(notebook)
    nb.write(notebook, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="smoke")
    parser.add_argument("--output", type=Path, default=ROOT / "EMILIA_AI_2_0.ipynb")
    parser.add_argument("--include", action="append", default=[])
    args = parser.parse_args()
    product = ("emilia/tutor.py", "emilia/correction.py", "emilia/particles.py", "emilia/retrieval.py",
               "emilia/routing.py", "emilia/morphology.py", "emilia/baseline.py", "emilia/adapters.py",
               "data/verified_grammar.json")
    build(args.mode, (*BASE_FILES, *product, *args.include), args.output)
