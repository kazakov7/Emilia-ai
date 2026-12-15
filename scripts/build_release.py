"""Package the frozen tutor for a clean Kaggle chat session."""
import argparse
import hashlib
import json
from pathlib import Path

import nbformat

from build_notebook import build
from progress import ROOT, WORK, digest


INSTALL = """if MODE == 'chat':
    import subprocess
    config_path = ROOT / 'candidate_manifest.json'
    manifest = json.loads(config_path.read_text(encoding='utf-8'))
    assert hashlib.sha256(config_path.read_bytes()).hexdigest() == BUNDLE['candidate_manifest.json']['sha256']
    for name, expected in manifest['product_files'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *manifest['packages']],
                   check=True, timeout=480)
    import torch
    assert torch.cuda.is_available(), 'Kaggle sessiyasida GPU yoqing.'
    torch.manual_seed(manifest['seed'])
    original_files = manifest.get('original_adapter_files', {})
    if original_files:
        original = Path(manifest['model_spec']['adapter'])
        for name, expected in original_files.items():
            with (original / name).open('rb') as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected, name
"""

CHECK = """if MODE == 'chat' and os.environ.get('EMILIA_CHECK_RELEASE', '1') == '1':
    prompts = (
        ('grammar', '친구를 만나러 가요 gapini tushuntir'),
        ('translation', 'Men hozir darsdaman. Koreyschaga o‘gir.'),
        ('correction', '저는 빵를 사요. Tekshir.'),
    )
    samples = [{'task': task, 'answer': emilia(question, history=[])} for task, question in prompts]
    context = [
        {'role': 'user', 'content': '내일 시장에 가요.'},
        {'role': 'assistant', 'content': 'Ertaga bozorga boraman.'},
    ]
    samples.append({'task': 'follow_up', 'answer': emilia('Nega bu yerda -에 ishlatilgan?', history=context)})
    assert all(sample['answer'].strip() for sample in samples)
    for sample in samples:
        print(sample['answer'])
    if KAGGLE:
        report = {'candidate_bundle_sha256': BUNDLE['candidate_manifest.json']['sha256'],
                  'samples': samples, 'environment': config['environment']}
        (ROOT.parent / 'release-check.json').write_text(json.dumps(report, ensure_ascii=False),
                                                       encoding='utf-8')
"""


def build_release(candidate_path, output):
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    for name, expected in candidate["product_files"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen product file changed: {name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    build("chat", tuple(candidate["product_files"]), output, {"candidate_manifest.json": candidate})
    notebook = nbformat.read(output, as_version=4)
    notebook.cells[1].source = (
        "## Ishga tushirish\n\nKaggle’da GPU yoqing va Run All ni bosing. "
        "Muzlatilgan konfiguratsiyada ko‘rsatilgan manbalarni biriktiring. "
        "Savol berish uchun `emilia(savol, history=[])` funksiyasini chaqiring."
    )
    notebook.cells.insert(5, nbformat.v4.new_code_cell(INSTALL, id="emilia-pinned-packages"))
    notebook.cells.append(nbformat.v4.new_code_cell(CHECK, id="emilia-release-check"))
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
    nbformat.validate(notebook)
    nbformat.write(notebook, output)
    return {"notebook_sha256": digest(output), "candidate_bundle_sha256": hashlib.sha256(
        json.dumps(candidate, ensure_ascii=False).encode()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    state = json.loads((WORK / "state.json").read_text())
    frozen = state.get("release_candidate") or state["frozen_candidate"]
    path = ROOT / frozen["path"]
    if digest(path) != frozen["sha256"]:
        raise ValueError("Frozen release candidate changed")
    print(json.dumps(build_release(path, args.output)))
