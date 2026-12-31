"""Create a self-contained notebook snapshot from the current source tree."""
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, source):
    value = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def build():
    buffer = io.BytesIO()
    files = list((ROOT / "sentiment").glob("*.py")) + list((ROOT / "tests").glob("*.py"))
    files += list((ROOT / "scripts").glob("*.py"))
    files += [ROOT / name for name in ("requirements.txt", "requirements-train.txt", "requirements-dev.txt", "dashboard.py", "docs/benchmark.json")]
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT).as_posix())
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    cells = [
        cell("markdown", "# Sentiment Intelligence — GPU benchmark\nSelect a GPU runtime in Colab (Runtime → Change runtime type). GPU quotas and availability vary. This notebook contains a snapshot of the project, automatically downloads the pinned CC BY-NC-SA dataset, tests, trains and exports the models. No benchmark values are prefilled. Regenerate after source changes with `python scripts/build_notebook.py`."),
        cell("code", f"import base64, io, os, zipfile\nfrom pathlib import Path\nroot = Path('/content/sentiment-intelligence')\nroot.mkdir(exist_ok=True)\nwith zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as archive:\n    archive.extractall(root)\nos.chdir(root)\nprint(root)\n"),
        cell("code", "import subprocess, sys\ndef run(*args):\n    subprocess.run([sys.executable, *args], check=True)\nrun('-m', 'pip', 'install', '-r', 'requirements-dev.txt')\n"),
        cell("code", "import torch\nprint('PyTorch', torch.__version__, 'CUDA', torch.cuda.is_available())\nif not torch.cuda.is_available():\n    raise RuntimeError('Select a GPU runtime before full BERT training.')\nprint(torch.cuda.get_device_name(0))\nrun('scripts/download_dataset.py')\n"),
        cell("code", "run('-m', 'pytest', '-q')\n"),
        cell("code", "# Same real dataset and split for all candidates; validation selects champion.\nrun('-m', 'sentiment.train', '--data', 'data/Tweets.csv', '--dataset-kind', 'real', '--device', 'cuda', '--threads', '2', '--batch-size', '16', '--max-length', '96', '--lstm-epochs', '5', '--bert-epochs', '3', '--tune', '--tracking-uri', 'sqlite:///mlflow.db')\n"),
        cell("code", "run('-m', 'sentiment.export')\n"),
        cell("code", "import json, pandas as pd\nreport = json.loads(Path('artifacts/comparison.json').read_text())\nassert report['complete'] and report['split']['dataset_kind'] == 'real'\nprint('Validation-selected champion:', report['champion'])\nmetrics = pd.DataFrame({name: {key: model['test'][key] for key in ['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1']} for name, model in report['models'].items()}).T\ndisplay(metrics)\n"),
        cell("code", "# Transfer trusted trained artifacts to the local project. Raw tweets are excluded.\nimport shutil\nfrom google.colab import files\narchive = shutil.make_archive('/content/sentiment-artifacts', 'zip', root_dir='.', base_dir='artifacts')\nfiles.download(archive)\n"),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    path = ROOT / "notebooks" / "train_colab.ipynb"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    build()
