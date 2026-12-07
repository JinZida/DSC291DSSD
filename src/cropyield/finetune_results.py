"""Select a fine-tuning run and check that pieces 14, 15 and 22 describe that same run."""
import hashlib
import json
import os
from pathlib import Path

from cropyield import data

RECEIPT = "finetune_source.json"
INPUTS = ("predictions.parquet", "inner_predictions.parquet", "curves.parquet", "choices.csv", "paired.csv",
          "chosen.csv", "curves_summary.csv", "best_per_setting.csv")


def run_directory(results_dir, required_files=()):
    """Use the Presto fit made on the all-year spatial folds. The former GPU archive has different folds."""
    if os.environ.get("CROPYIELD_FINETUNE_SOURCE", "current") != "current":
        raise ValueError("The active analysis requires the current piece-13 run on Zida's spatial folds.")
    selected = Path(results_dir) / "13_finetune"
    if not selected.is_dir():
        raise FileNotFoundError(f"Missing fine-tuning run {selected}. Run piece 13 on the all-year spatial folds.")
    for name in required_files:
        if not (selected / name).is_file():
            raise FileNotFoundError(f"Missing {selected / name}. Complete piece 13 on the all-year spatial folds.")
    return selected


def write_receipt(directory, source=None):
    """Mark outputs as being written, or publish their source after all required files have been written."""
    destination = Path(directory) / RECEIPT
    temporary = destination.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(source or {"status": "incomplete"}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def current_source(directory):
    """Hash the files produced by piece 13 that later model and paper stages read."""
    checksums = {}
    for name in INPUTS:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Complete piece 13 on the all-year spatial folds.")
        with path.open("rb") as file:
            checksums[name] = hashlib.file_digest(file, "sha256").hexdigest()
    return {"source": directory.name, "fold_protocol": data.FOLD_PROTOCOL, "fold_sha256": data.FOLD_SHA256,
            "sha256": hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()}


def source_of(run):
    """The completed run receipt identifies the active fold manifest even on a summary-only checkout."""
    receipt = run / RECEIPT
    if run.name != "13_finetune" or not receipt.is_file():
        raise ValueError(f"Missing a current all-year spatial fold receipt in {run}. Complete piece 13.")
    source = json.loads(receipt.read_text(encoding="utf-8"))
    if (source.get("source") != run.name or not source.get("sha256")
            or source.get("fold_protocol") != data.FOLD_PROTOCOL or source.get("fold_sha256") != data.FOLD_SHA256):
        raise ValueError(f"Incomplete fine-tuning run or different spatial folds in {run}. Complete piece 13.")
    return source


def finish_derived(directory, run, source):
    """Detect a replacement of the selected run during a fit before publishing the derived results."""
    if source_of(run) != source:
        raise ValueError(f"The fine-tuning run changed while {directory} was being built. Repeat that stage.")
    write_receipt(directory, source)


def require_same_run(run, *derived_dirs):
    """Reject a chart or score combining fine-tuning runs, including interrupted output builds."""
    expected = source_of(run)
    stale = []
    for directory in map(Path, derived_dirs):
        receipt = directory / RECEIPT
        actual = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else None
        if actual != expected:
            stale.append(directory.name.split("_", 1)[0])
    if stale:
        raise ValueError(f"Results do not match the selected fine-tuning run {run}. Regenerate with "
                         f"'python run_all.py {' '.join(stale)}' before using these outputs.")
