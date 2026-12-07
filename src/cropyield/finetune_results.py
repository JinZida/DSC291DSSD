"""Select a fine-tuning run and check that pieces 14, 15 and 22 describe that same run."""
import hashlib
import json
import os
from pathlib import Path

RECEIPT = "finetune_source.json"
INPUTS = ("predictions.parquet", "inner_predictions.parquet", "curves.parquet", "choices.csv", "paired.csv",
          "chosen.csv", "curves_summary.csv", "best_per_setting.csv")


def run_directory(results_dir, required_files=()):
    """Use locally produced piece-13 outputs when present, otherwise use the published GPU run.

    CROPYIELD_FINETUNE_SOURCE may explicitly select 'current' or 'archive'. Each caller lists
    the files it needs so charts can also be built from the checked-in summaries alone.
    """
    results_dir = Path(results_dir)
    current = results_dir / "13_finetune"
    archive = results_dir / "13_finetune_gpu_run"
    choice = os.environ.get("CROPYIELD_FINETUNE_SOURCE")
    if choice is None:
        selected = current if current.is_dir() else archive
    elif choice in ("current", "archive"):
        selected = current if choice == "current" else archive
    else:
        raise ValueError("CROPYIELD_FINETUNE_SOURCE must be 'current' or 'archive'")
    if not selected.is_dir():
        raise FileNotFoundError(f"Missing selected fine-tuning run {selected}. Run piece 13 or supply the archived run.")
    for name in required_files:
        if not (selected / name).is_file():
            raise FileNotFoundError(f"Missing {selected / name}. Supply the inputs from the same fine-tuning run "
                                    "or select a complete run with CROPYIELD_FINETUNE_SOURCE.")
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
            raise FileNotFoundError(f"Missing {path}. Complete piece 13 or select the archived run.")
        with path.open("rb") as file:
            checksums[name] = hashlib.file_digest(file, "sha256").hexdigest()
    return {"source": directory.name, "sha256": hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()}


def source_of(run):
    """The published GPU manifest works on a paper-only checkout without the per-field predictions."""
    if run.name == "13_finetune_gpu_run":
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        return {"source": run.name, "sha256": manifest["made_from"]["predictions_sha256"]}
    receipt = run / RECEIPT
    if not receipt.exists():     # locally completed before piece 13 wrote receipts
        return current_source(run)
    source = json.loads(receipt.read_text(encoding="utf-8"))
    if source.get("source") != run.name or not source.get("sha256"):
        raise ValueError(f"Incomplete fine-tuning run in {run}. Complete piece 13 or select the archived run.")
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
