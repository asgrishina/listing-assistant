"""Retrain, and keep the new models only if they are not worse.

Run once: python -m listing_assistant.retrain
Run all steps again, also if nothing changed: python -m listing_assistant.retrain --force
Run every Monday at 03:00 UTC: python -m listing_assistant.retrain --serve
The schedule needs a Prefect server, see the README.
"""

import json
import subprocess
import sys

from prefect import flow, get_run_logger, task

VERSIONED = ["dvc.lock", "reports"]
# For each metrics file: the values that must not become worse, and the loss that can be chance.
# This loss is two standard errors of the value on the test data, rounded up to 0.005.
GATE = {
    "reports/image_metrics.json": {
        ("models", "finetuned", "test_macro_f1"): 0.015,
        ("limit_chosen", "accuracy"): 0.005,
        ("limit_chosen", "coverage"): 0.01,
        ("limit_chosen", "unknown_products_rejected"): 0.025,
    },
    "reports/text_metrics.json": {("models", "transformer", "saved"): 0.005},
}


def run(*command: str) -> str:
    return subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE).stdout


def find_losses(old: dict, new: dict, limits: dict[tuple, float]) -> list[str]:
    losses = []
    for key, limit in limits.items():
        before, after = old, new
        for part in key:
            before, after = before[part], after[part]
        if after < before - limit:
            losses.append(f"{'.'.join(key)}: {before} -> {after}")
    return losses


@task
def check_clean() -> None:
    """The flow can restore these files later, so changes that are not committed would be lost."""
    if run("git", "status", "--porcelain", *VERSIONED):
        raise RuntimeError(
            f"{VERSIONED} have changes. Commit them, or go back to the last version: "
            "git restore dvc.lock reports && dvc checkout --force"
        )


@task
def run_pipeline(force: bool) -> None:
    """Run the steps that are out of date, or with `force` all steps after the download."""
    options = ["--force", "--downstream", "images"] if force else []
    subprocess.run(["dvc", "repro", *options], check=True)


@task
def compare_with_committed_version() -> list[str]:
    losses = []
    for path, limits in GATE.items():
        old = json.loads(run("git", "show", f"HEAD:{path}"))
        with open(path) as file:
            losses += find_losses(old, json.load(file), limits)
    return losses


@task
def restore_committed_version() -> None:
    run("git", "restore", *VERSIONED)
    run("dvc", "checkout", "--force")


@flow
def retrain(force: bool = False) -> bool:
    """Return True if the new models are accepted."""
    logger = get_run_logger()
    check_clean()
    try:
        run_pipeline(force)
    except Exception:
        restore_committed_version()  # a failed step can leave incomplete models
        raise
    losses = compare_with_committed_version()
    if losses:
        restore_committed_version()
        logger.warning("Rejected, the old models are active again: %s", losses)
        return False
    logger.info("Accepted. Commit dvc.lock and reports to keep this version.")
    return True


if __name__ == "__main__":
    if "--serve" in sys.argv:
        # Two runs at the same time would overwrite the files of each other.
        retrain.serve(name="weekly", cron="0 3 * * 1", limit=1)
    else:
        retrain(force="--force" in sys.argv)
