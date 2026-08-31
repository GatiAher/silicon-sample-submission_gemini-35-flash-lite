"""Re-ask the calls a run left unanswered, and merge what comes back.

`triage_replies` writes one file per model naming the calls that came back short
without the model refusing them -- a dropped item, an invented label, a number
written in words. This submits exactly those calls again, nothing else:

    python -m silicon_sample_submission.triage_replies
    python -m silicon_sample_submission.run_retry_batch --client anthropic --dry-run
    python -m silicon_sample_submission.run_retry_batch --client anthropic

The prompts are the ones the run sent, read back out of the triage file, so a
retry re-asks the same question rather than a rebuilt approximation of it. Its
batch files are named for the pass that wrote them --

    data/raw/BATCH_REQUEST_RETRY_<batch>_<client>_<model>.jsonl
    data/raw/BATCH_RESPONSE_RETRY_<batch>_<client>_<model>.jsonl

-- so they sit beside the run's own files instead of overwriting them, and the
batch name carries a digest of the exact set of calls, so re-running this
command resumes the same retry rather than paying for a second one.

Answers merge into answers.csv on the usual row key, and the retry's reply
replaces the whole question set it re-asked -- every item of it, not only the
one that came back blank. One respondent's answers to one question set come from
one call, so keeping the original's answers around the recovered item would make
a set no model ever gave. The cost of that is real and worth knowing: a retry
can lose an item the run had, if the second reply names it differently. `make
triage` will show it as skipped again.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import uuid

from dotenv import load_dotenv
import pandas as pd

from silicon_sample_submission.config import INTERIM_DATA_DIR, PROJ_ROOT
from silicon_sample_submission.llm_batch import check_model_capable_of_batch
from silicon_sample_submission.run_batch_pipeline import (
    ANSWERS_TABLE,
    CLIENT_SHORTCODES,
    collect_answers,
    submit,
    upsert_interim,
)

load_dotenv(dotenv_path=PROJ_ROOT / ".env")

PASS_NAME = "retry"


def retry_files(client: str | None, in_dir: Path) -> list[Path]:
    pattern = f"prompts_retry_{client}_*.csv" if client else "prompts_retry_*.csv"
    return sorted(in_dir.glob(pattern))


def display_batch_name(keys: list[str]) -> str:
    """A batch name naming the exact set of calls being re-asked.

    The digest is what makes the resume check in `submit` correct across retry
    passes: the same set of calls resolves to the same response file and is not
    paid for twice, and a later pass over what is still missing is a different
    set, so it gets a file of its own rather than being mistaken for this one.
    """
    digest = hashlib.sha256(",".join(sorted(keys)).encode()).hexdigest()[:8]
    return f"sim_n{len(keys)}-{digest}"


def run_retry(
    retry_path: Path,
    client_name: str,
    model_name: str,
    poll_interval: int,
    dry_run: bool,
    thinking: str,
) -> None:
    run_id = str(uuid.uuid4())
    rows = pd.read_csv(retry_path)

    print(f"\n{'=' * 60}")
    print(f"Run ID: {run_id}")
    print(f"Client: {client_name}, Model: {model_name}, Thinking: {thinking}")
    print(f"Re-asking {len(rows)} call(s) from {retry_path.name}")
    if dry_run:
        print("Mode: DRY RUN (validate and write batch files, no API submission)")
    print(f"{'=' * 60}\n")

    print(rows.groupby(["condition_slug", "block_id"]).size().to_string(), end="\n\n")

    display_name = display_batch_name(list(rows["key"]))
    response_file = submit(
        df=rows[["key", "system_prompt", "user_prompt"]],
        display_name=display_name,
        client_name=client_name,
        model_name=model_name,
        poll_interval=poll_interval,
        dry_run=dry_run,
        run_id=run_id,
        thinking=thinking,
        pass_name=PASS_NAME,
    )

    if response_file is None:  # dry run
        print(f"\n{'=' * 60}\nDRY RUN complete.\n{'=' * 60}\n")
        return

    answers = collect_answers(response_file, client_name, rows)
    answers_path = upsert_interim(ANSWERS_TABLE, answers)
    print(f"Merged {len(answers)} item answers -> {answers_path}")
    print("\nRe-run `triage_replies` to see what is still missing.")
    print(f"\n{'=' * 60}\nRetry complete.\n{'=' * 60}\n")


############################################
# CLI
############################################


def resolve_model(rows: pd.DataFrame, retry_path: Path) -> str:
    """The model that answered these calls, as the triage file recorded it.

    Read from the file rather than from its name because the name carries the
    filename form of the model, which has had its dots stripped and cannot be
    sent back to a provider.
    """
    models = sorted(set(rows["model"].dropna())) if "model" in rows.columns else []
    if len(models) != 1:
        print(
            f"Error: {retry_path.name} names {len(models)} model(s) ({models}); "
            f"pass --model to say which one to re-ask."
        )
        sys.exit(1)
    return models[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--client",
        choices=list(CLIENT_SHORTCODES),
        default=None,
        help="Only re-ask this client's triage file. Default: every one found",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the model recorded in the triage file",
    )
    parser.add_argument(
        "--in-dir",
        type=Path,
        default=INTERIM_DATA_DIR,
        help=f"Where the triage files are (default: {INTERIM_DATA_DIR})",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=60,
        help="Batch polling interval in seconds (default: 60)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate rows and write batch files without submitting to the API",
    )
    parser.add_argument(
        "--thinking",
        choices=["low", "high"],
        default="low",
        help="Model thinking/reasoning effort (default: low)",
    )
    args = parser.parse_args()

    paths = retry_files(args.client, args.in_dir)
    if not paths:
        print(
            f"No prompts_retry_*.csv in {args.in_dir}. Build them first:\n"
            f"       python -m silicon_sample_submission.triage_replies"
        )
        sys.exit(1)

    for retry_path in paths:
        rows = pd.read_csv(retry_path)
        if rows.empty:
            print(f"{retry_path.name}: nothing to re-ask.")
            continue

        client_name = retry_path.stem.split("_")[2]
        model_name = args.model or resolve_model(rows, retry_path)

        if not check_model_capable_of_batch(client_name, model_name):
            print(f"Error: model '{model_name}' is not available for client '{client_name}'")
            sys.exit(1)

        run_retry(
            retry_path=retry_path,
            client_name=client_name,
            model_name=model_name,
            poll_interval=args.poll_interval,
            dry_run=args.dry_run,
            thinking=args.thinking,
        )


if __name__ == "__main__":
    main()
