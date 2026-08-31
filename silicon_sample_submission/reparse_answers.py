"""Rebuild answers.csv from the batch responses already on disk.

The responses are downloaded once and kept; parsing them is free and
deterministic. So anything that changes what a reply means -- a parser fix, a
new recovery case, a row key that gained a column -- can be applied to every
run that has already happened without re-submitting a batch.

    python -m silicon_sample_submission.reparse_answers            # every response file
    python -m silicon_sample_submission.reparse_answers --client anthropic
    python -m silicon_sample_submission.reparse_answers --fresh    # ignore the existing table

Rows are upserted on the same key the pipeline uses, so re-parsing a run that is
already in the table replaces its rows rather than duplicating them.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

from silicon_sample_submission.config import INTERIM_DATA_DIR, RAW_DATA_DIR
from silicon_sample_submission.llm_batch import response_files_by_pass
from silicon_sample_submission.run_batch_pipeline import (
    ANSWERS_TABLE,
    CLIENT_SHORTCODES,
    collect_answers,
    interim_path,
    upsert_interim,
)

# The prompt columns are the bulk of prompts.csv and are not needed here; only
# the demographic context that travels with an answer is.
CONTEXT_COLUMNS = [
    "key",
    "race_code",
    "race",
    "party_code",
    "party",
    "education_code",
    "education",
    "condition_title",
    "condition_tag",
]


def response_files(client: str | None) -> list[tuple[str, str, Path]]:
    """[(pass_name, client, path)] for every batch response JSONL in data/raw.

    Retry responses come last. A retry re-asks a question set the run left
    unanswered and replaces the whole set, so it has to be merged on top of the
    run it followed; parsed the other way round, the run's own reply would land
    back on top of the one that was paid for to supersede it.
    """
    found = []
    for pass_name, path in response_files_by_pass():
        for name in CLIENT_SHORTCODES:
            if f"_{name}_" in path.stem and (client is None or client == name):
                found.append((pass_name, name, path))
                break
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--client", choices=list(CLIENT_SHORTCODES), default=None)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="start from an empty table instead of merging into the existing one",
    )
    parser.add_argument("--dry-run", action="store_true", help="parse but write nothing")
    args = parser.parse_args()

    prompts_path = INTERIM_DATA_DIR / "prompts.csv"
    if not prompts_path.exists():
        print(f"Error: {prompts_path} not found. Build it with `make prompts`.")
        sys.exit(1)

    files = response_files(args.client)
    if not files:
        print(f"No batch responses in {RAW_DATA_DIR}. Nothing to re-parse.")
        sys.exit(1)

    rows = pd.read_csv(prompts_path, usecols=CONTEXT_COLUMNS)
    print(f"Read {len(rows):,} prompt rows for context\n")

    answers_path = interim_path(ANSWERS_TABLE[0])
    if args.fresh and answers_path.exists() and not args.dry_run:
        answers_path.unlink()
        print(f"Removed {answers_path}\n")

    for _, client, path in files:
        print(f"{client:10s} {path.name}")
        answers = collect_answers(path, client, rows)
        print(f"           {len(answers):,} item answers")
        if not args.dry_run:
            upsert_interim(ANSWERS_TABLE, answers)

    if args.dry_run:
        print("\nDry run -- nothing written.")
        return

    table = pd.read_csv(answers_path, low_memory=False)
    print(f"\n{len(table):,} item answers -> {answers_path}")
    print(
        table.groupby("client")
        .agg(
            answers=("value", "size"),
            cells=("cell_id", "nunique"),
            blank=("value", lambda s: int(s.isna().sum())),
        )
        .to_string()
    )


if __name__ == "__main__":
    main()
