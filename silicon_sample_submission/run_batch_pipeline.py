"""Drive the one-stage silicon-respondent simulation over provider batch APIs.

One call per demographic cell x replicate x condition x question set. Each call
is self-contained: who the person is, the survey text they read, and the
questions they answer (see PIPELINE.md).

Two tables are written to data/interim/:

    prompts.csv   every built row -- demographics, condition, question set, and
                  the exact system and user prompt that was sent
    answers.csv   one row per scored item -- the parsed responses, and for a
                  blank value the reply that could not be read

Both accumulate across invocations, so a run split by --intervention-ids builds
up the same tables a single run would.

Run `python -m silicon_sample_submission.run_batch_pipeline --help` for usage,
or see run.txt for the full sequence.
"""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys
import uuid

from dotenv import load_dotenv
import pandas as pd

from silicon_sample_submission.config import (
    INTERIM_DATA_DIR,
    PROJ_ROOT,
    STARTER_DATA_DIR,
)
from silicon_sample_submission.llm_batch import (
    check_model_capable_of_batch,
    create_batch_files,
    download_results,
    extract_output,
    log_batch_event,
    poll_waiting_batch_completion,
    request_file_path,
    response_file_path,
    run_batch_request_pipeline,
)
from silicon_sample_submission.parser import parse_reply
from silicon_sample_submission.prompts.simulation_prompts import (
    BLOCKS_BY_ID,
    EDUCATION_DESCRIPTIONS,
    OUTCOME_BLOCKS,
    answer_labels,
    build_system_prompt,
    build_user_prompt,
    cell_demographics_block,
    conditions_by_slug,
    load_conditions,
)

load_dotenv(dotenv_path=PROJ_ROOT / ".env")

CLIENT_SHORTCODES = {"openai": "O", "google": "G", "anthropic": "A"}

DEFAULT_STARTER = STARTER_DATA_DIR / "demographic_cells.csv"

STARTER_COLUMNS = [
    "cell_id",
    "race_code",
    "party_code",
    "education_code",
]

BLOCK_IDS = [block.block_id for block in OUTCOME_BLOCKS]

PROMPTS_TABLE = ("prompts.csv", ["key"])
# `client` is part of the identity of an answer row: the same cell answering the
# same item under two models is two answers, not a rewrite of one, so leaving it
# out of the key made each model's run drop the previous model's rows.
ANSWERS_TABLE = (
    "answers.csv",
    ["client", "cell_id", "replicate", "condition_slug", "qualtrics_label"],
)


############################################
# Row keys
############################################


def build_row_key(client_name: str, cell_id: str, replicate: int, slug: str, block_id: str) -> str:
    """Build a batch custom_id, e.g. 'W_R_e4_R1_planarian_trustmd_A'.

    Kept short on purpose: Anthropic caps custom_id at 64 characters, and
    `validate_df_input` enforces that before anything is submitted.
    """
    return "_".join([cell_id, f"R{replicate}", slug, block_id, CLIENT_SHORTCODES[client_name]])


def parse_row_key(key: str) -> dict:
    """Inverse of `build_row_key`, for reading a raw response JSONL.

    A cell_id is always three underscore-joined tokens (e.g. 'W_R_e4'), and
    neither condition slugs nor block ids contain underscores, so the layout is
    exactly seven tokens.
    """
    parts = key.split("_")
    if len(parts) != 7 or not parts[3].startswith("R"):
        raise ValueError(f"Unrecognized row key: {key}")

    return {
        "cell_id": "_".join(parts[:3]),
        "replicate": int(parts[3][1:]),
        "condition_slug": parts[4],
        "block_id": parts[5],
    }


############################################
# Building the prompt table
############################################


def build_prompt_frame(
    cells: pd.DataFrame,
    condition_slugs: list[str],
    block_ids: list[str],
    replicates: int,
    client_name: str,
) -> pd.DataFrame:
    """Every call the current selection asks for, prompts included.

    This is both the batch input (via the key/system_prompt/user_prompt columns)
    and the record of what was asked, which is why the demographic, condition,
    and question-set columns travel alongside the prompts.
    """
    conditions = conditions_by_slug()
    labels = answer_labels()
    rows = []

    for cell in cells.itertuples(index=False):
        demographics = cell_demographics_block(
            cell.race_code, int(cell.party_code), int(cell.education_code)  # type: ignore
        )
        for replicate in range(1, replicates + 1):
            for slug in condition_slugs:
                condition = conditions[slug]
                for block_id in block_ids:
                    block = BLOCKS_BY_ID[block_id]
                    rows.append(
                        {
                            "key": build_row_key(
                                client_name, cell.cell_id, replicate, slug, block_id  # type: ignore
                            ),
                            "cell_id": cell.cell_id,
                            "replicate": replicate,
                            "race_code": cell.race_code,
                            "race": getattr(cell, "race", ""),
                            "party_code": int(cell.party_code),  # type: ignore
                            "party": getattr(cell, "party", ""),
                            "education_code": int(cell.education_code),  # type: ignore
                            "education": getattr(cell, "education", ""),
                            "education_description": EDUCATION_DESCRIPTIONS[
                                int(cell.education_code)  # type: ignore
                            ],
                            "demographics": demographics,
                            "condition_slug": slug,
                            "condition_title": condition.title,
                            "condition_tag": condition.tag,
                            "condition_code_name": condition.code_name,
                            "block_id": block_id,
                            "target_label": block.target_label,
                            "answer_kind": block.answer_kind,
                            "answer_label_list": ",".join(
                                labels[label] for label in block.item_labels
                            ),
                            "system_prompt": build_system_prompt(block),
                            "user_prompt": build_user_prompt(demographics, condition.text, block),
                        }
                    )

    return pd.DataFrame(rows)


############################################
# Interim tables
############################################


def interim_path(name: str) -> Path:
    return INTERIM_DATA_DIR / name


def upsert_interim(table: tuple[str, list[str]], df: pd.DataFrame) -> Path:
    """Merge new rows into an interim table, newest row winning.

    Runs are split one intervention subset at a time, so these tables have to
    accumulate across invocations rather than be overwritten.

    For answers.csv, "newest wins" is what makes a retry replace the whole
    question set it re-asked rather than only the item that came back blank. A
    reply is parsed into every item the set asked for, so the later reply covers
    all of them -- which is right, because one respondent's answers to one
    question set come from one call. Splicing the recovered item into the
    original reply would make a set no model ever gave.
    """
    name, id_columns = table
    path = interim_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        existing = pd.read_csv(path)
        if not existing.empty:
            df = pd.concat([existing, df], ignore_index=True)

    df = df.drop_duplicates(subset=id_columns, keep="last").sort_values(id_columns)
    df.to_csv(path, index=False)
    return path


############################################
# Batch submission
############################################


def subset_tag(selected: list[str], universe: list[str]) -> str:
    """Short, order-independent tag naming a subset, for batch file names."""
    if len(selected) >= len(universe):
        return "all"
    if len(selected) == 1:
        return selected[0]
    digest = hashlib.sha256(",".join(sorted(selected)).encode()).hexdigest()[:6]
    return f"{len(selected)}-{digest}"


def display_batch_name(cells_tag: str, interventions_tag: str, blocks_tag: str) -> str:
    """Batch file name carrying the subset that produced it.

    e.g. 'sim_c-all_i-planarian_q-all', 'sim_c-W_R_e4_i-2-27df49_q-trustmd'. The
    subset has to be in the name so successive --intervention-ids runs neither
    overwrite each other nor get falsely skipped by the resume check.
    """
    return f"sim_c-{cells_tag}_i-{interventions_tag}_q-{blocks_tag}"


def submit(
    df: pd.DataFrame,
    display_name: str,
    client_name: str,
    model_name: str,
    poll_interval: int,
    dry_run: bool,
    run_id: str,
    thinking: str,
    pass_name: str = "run",
) -> Path | None:
    """Submit the rows and wait for the results. Returns the response file.

    `pass_name` picks which pair of file names this submission writes -- 'run'
    for a run, 'retry' for a pass re-asking what a run left unanswered, which
    has to sit beside the run rather than overwrite it.
    """
    response_file = response_file_path(pass_name, display_name, client_name, model_name)

    if response_file.exists():
        print(f"Response file exists, skipping submission: {response_file}")
        log_batch_event("completed", run_id=run_id, batch_id="cached", state="succeeded")
        return response_file

    # A leftover request file (typically from an earlier --dry-run of the same
    # selection) has no batch behind it, since no response file exists. Rebuild
    # it rather than making the caller delete it by hand.
    request_file = request_file_path(pass_name, display_name, client_name, model_name)
    overwrite = request_file.exists()
    if overwrite:
        print(f"Rebuilding existing request file (no response yet): {request_file}")

    try:
        if dry_run:
            batch_file, _ = create_batch_files(
                df,
                client_name=client_name,
                model_name=model_name,
                display_batch_name=display_name,
                overwrite=overwrite,
                thinking=thinking,
                pass_name=pass_name,
            )
            print(f"DRY RUN: batch file created, nothing submitted: {batch_file}")
            return None

        batch_id = run_batch_request_pipeline(
            df=df,
            display_batch_name=display_name,
            client_name=client_name,
            model_name=model_name,
            overwrite=overwrite,
            thinking=thinking,
            pass_name=pass_name,
        )
    except Exception as error:
        # Row-cap and malformed-key failures are expected operator errors, not
        # crashes -- report them as such rather than as a traceback.
        print(f"\nERROR building batch: {error}")
        sys.exit(1)
    if batch_id is None:
        print("Error: batch submission returned None")
        sys.exit(1)

    print(f"Batch submitted: {batch_id} ({display_name})")
    log_batch_event(
        "submitted",
        run_id=run_id,
        client=client_name,
        model=model_name,
        batch_id=batch_id,
        display_batch_name=display_name,
        num_requests=len(df),
    )

    status, state = poll_waiting_batch_completion(batch_id, client_name, poll_interval)
    log_batch_event("completed", run_id=run_id, batch_id=batch_id, status=status, state=state)

    if state != "succeeded":
        print(f"ERROR: batch ended in state '{state}'. Halting.")
        sys.exit(1)

    download_results(
        batch_id=batch_id,
        client_name=client_name,
        display_name=display_name,
        model_name=model_name,
        pass_name=pass_name,
    )
    return response_file


############################################
# Parsing responses
############################################


def collect_answers(response_file: Path, client_name: str, rows_df: pd.DataFrame) -> pd.DataFrame:
    """Turn a response JSONL into one row per scored item.

    A blank `value` carries the reply that produced it in `unparsed_text`, so a
    run's misses can be read out of answers.csv rather than re-derived from the
    raw JSONL.
    """
    outputs = extract_output(response_file, client_name)
    context_columns = [
        "race_code",
        "race",
        "party_code",
        "party",
        "education_code",
        "education",
        "condition_title",
        "condition_tag",
    ]
    context = rows_df.set_index("key")[context_columns].to_dict("index")
    rows = []
    asked: Counter[str] = Counter()
    unparsed: Counter[str] = Counter()

    for key, text in outputs.items():
        parsed = parse_row_key(key)
        block = BLOCKS_BY_ID[parsed["block_id"]]
        for label, answer in parse_reply(text, block).items():
            asked[parsed["condition_slug"]] += 1
            if answer.value is None:
                unparsed[parsed["condition_slug"]] += 1
            rows.append(
                {
                    "client": client_name,
                    **parsed,
                    **context.get(key, {}),
                    "target_label": block.target_label,
                    "qualtrics_label": label,
                    "value": answer.value,
                    "unparsed_text": answer.unparsed_text,
                    "key": key,
                }
            )

    report_unparsed(asked, unparsed, len(rows))
    return pd.DataFrame(rows)


def report_unparsed(asked: Counter, unparsed: Counter, n_rows: int) -> None:
    """Print the misses, and which conditions they fell on.

    Which condition matters more than the count: a Tier-3 effect is an
    intervention condition minus the control one, so misses piled onto a single
    condition -- models tend to balk at the control fillers, which ask about
    climate scientists after a text about neckties -- cost more than the same
    number spread evenly.
    """
    total = sum(unparsed.values())
    if not total:
        return

    print(f"WARNING: {total} of {n_rows} item answers could not be parsed (left blank)")
    for slug, count in sorted(unparsed.items(), key=lambda item: (-item[1], item[0])):
        print(f"         {count:5d} of {asked[slug]:4d}  {slug}")


############################################
# Driver
############################################


def run_pipeline(
    cells: pd.DataFrame,
    all_cell_ids: list[str],
    condition_slugs: list[str],
    block_ids: list[str],
    replicates: int,
    client_name: str,
    model_name: str,
    poll_interval: int,
    dry_run: bool,
    prompts_only: bool,
    thinking: str,
) -> None:
    run_id = str(uuid.uuid4())
    all_slugs = [condition.slug for condition in load_conditions()]

    cells_tag = subset_tag(sorted(cells["cell_id"]), all_cell_ids)
    interventions_tag = subset_tag(condition_slugs, all_slugs)
    blocks_tag = subset_tag(block_ids, BLOCK_IDS)

    print(f"\n{'=' * 60}")
    print(f"Run ID: {run_id}")
    print(f"Client: {client_name}, Model: {model_name}, Thinking: {thinking}")
    print(
        f"Cells: {len(cells)}  Replicates: {replicates}  "
        f"Interventions: {len(condition_slugs)}  Question sets: {len(block_ids)}"
    )
    if prompts_only:
        print("Mode: PROMPTS ONLY (build and save prompts.csv, no batch files, no API)")
    elif dry_run:
        print("Mode: DRY RUN (validate and write batch files, no API submission)")
    print(f"{'=' * 60}\n")

    df = build_prompt_frame(cells, condition_slugs, block_ids, replicates, client_name)
    if df.empty:
        print("ERROR: the current selection produced 0 rows. Nothing to submit.")
        sys.exit(1)

    prompts_path = upsert_interim(PROMPTS_TABLE, df)
    print(f"Built {len(df)} rows -> {prompts_path}")

    if prompts_only:
        print(f"\n{'=' * 60}\nPrompts written. Nothing submitted.\n{'=' * 60}\n")
        return

    display_name = display_batch_name(cells_tag, interventions_tag, blocks_tag)
    response_file = submit(
        df=df[["key", "system_prompt", "user_prompt"]],
        display_name=display_name,
        client_name=client_name,
        model_name=model_name,
        poll_interval=poll_interval,
        dry_run=dry_run,
        run_id=run_id,
        thinking=thinking,
    )
    log_batch_event(
        "selection",
        run_id=run_id,
        display_batch_name=display_name,
        intervention_ids=condition_slugs,
        block_ids=block_ids,
        replicates=replicates,
    )

    if response_file is None:  # dry run
        print(f"\n{'=' * 60}\nDRY RUN complete.\n{'=' * 60}\n")
        return

    answers = collect_answers(response_file, client_name, df)
    answers_path = upsert_interim(ANSWERS_TABLE, answers)
    print(f"Wrote {len(answers)} item answers -> {answers_path}")

    print(f"\n{'=' * 60}\nPipeline complete.\n{'=' * 60}\n")


############################################
# CLI
############################################


def load_cells(starter_path: Path, cell_ids: str | None) -> tuple[pd.DataFrame, list[str]]:
    """Return (selected cells, every cell id in the starter file).

    The full list is what makes a subset tag meaningful in batch file names:
    selecting all of them tags as 'all', anything less gets its own name.
    """
    if not starter_path.exists():
        print(
            f"Error: starter file not found: {starter_path}\n"
            f"       Build it first: jupyter nbconvert --to notebook --execute --inplace "
            f"notebooks/create_starter.ipynb"
        )
        sys.exit(1)

    cells = pd.read_csv(starter_path)
    missing = [column for column in STARTER_COLUMNS if column not in cells.columns]
    if missing:
        print(f"Error: starter file {starter_path} is missing columns: {missing}")
        sys.exit(1)

    all_cell_ids = sorted(cells["cell_id"])

    if cell_ids:
        requested = [value.strip() for value in cell_ids.split(",") if value.strip()]
        unknown = set(requested) - set(all_cell_ids)
        if unknown:
            print(f"Error: unknown cell id(s): {sorted(unknown)}")
            sys.exit(1)
        cells = cells[cells["cell_id"].isin(requested)]

    return cells.reset_index(drop=True), all_cell_ids


def resolve_blocks(blocks_arg: str | None) -> list[str]:
    """Parse --question-sets into a codebook-ordered list of block ids."""
    if blocks_arg is None or blocks_arg == "all":
        return list(BLOCK_IDS)

    requested = [value.strip() for value in blocks_arg.split(",") if value.strip()]
    unknown = [block_id for block_id in requested if block_id not in BLOCKS_BY_ID]
    if unknown:
        print(
            f"Error: unknown question set(s): {unknown}\n"
            f"       Available: {', '.join(BLOCK_IDS)}, or 'all'"
        )
        sys.exit(1)
    if not requested:
        print("Error: --question-sets is empty")
        sys.exit(1)

    return [block_id for block_id in BLOCK_IDS if block_id in set(requested)]


def resolve_intervention_ids(intervention_ids: str | None) -> list[str]:
    all_slugs = [condition.slug for condition in load_conditions()]
    if not intervention_ids:
        return all_slugs

    requested = [value.strip() for value in intervention_ids.split(",") if value.strip()]
    unknown = set(requested) - set(all_slugs)
    if unknown:
        print(
            f"Error: unknown intervention id(s): {sorted(unknown)}\n"
            f"       Available: {', '.join(all_slugs)}"
        )
        sys.exit(1)
    return [slug for slug in all_slugs if slug in set(requested)]


def main():
    parser = argparse.ArgumentParser(
        description="Run the one-stage silicon-respondent simulation over batch APIs"
    )
    parser.add_argument(
        "--client",
        default="anthropic",
        choices=list(CLIENT_SHORTCODES),
        help="LLM client (default: anthropic)",
    )
    parser.add_argument(
        "--model", default="claude-sonnet-5", help="Model name (default: claude-sonnet-5)"
    )
    parser.add_argument(
        "--starter",
        type=Path,
        default=DEFAULT_STARTER,
        help=f"Demographic cell table (default: {DEFAULT_STARTER})",
    )
    parser.add_argument(
        "--cells",
        metavar="ID1,ID2",
        help="Comma-separated cell ids to run (e.g. W_R_e4,N_D_e2). Default: all",
    )
    parser.add_argument(
        "--intervention-ids",
        metavar="SLUG1,SLUG2",
        help="Comma-separated condition slugs to run. This is how batch size is kept "
        "under the provider row cap. Default: all 19",
    )
    parser.add_argument(
        "--question-sets",
        metavar="ID1,ID2",
        help=f"Comma-separated question sets to ask: {', '.join(BLOCK_IDS)}. Default: all 13",
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=1,
        help="Simulated respondents per demographic cell (default: 1). Each replicate "
        "is an independent call, so this is how within-cell variance is sampled.",
    )
    parser.add_argument(
        "--list-interventions",
        action="store_true",
        help="List the condition slugs and exit",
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
        "--prompts-only",
        action="store_true",
        help="Build data/interim/prompts.csv and stop -- no batch files, no API calls",
    )
    parser.add_argument(
        "--thinking",
        choices=["low", "high"],
        default="low",
        help="Model thinking/reasoning effort (default: low). Use --thinking high to "
        "enable extended thinking/reasoning.",
    )

    args = parser.parse_args()

    if args.list_interventions:
        print("\nCondition slugs:\n")
        for condition in load_conditions():
            print(f"  {condition.slug:12s} {condition.title:30s} {condition.code_name}")
        print()
        return

    if args.replicates < 1:
        print("Error: --replicates must be at least 1")
        sys.exit(1)

    if not args.prompts_only and not check_model_capable_of_batch(args.client, args.model):
        print(f"Error: model '{args.model}' is not available for client '{args.client}'")
        sys.exit(1)

    cells, all_cell_ids = load_cells(args.starter, args.cells)
    if cells.empty:
        print("Error: no demographic cells selected")
        sys.exit(1)

    run_pipeline(
        cells=cells,
        all_cell_ids=all_cell_ids,
        condition_slugs=resolve_intervention_ids(args.intervention_ids),
        block_ids=resolve_blocks(args.question_sets),
        replicates=args.replicates,
        client_name=args.client,
        model_name=args.model,
        poll_interval=args.poll_interval,
        dry_run=args.dry_run,
        prompts_only=args.prompts_only,
        thinking=args.thinking,
    )


if __name__ == "__main__":
    main()
