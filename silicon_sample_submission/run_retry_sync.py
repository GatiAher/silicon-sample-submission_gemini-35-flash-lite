"""Re-ask a small triage file's calls synchronously, bypassing the Batch API.

`run_retry_batch` is the normal path, but the Batch API has its own latency and
its own failure modes -- most recently OpenAI's batch validator rejecting a
freshly uploaded file with "Cannot find file ... organization does not have
access to it" on every attempt, while the same key's synchronous Responses API
calls and file listing worked fine. For a triage file with only a handful of
calls, waiting on a stuck batch job is not worth it: this asks each call
directly, one request at a time.

Replies are written to data/raw in the same envelope shape a batch response
uses (see BATCH_KINDS["sync"] in llm_batch.py), so `collect_answers` and
`triage_replies` read a sync pass exactly like a batch one -- the merge into
answers.csv is the usual last-reply-wins, whole-question-set-replaced rule, and
a later `triage_replies` run correctly sees these calls as answered instead of
re-flagging them because the raw batch response never changed.

    python -m silicon_sample_submission.run_retry_sync --client openai

Only OpenAI is wired up, since that is the client whose batch path was down;
add the other two providers' synchronous call shapes here if they need it too.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from dotenv import load_dotenv
import pandas as pd

from silicon_sample_submission.config import INTERIM_DATA_DIR, PROJ_ROOT
from silicon_sample_submission.llm_batch import CONFIG, get_openai_client, response_file_path
from silicon_sample_submission.run_batch_pipeline import ANSWERS_TABLE, collect_answers, upsert_interim
from silicon_sample_submission.run_retry_batch import display_batch_name, retry_files

load_dotenv(dotenv_path=PROJ_ROOT / ".env")

PASS_NAME = "sync"


def ask_openai_sync(row: pd.Series, model_name: str, thinking: str) -> dict:
    """One synchronous Responses API call, returned as a batch-response envelope line."""
    client = get_openai_client()
    response = client.responses.create(
        model=model_name,
        instructions=row.system_prompt,
        input=[{"role": "user", "content": row.user_prompt}],
        reasoning={"effort": thinking, "summary": "auto"},
        max_output_tokens=CONFIG["max_output_tokens"],
    )
    return {
        "custom_id": row.key,
        "response": {"status_code": 200, "body": response.model_dump()},
    }


ASK_SYNC = {"openai": ask_openai_sync}


def run_retry_sync(retry_path: Path, client_name: str, model_name: str, thinking: str) -> None:
    rows = pd.read_csv(retry_path)
    print(f"Re-asking {len(rows)} call(s) from {retry_path.name} synchronously\n")

    ask = ASK_SYNC[client_name]
    display_name = display_batch_name(list(rows["key"]))
    response_file = response_file_path(PASS_NAME, display_name, client_name, model_name)
    response_file.parent.mkdir(parents=True, exist_ok=True)

    with open(response_file, "w") as f:
        for row in rows.itertuples(index=False):
            line = ask(pd.Series(row._asdict()), model_name, thinking)
            f.write(json.dumps(line) + "\n")
            print(f"  {line['custom_id']}: replied")

    print(f"\nWrote {response_file}")

    answers = collect_answers(response_file, client_name, rows)
    answers_path = upsert_interim(ANSWERS_TABLE, answers)
    print(f"Merged {len(answers)} item answers -> {answers_path}")


def resolve_model(rows: pd.DataFrame, retry_path: Path) -> str:
    models = sorted(set(rows["model"].dropna())) if "model" in rows.columns else []
    if len(models) != 1:
        print(f"Error: {retry_path.name} names {len(models)} model(s) ({models})")
        sys.exit(1)
    return models[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--client", choices=list(ASK_SYNC), required=True)
    parser.add_argument("--model", default=None, help="Override the model recorded in the triage file")
    parser.add_argument("--in-dir", type=Path, default=INTERIM_DATA_DIR)
    parser.add_argument("--thinking", choices=["low", "high"], default="low")
    args = parser.parse_args()

    paths = retry_files(args.client, args.in_dir)
    if not paths:
        print(f"No prompts_retry_{args.client}_*.csv in {args.in_dir}.")
        sys.exit(1)

    for retry_path in paths:
        rows = pd.read_csv(retry_path)
        if rows.empty:
            print(f"{retry_path.name}: nothing to re-ask.")
            continue
        model_name = args.model or resolve_model(rows, retry_path)
        run_retry_sync(retry_path, args.client, model_name, args.thinking)


if __name__ == "__main__":
    main()
