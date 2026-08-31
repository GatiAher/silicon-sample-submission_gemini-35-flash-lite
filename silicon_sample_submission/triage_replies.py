"""Split the calls that came back short into the ones worth asking again.

A blank in answers.csv has two very different causes, and only one of them is
worth paying for twice:

    skipped   the model engaged with the task and the answer still did not come
              back -- it dropped an item, invented a label for one, wrote the
              number in words, or trailed off. Asking again usually fixes it.
    refused   the model declined -- in the reply text ("I cannot ethically
              simulate this person"), or upstream, where the provider itself
              blocked or filtered the response. Asking again gets the same
              refusal, and the refusal is itself a finding: models balk at the
              control fillers, which ask about climate scientists after a text
              about neckties.

Both are written per model, as full prompt rows, so the retry file is a batch
input and not just a list of complaints:

    data/interim/prompts_retry_<client>_<model>.csv
    data/interim/prompts_refused_<client>_<model>.csv

    python -m silicon_sample_submission.triage_replies
    python -m silicon_sample_submission.triage_replies --client anthropic

Then `python -m silicon_sample_submission.run_retry_batch --client <client>`
re-asks the retry file.

The unit is the call -- one demographic cell x replicate x condition x question
set -- because that is what can be re-sent. A call is triaged only when it left
an item blank or the provider refused it; a reply that answered every item is an
answer whatever else it says around it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

from silicon_sample_submission.config import INTERIM_DATA_DIR, RAW_DATA_DIR
from silicon_sample_submission.llm_batch import (
    BATCH_KINDS,
    extract_meta,
    extract_output,
    identify_batch_file,
    model_slug,
    response_files_by_pass,
)
from silicon_sample_submission.parser import parse_reply, refusal_phrase
from silicon_sample_submission.prompts.simulation_prompts import BLOCKS_BY_ID
from silicon_sample_submission.run_batch_pipeline import CLIENT_SHORTCODES, parse_row_key

# The verdict each triaged call gets, and the file it is written to.
RETRY, REFUSED = "skipped", "refused"

# Columns the triage adds in front of the prompt row it is about.
TRIAGE_COLUMNS = [
    "client",
    "model",
    "verdict",
    "n_items",
    "n_blank",
    "blank_labels",
    "stop_reason",
    "refusal_reason",
    "refusal_phrase",
    "response_file",
    "reply",
]


############################################
# Finding the responses
############################################


def response_files(client: str | None) -> list[tuple[str, str, Path]]:
    """[(client, model, path)] for every batch response JSONL in data/raw.

    Retry responses are listed after the run they followed, so a second triage
    pass reads the newest reply to a call last and reports on that one.
    """
    found = []
    for _, path in response_files_by_pass():
        identity = identify_batch_file(path)
        if identity is None:
            print(f"WARNING: cannot tell the client/model of {path.name}, skipping")
            continue
        client_name, model_name = identity
        if client is None or client == client_name:
            found.append((client_name, model_name, path))
    return found


def submitted_keys(response_path: Path) -> set[str]:
    """The custom_ids of the request file that produced this response file.

    A key that was sent and has no reply at all is as much a hole as a blank
    answer, and neither answers.csv nor the response file can show it.
    """
    for request_kind, response_kind in BATCH_KINDS.values():
        request_path = response_path.with_name(
            response_path.name.replace(f"BATCH_{response_kind}_", f"BATCH_{request_kind}_", 1)
        )
        if request_path != response_path and request_path.exists():
            keys = set()
            with open(request_path) as f:
                for line in f:
                    if line.strip():
                        keys.add(json.loads(line).get("custom_id"))
            return keys - {None}
    return set()


############################################
# Triage
############################################


def triage_response_file(
    path: Path, client_name: str, model_name: str
) -> tuple[dict[str, dict], set[str]]:
    """{key: triage row} for the calls in one response file that came back short.

    Also returns every key the file speaks for, short or not, so a later pass
    over the same calls can clear the verdicts this one left behind.
    """
    replies = extract_output(path, client_name)
    meta = extract_meta(path, client_name)
    for key in submitted_keys(path) - set(replies):
        # Sent, never answered. There is no reply to read, so nothing can call it
        # a refusal; it is a hole, and a hole is worth re-asking.
        replies[key] = ""
        meta.setdefault(key, {"stop_reason": "no reply", "refusal_reason": ""})

    rows = {}
    for key, reply in replies.items():
        try:
            block = BLOCKS_BY_ID[parse_row_key(key)["block_id"]]
        except (ValueError, KeyError):
            print(f"WARNING: {path.name} has an unreadable key, skipping it: {key}")
            continue
        answers = parse_reply(reply, block)
        blank = [label for label, answer in answers.items() if answer.value is None]

        refusal_reason = meta.get(key, {}).get("refusal_reason", "")
        phrase = refusal_phrase(reply) if blank else ""
        if not blank and not refusal_reason:
            continue

        rows[key] = {
            "client": client_name,
            "model": model_name,
            "verdict": REFUSED if (refusal_reason or phrase) else RETRY,
            "n_items": block.n_items,
            "n_blank": len(blank),
            "blank_labels": ",".join(blank),
            "stop_reason": meta.get(key, {}).get("stop_reason", ""),
            "refusal_reason": refusal_reason,
            "refusal_phrase": phrase,
            "response_file": path.name,
            "reply": reply,
        }

    return rows, set(replies)


def triage(client: str | None) -> tuple[dict[tuple[str, str], dict[str, dict]], pd.DataFrame]:
    """Triage every response file, folded down to one verdict per call.

    Keyed by (client, model): the same call answered by two models is two calls,
    and each model gets its own pair of files. Where a call has been answered
    more than once -- a run and then a retry of it -- the last reply wins, which
    is why `response_files` puts the retries last.
    """
    triaged: dict[tuple[str, str], dict[str, dict]] = {}
    summary = []

    for client_name, model_name, path in response_files(client):
        rows, covered = triage_response_file(path, client_name, model_name)
        pair = triaged.setdefault((client_name, model_name), {})
        # A call answered acceptably this time is no longer short, whatever an
        # earlier file said about it.
        for key in covered:
            pair.pop(key, None)
        pair.update(rows)
        summary.append(
            {
                "client": client_name,
                "model": model_name,
                "response_file": path.name,
                "calls": len(covered),
                RETRY: sum(row["verdict"] == RETRY for row in rows.values()),
                REFUSED: sum(row["verdict"] == REFUSED for row in rows.values()),
            }
        )

    return triaged, pd.DataFrame(summary)


############################################
# Writing the files
############################################


def load_prompts(prompts_path: Path) -> pd.DataFrame:
    if not prompts_path.exists():
        print(f"Error: {prompts_path} not found. Build it with `make prompts`.")
        sys.exit(1)
    return pd.read_csv(prompts_path).set_index("key")


def triage_columns(prompts: pd.DataFrame) -> list[str]:
    return ["key"] + TRIAGE_COLUMNS + [c for c in prompts.columns if c not in TRIAGE_COLUMNS]


def triage_frame(rows: dict[str, dict], prompts: pd.DataFrame) -> pd.DataFrame:
    """The triage rows joined onto the prompt that was sent, triage columns first.

    Joining the prompt back on is what makes the retry file re-runnable: it
    carries the system and user prompt of every call in it, so re-asking is a
    submission of this file rather than a reconstruction of the original run.
    """
    columns = triage_columns(prompts)
    if not rows:
        return pd.DataFrame(columns=columns)

    frame = pd.DataFrame.from_dict(rows, orient="index").rename_axis("key")
    missing = frame.index.difference(prompts.index)
    if len(missing):
        print(
            f"WARNING: {len(missing)} call(s) are not in prompts.csv and cannot be "
            f"re-sent, e.g. {list(missing[:3])}"
        )
        frame = frame.drop(index=missing)

    joined = frame.join(prompts, how="left").reset_index()
    return joined[columns].sort_values(["condition_slug", "block_id", "cell_id", "replicate"])


def triage_path(kind: str, client_name: str, model_name: str, out_dir: Path) -> Path:
    return out_dir / f"prompts_{kind}_{client_name}_{model_slug(model_name)}.csv"


def write_triage_files(
    triaged: dict[tuple[str, str], dict[str, dict]], prompts: pd.DataFrame, out_dir: Path
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    for (client_name, model_name), rows in sorted(triaged.items()):
        frame = triage_frame(rows, prompts)
        for kind, verdict in (("retry", RETRY), ("refused", REFUSED)):
            path = triage_path(kind, client_name, model_name, out_dir)
            part = frame[frame["verdict"] == verdict]
            part.to_csv(path, index=False)
            written.append(path)
            print(f"{len(part):5d} {verdict:8s} call(s)  ->  {path}")

    return written


############################################
# CLI
############################################


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--client", choices=list(CLIENT_SHORTCODES), default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=INTERIM_DATA_DIR,
        help=f"Where to write the triage files (default: {INTERIM_DATA_DIR})",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=INTERIM_DATA_DIR / "prompts.csv",
        help="The prompt table to join the triaged calls back onto",
    )
    args = parser.parse_args()

    triaged, summary = triage(args.client)
    if summary.empty:
        print(f"No batch responses in {RAW_DATA_DIR}. Nothing to triage.")
        sys.exit(1)

    print(summary.to_string(index=False), end="\n\n")

    prompts = load_prompts(args.prompts)
    write_triage_files(triaged, prompts, args.out_dir)


if __name__ == "__main__":
    main()
