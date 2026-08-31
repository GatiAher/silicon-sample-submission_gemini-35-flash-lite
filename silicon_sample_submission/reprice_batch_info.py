"""Re-price already-downloaded batch results against the current price table.

Prices in BATCH_PRICE_ESTIMATE_MTOK change; the token counts recorded at download
time do not. This rewrites the dollar figures in the data/raw/info_BATCH_RESPONSE_*.json
files from those stored token counts, so a run does not have to be repeated just to
correct its cost accounting.
"""

import argparse
import json
from pathlib import Path
import sys

from silicon_sample_submission.config import RAW_DATA_DIR
from silicon_sample_submission.llm_batch import BATCH_PRICE_ESTIMATE_MTOK, batch_file_path


def model_slug(model_name: str) -> str:
    """The filename form of a model name -- must match batch_file_path."""
    return model_name.replace("models/", "").replace(".", "")


def identify_batch_file(info_path: Path) -> tuple[str, str] | None:
    """Recover (client_name, model_name) from an info file's name.

    Names are info_BATCH_RESPONSE_{display_name}_{client}_{model_slug}.json, and
    display_name itself contains underscores, so the suffix is matched against the
    known client/model pairs rather than split on.
    """
    stem = info_path.stem
    for client_name, models in BATCH_PRICE_ESTIMATE_MTOK.items():
        for model_name in models:
            if stem.endswith(f"_{client_name}_{model_slug(model_name)}"):
                return client_name, model_name
    return None


def reprice_cost(cost: dict, prices: dict) -> dict:
    """Recompute one row's dollar costs from its stored token counts."""
    input_tokens = cost.get("input_tokens", 0)
    output_tokens = cost.get("output_tokens", 0)
    input_tokens_cost = (input_tokens / 1_000_000) * prices["input"]
    output_tokens_cost = (output_tokens / 1_000_000) * prices["output"]
    return {
        "input_tokens": input_tokens,
        "input_tokens_cost": input_tokens_cost,
        "output_tokens": output_tokens,
        "output_tokens_cost": output_tokens_cost,
        "total_cost": input_tokens_cost + output_tokens_cost,
    }


def reprice_info(batch_info: dict, prices: dict) -> dict:
    """Return a copy of batch_info with every cost field repriced. Key order is kept."""
    repriced = dict(batch_info)
    cost_by_custom_id = {
        custom_id: reprice_cost(cost, prices)
        for custom_id, cost in batch_info.get("cost_by_custom_id", {}).items()
    }

    repriced["total_input_tokens_cost"] = sum(
        c["input_tokens_cost"] for c in cost_by_custom_id.values()
    )
    repriced["total_output_tokens_cost"] = sum(
        c["output_tokens_cost"] for c in cost_by_custom_id.values()
    )
    repriced["total_cost"] = repriced["total_input_tokens_cost"] + repriced["total_output_tokens_cost"]
    repriced["cost_by_custom_id"] = cost_by_custom_id
    return repriced


def reprice_responses(response_path: Path, prices: dict) -> str:
    """Return the response JSONL with each row's "cost" annotation repriced."""
    lines = []
    for line in response_path.read_text().splitlines():
        if not line.strip():
            continue
        response = json.loads(line)
        if "cost" in response:
            response["cost"] = reprice_cost(response["cost"], prices)
        lines.append(json.dumps(response))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Rewrite batch info file costs using the current BATCH_PRICE_ESTIMATE_MTOK"
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help=f"Info files to reprice. Default: every info_BATCH_RESPONSE_*.json in {RAW_DATA_DIR}",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report the old and new totals without writing anything",
    )
    parser.add_argument(
        "--include-responses",
        action="store_true",
        help="Also reprice the per-row 'cost' field in the matching BATCH_RESPONSE_*.jsonl",
    )

    args = parser.parse_args()

    info_files = args.files or sorted(RAW_DATA_DIR.glob("info_BATCH_RESPONSE_*.json"))
    if not info_files:
        print(f"Error: no info files found in {RAW_DATA_DIR}")
        sys.exit(1)

    for info_path in info_files:
        if not info_path.exists():
            print(f"Error: {info_path} does not exist")
            sys.exit(1)

        identified = identify_batch_file(info_path)
        if identified is None:
            print(f"SKIP {info_path.name}: no client/model in BATCH_PRICE_ESTIMATE_MTOK matches")
            continue
        client_name, model_name = identified
        prices = BATCH_PRICE_ESTIMATE_MTOK[client_name][model_name]

        batch_info = json.loads(info_path.read_text())
        repriced = reprice_info(batch_info, prices)

        old_total = batch_info.get("total_cost", 0.0)
        new_total = repriced["total_cost"]
        rows = len(repriced["cost_by_custom_id"])
        print(
            f"{info_path.name}\n"
            f"  {client_name} {model_name} "
            f"(${prices['input']}/Mtok in, ${prices['output']}/Mtok out), {rows} rows\n"
            f"  total_cost ${old_total:.6f} -> ${new_total:.6f}"
        )

        if not args.dry_run:
            info_path.write_text(json.dumps(repriced))

        if args.include_responses:
            response_path = batch_file_path(
                kind="RESPONSE",
                display_name=str(batch_info.get("batch_metadata", "")),
                client_name=client_name,
                model_name=model_name,
            )
            # batch_metadata is not a reliable display_name across providers, so fall
            # back to the sibling file that shares this info file's stem.
            if not response_path.exists():
                response_path = info_path.with_suffix(".jsonl")
                response_path = response_path.with_name(response_path.name[len("info_") :])
            if response_path.exists():
                content = reprice_responses(response_path, prices)
                if not args.dry_run:
                    response_path.write_text(content)
                print(f"  repriced rows in {response_path.name}")
            else:
                print(f"  WARNING: no response JSONL found for {info_path.name}")

    if args.dry_run:
        print("\nDry run -- nothing written.")


if __name__ == "__main__":
    main()
