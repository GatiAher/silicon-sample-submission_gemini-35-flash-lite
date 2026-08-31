from datetime import datetime
import json
import os
from pathlib import Path
import re
import time

from anthropic import Anthropic
from anthropic.types.message_create_params import (
    MessageCreateParamsNonStreaming as anthropicMessageCreateParamsNonStreaming,
)
from anthropic.types.messages.batch_create_params import Request as anthropicRequest
from dotenv import load_dotenv
from google import genai
from google.genai import types
from loguru import logger
from openai import OpenAI
import pandas as pd

from silicon_sample_submission.config import LOGS_DIR, PROJ_ROOT, RAW_DATA_DIR

############################################
# Google Batch API:
# * https://ai.google.dev/api/batch-api
# * https://ai.google.dev/gemini-api/docs/batch-api#python
############################################

load_dotenv(dotenv_path=PROJ_ROOT / ".env")

# Lazy-initialize clients only when needed
_google_client = None
_openai_client = None
_anthropic_client = None


def get_google_client():
    global _google_client
    if _google_client is None:
        _google_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    return _google_client


def get_openai_client():
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _openai_client


def get_anthropic_client():
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    return _anthropic_client


google_client = None
openai_client = None
anthropic_client = None

BATCH_PRICE_ESTIMATE_MTOK = {
    "anthropic": {
        # "claude-sonnet-5": {"input": 1, "output": 5},  # GOOD SoTA
        "claude-haiku-4-5-20251001": {"input": 0.50, "output": 2.50},  # CHEAP EVAL
    },
    "google": {
        # "models/gemini-3.1-pro-preview": {"input": 1.00, "output": 6.00},  # GOOD SoTA
        "gemini-3.5-flash-lite": {"input": 0.15, "output": 1.25},  # Cheap Eval
    },
    "openai": {
        # "gpt-5.6-terra": {"input": 1.00, "output": 6.00},  # GOOD SoTA
        "gpt-5.6-luna": {"input": 0.10, "output": 0.60},  # CHEAP EVAL
    },
}

CONFIG = {"max_output_tokens": 20_000}

# The (request, response) file-name kinds each kind of pass writes. A retry pass
# re-asks calls the first pass left unanswered, so it has to write its own pair
# of files rather than overwrite -- or be skipped by -- the run it is filling in.
BATCH_KINDS = {
    "run": ("REQUESTS", "RESPONSE"),
    "retry": ("REQUEST_RETRY", "RESPONSE_RETRY"),
    # A sync pass re-asks calls one at a time outside the Batch API (see
    # run_retry_sync.py) and writes its replies in the same envelope shape a
    # batch response uses, so it reads and triages exactly like the other two
    # passes. Listed last so it is read -- and wins ties on the same key --
    # after both.
    "sync": ("REQUEST_SYNC", "RESPONSE_SYNC"),
}


def model_slug(model_name: str) -> str:
    """The filename form of a model name."""
    return model_name.replace("models/", "").replace(".", "")


def batch_file_path(kind: str, display_name: str, client_name: str, model_name: str) -> Path:
    """Canonical path for a batch file.

    `kind` is one of the request or response kinds in `BATCH_KINDS`, or a response
    kind prefixed with 'info_' for the cost sidecar that goes beside it.
    """
    stem = f"{display_name}_{client_name}_{model_slug(model_name)}"
    if kind.startswith("info_"):
        return RAW_DATA_DIR / f"info_BATCH_{kind.removeprefix('info_')}_{stem}.json"
    return RAW_DATA_DIR / f"BATCH_{kind}_{stem}.jsonl"


def request_file_path(pass_name: str, display_name: str, client_name: str, model_name: str) -> Path:
    return batch_file_path(BATCH_KINDS[pass_name][0], display_name, client_name, model_name)


def response_file_path(pass_name: str, display_name: str, client_name: str, model_name: str) -> Path:
    return batch_file_path(BATCH_KINDS[pass_name][1], display_name, client_name, model_name)


def response_files_by_pass() -> list[tuple[str, Path]]:
    """[(pass_name, path)] for every batch response JSONL in data/raw, retries last.

    A retry pass only re-asks calls an earlier pass left unanswered, so wherever
    these files are read in order -- re-parsing, triage -- the retry has to be
    read after the run it followed rather than before it. Kinds are matched
    longest first so a RESPONSE_RETRY file is not also read as a RESPONSE.
    """
    passes = list(BATCH_KINDS)
    by_length = sorted(BATCH_KINDS.items(), key=lambda item: -len(item[1][1]))

    found = []
    for path in sorted(RAW_DATA_DIR.glob("BATCH_RESPONSE*.jsonl")):
        for pass_name, (_, response_kind) in by_length:
            if path.name.startswith(f"BATCH_{response_kind}_"):
                found.append((pass_name, path))
                break

    return sorted(found, key=lambda item: (passes.index(item[0]), item[1].name))


def identify_batch_file(path: Path) -> tuple[str, str] | None:
    """Recover (client_name, model_name) from a batch file's name.

    Names end in `_{client}_{model_slug}`, and the display name in front of that
    contains underscores of its own, so the suffix is matched against the known
    client/model pairs rather than split on.
    """
    for client_name, models in BATCH_PRICE_ESTIMATE_MTOK.items():
        for model_name in models:
            if path.stem.endswith(f"_{client_name}_{model_slug(model_name)}"):
                return client_name, model_name
    return None


def get_batch_prices_estimate(client_name: str, model_name: str) -> dict:
    return BATCH_PRICE_ESTIMATE_MTOK[client_name][model_name]


def check_model_capable_of_batch(client_name: str, model_name: str) -> bool:
    if client_name in BATCH_PRICE_ESTIMATE_MTOK.keys():
        return model_name in BATCH_PRICE_ESTIMATE_MTOK[client_name].keys()
    else:
        logger.error(f"client_name {client_name} is not supported.")
        return False


# Every provider constrains custom_id; Anthropic's is the tightest at 64 chars
# of [A-Za-z0-9_-]. Row keys are built to fit -- see run_batch_pipeline.
CUSTOM_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_df_input(df: pd.DataFrame) -> bool:
    """Check that the Dataframe has key, system_prompt, and user_prompt."""
    required_columns = ["key", "system_prompt", "user_prompt"]

    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"DataFrame is missing required columns: {missing_columns}")

    for col in required_columns:
        missing_rows = df[col].isna() | (df[col].astype(str).str.strip() == "")
        if missing_rows.any():
            raise ValueError(
                f"Column '{col}' has missing or empty values at indices: {df.index[missing_rows].tolist()}"
            )

    # A key that the provider rejects fails the whole batch; a duplicate key is
    # worse, because the batch succeeds and one of the two responses is silently
    # lost. Both are cheap to catch here and expensive to catch afterwards.
    bad_keys = [key for key in df["key"].astype(str) if not CUSTOM_ID_PATTERN.match(key)]
    if bad_keys:
        raise ValueError(
            f"{len(bad_keys)} key(s) are not valid custom_ids (max 64 chars of "
            f"[A-Za-z0-9_-]), e.g.: {bad_keys[:3]}"
        )

    duplicates = df["key"][df["key"].duplicated()].unique().tolist()
    if duplicates:
        raise ValueError(
            f"{len(duplicates)} duplicate key(s) would silently collapse in the batch "
            f"response, e.g.: {duplicates[:3]}"
        )

    return True


def validate_jsonl_input_file(file_path: str) -> bool:
    """
    Reads a JSONL file line-by-line.
    Prints the status of the file and details of any formatting errors.
    Returns boolean success rate

    Anthropic:
    - Message Batch is limited to either 100,000 Message requests or 256 MB in size, whichever is reached first.

    Google:
    - # A single batch job may include up to 200,000 requests

    OpenAI:
    - # A single batch may include up to 50,000 requests, and a batch input file can be up to 200 MB in size.
    """
    message_limit = 49_000
    mb_limit = 200

    path = Path(file_path)
    file_size_bytes = path.stat().st_size
    size_kb = file_size_bytes / 1024
    size_mb = size_kb / 1024
    if size_mb >= mb_limit:
        logger.warning(f"File is {size_mb}MB (more than limit of {mb_limit}MB)")
        return False

    records = []
    with open(file_path, "r") as file:
        for line in file:
            if line.strip():  # Skip empty lines
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.exception(f"Failed on line: {line} in file {file_path}")

    # Check that the file has less than 50k messages
    if len(records) >= message_limit:
        logger.warning(
            f"File is has {len(records)} messages (more than limit of {message_limit} messages)"
        )
        return False

    return True


def create_anthropic_request(
    custom_id: str,
    system_prompt: str,
    user_prompt: str,
    model: str,
    thinking: str = "low",
):
    """Anthropic Request"""

    params = anthropicMessageCreateParamsNonStreaming(
        model=model,
        max_tokens=CONFIG["max_output_tokens"],
        system=system_prompt,
        messages=[
            {
                "content": user_prompt,
                "role": "user",
            }
        ],
    )
    if thinking == "high":
        params["thinking"] = {"type": "adaptive"}  # type: ignore

    return anthropicRequest(custom_id=custom_id, params=params)


def create_google_request(
    custom_id: str,
    system_prompt: str,
    user_prompt: str,
    thinking: str = "low",
):
    """Google GenerateContentRequest.

    Gemini models engage in dynamic thinking by default, automatically adjusting the amount of reasoning effort based on the complexity of the user's request.
    However, if you have specific latency constraints or require the model to engage in deeper reasoning than usual, you can optionally use parameters to control thinking behavior.
    The `thinkingLevel` parameter, recommended for Gemini 3 models and onwards, lets you control reasoning behavior.

    Model and config specified when creating batch.
    """
    return {
        "custom_id": custom_id,
        "request": {
            "contents": [{"parts": [{"text": user_prompt}]}],
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "generation_config": {
                "thinking_config": {"thinking_level": thinking, "include_thoughts": True},
                "max_output_tokens": CONFIG["max_output_tokens"],
            },
        },
    }


def create_openai_request(
    custom_id: str,
    system_prompt: str,
    user_prompt: str,
    model: str,
    thinking: str = "low",
):
    """OpenAI Request

    Reasoning models work better with the Responses API.
    While the Chat Completions API is still supported, you’ll get improved model intelligence and performance by using Responses.

    Supported values are model-dependent and can include none, minimal, low, medium, high, and xhigh.
    Lower effort favors speed and lower token usage, while at higher effort the model thinks more completely to provide higher quality responses.
    The models also reason adaptively across reasoning efforts, using fewer tokens for simpler tasks and thinking harder for complex tasks.
    """
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": model,
            "instructions": system_prompt,
            "input": [
                {"role": "user", "content": user_prompt},
            ],
            "reasoning": {"effort": thinking, "summary": "auto"},
            "max_output_tokens": CONFIG["max_output_tokens"],
        },
    }


def create_batch_files(
    df: pd.DataFrame,
    client_name: str,
    model_name: str,
    display_batch_name: str,
    max_messages_request: int = 20_000,
    overwrite: bool = False,
    thinking: str = "low",
    pass_name: str = "run",
) -> tuple[Path, list[anthropicRequest]]:
    if not check_model_capable_of_batch(client_name=client_name, model_name=model_name):
        raise Exception(f"Model '{model_name}' is not available for client {client_name}")

    if not validate_df_input(df):
        raise Exception("Dataframe is malformed.")

    if len(df) > max_messages_request:
        raise Exception(
            f"Above Batch Message Limit: {len(df)} messages, limit is {max_messages_request}. "
            f"Split the run into smaller batches with --intervention-ids (and/or --cells) "
            f"rather than submitting this one."
        )

    output_file = request_file_path(pass_name, display_batch_name, client_name, model_name)
    if os.path.exists(output_file) and not overwrite:
        raise Exception(f"{output_file} already exists! Not creating new batch file.")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        anthropic_req_list = []
        for row in df.itertuples(index=False):

            req = None
            if client_name == "google":
                req = create_google_request(
                    custom_id=row.key,  # type: ignore
                    system_prompt=row.system_prompt,  # type: ignore
                    user_prompt=row.user_prompt,  # type: ignore
                    thinking=thinking,
                )

            if client_name == "openai":
                req = create_openai_request(
                    custom_id=row.key,  # type: ignore
                    system_prompt=row.system_prompt,  # type: ignore
                    user_prompt=row.user_prompt,  # type: ignore
                    model=model_name,
                    thinking=thinking,
                )

            if client_name == "anthropic":
                req = create_anthropic_request(
                    custom_id=row.key,  # type: ignore
                    system_prompt=row.system_prompt,  # type: ignore
                    user_prompt=row.user_prompt,  # type: ignore
                    model=model_name,
                    thinking=thinking,
                )
                anthropic_req_list.append(req)

            f.write(json.dumps(req) + "\n")

        print(f"Created batch file: {output_file}")

    return output_file, anthropic_req_list


def upload_and_submit_batch(
    batch_file: Path, anthropic_req_list: list[anthropicRequest], client_name: str, model_name: str
):
    job_name = batch_file.stem
    for request_kind, _ in BATCH_KINDS.values():
        job_name = job_name.removeprefix(f"BATCH_{request_kind}_")

    print(f"Uploading file: {batch_file}")

    if client_name == "google":
        client = get_google_client()
        uploaded_file = client.files.upload(
            file=batch_file,
            config=types.UploadFileConfig(display_name=job_name, mime_type="jsonl"),
        )
        print(f"Uploaded file: {uploaded_file.name}")

        # Wait for file upload to complete
        while uploaded_file.state == "PROCESSING":
            time.sleep(2)
            uploaded_file = client.files.get(name=uploaded_file.name)  # type: ignore

        if uploaded_file.state != "ACTIVE":
            raise Exception(f"File upload failed with state: {uploaded_file.state}")
        else:
            batch = client.batches.create(
                model=model_name,
                src=uploaded_file.name,  # type: ignore
                config=types.CreateBatchJobConfig(display_name=job_name),
            )
            print(f"Batch created: {batch.name}")
            print(f"Status: {batch.state}")
            return batch.name

    if client_name == "openai":
        client = get_openai_client()
        batch_input_file = client.files.create(file=open(batch_file, "rb"), purpose="batch")
        print(f"Uploaded file: {batch_input_file.id}")

        # The file is not always visible to the batch validator the instant
        # upload returns -- batches.create can 400 with "Cannot find file" on a
        # freshly uploaded id. Wait for it to reach "processed" the same way the
        # Google branch waits out of "PROCESSING", instead of racing it.
        while batch_input_file.status not in ("processed", "error"):
            time.sleep(2)
            batch_input_file = client.files.retrieve(batch_input_file.id)

        if batch_input_file.status != "processed":
            raise Exception(f"File upload failed with status: {batch_input_file.status}")

        # "processed" on the Files API is not the same instant the batch
        # validator can see the file -- it sometimes 400s a brand-new file with
        # "Cannot find file ... or organization does not have access to it"
        # even though the file itself is fine (retrieving it succeeds, and
        # recreating the batch against the same id shortly after works). That
        # failure only shows up async, on the created batch's own status, so
        # retry batch creation -- watching for it on a short poll rather than
        # the caller's full poll_interval -- instead of trusting the first one.
        max_attempts = 5
        for attempt in range(1, max_attempts + 1):
            batch = client.batches.create(
                input_file_id=batch_input_file.id,
                endpoint="/v1/responses",
                completion_window="24h",
                metadata={"description": job_name},
            )
            # The "Cannot find file" failure has consistently landed ~60-65s
            # after creation (not sooner), so the poll window has to clear
            # that mark or every attempt looks falsely healthy and this loop
            # never actually retries.
            for _ in range(30):
                if batch.status != "validating":
                    break
                time.sleep(4)
                batch = client.batches.retrieve(batch.id)

            transient = batch.status == "failed" and any(
                "Cannot find file" in (error.message or "") for error in (batch.errors.data if batch.errors else [])
            )
            if not transient:
                print(f"Batch created: {batch.id}")
                print(f"Status: {batch.status}")
                return batch.id

            print(
                f"Batch {batch.id} failed validation on a not-yet-visible file "
                f"(attempt {attempt}/{max_attempts}); retrying..."
            )
            time.sleep(5)

        raise Exception(
            f"Batch repeatedly failed with 'Cannot find file' for {batch_input_file.id} "
            f"after {max_attempts} attempts."
        )

    if client_name == "anthropic":
        client = get_anthropic_client()
        batch = client.messages.batches.create(requests=anthropic_req_list)
        print(f"Batch created: {batch.id}")
        print(f"Status: {batch.processing_status}")
        print(f"Status: {batch.request_counts}")
        return batch.id


def run_batch_request_pipeline(
    df: pd.DataFrame,
    display_batch_name: str,
    client_name: str,
    model_name: str,
    overwrite: bool = False,
    thinking: str = "low",
    pass_name: str = "run",
) -> str | None:
    batch_file, anthropic_requests = create_batch_files(
        df,
        client_name=client_name,
        model_name=model_name,
        display_batch_name=display_batch_name,
        overwrite=overwrite,
        thinking=thinking,
        pass_name=pass_name,
    )

    batch_id = upload_and_submit_batch(
        batch_file=batch_file,
        anthropic_req_list=anthropic_requests,
        client_name=client_name,
        model_name=model_name,
    )

    return batch_id


def get_batches(client_name, limit=10):
    batches = []
    if client_name == "google":
        batches = [b for b in get_google_client().batches.list(config={"page_size": limit})]
    if client_name == "openai":
        batches = [b for b in get_openai_client().batches.list(limit=limit)]
    if client_name == "anthropic":
        batches = [b for b in get_anthropic_client().messages.batches.list(limit=limit)]
    return batches


def get_batch(batch_id: str, client_name: str):
    batch = None
    if client_name == "google":
        batch = get_google_client().batches.get(name=batch_id)

    if client_name == "openai":
        batch = get_openai_client().batches.retrieve(batch_id)

    if client_name == "anthropic":
        batch = get_anthropic_client().messages.batches.retrieve(batch_id)

    print(batch)
    return batch


def is_batch_completed(batch, client_name: str):
    if client_name == "google":
        if batch.state == "JOB_STATE_SUCCEEDED":  # type: ignore
            return "complete", "succeeded"
        elif batch.state in ["JOB_STATE_FAILED", "JOB_STATE_CANCELLED"]:  # type: ignore
            return "complete", batch.state  # type: ignore
        else:
            return "pending", batch.state  # type: ignore

    if client_name == "openai":
        if batch.status == "completed":  # type: ignore
            return "complete", "succeeded"
        elif batch.status in ["failed", "expired", "cancelled", "cancelling"]:  # type: ignore
            print("Batch Request Counts", batch.request_counts)  # type: ignore
            print("Batch Errors", batch.errors)  # type: ignore
            return "complete", batch.status  # type: ignore
        else:
            return "pending", batch.status  # type: ignore

    if client_name == "anthropic":
        if batch.processing_status == "ended":  # type: ignore
            if batch.request_counts.errored == 0:  # type: ignore
                return "complete", "succeeded"
            else:
                print("Batch Request Counts", batch.request_counts)  # type: ignore
                return "complete", "failed"
        else:
            return "pending", batch.processing_status  # type: ignore
    raise Exception("No conditions apply")


def poll_waiting_batch_completion(
    batch_id: str, client_name: str, check_interval=60
) -> tuple[str, str]:
    print(f"Waiting for batch {batch_id} to complete...")

    while True:
        batch = get_batch(batch_id, client_name=client_name)
        status, state = is_batch_completed(batch, client_name=client_name)
        if status == "complete" and state == "succeeded":
            print("Batch completed successfully!")
            return status, state
        elif status == "complete" and state != "succeeded":
            print(f"Batch ended in state: {state}")
            return status, state
        else:
            print(f"Job pending. Current state: {state}. Waiting {check_interval} seconds...")
            time.sleep(check_interval)


def add_cost_to_batch_results(
    downloaded_content: str, client_name: str, model_name: str
) -> tuple[str, dict]:
    """Annotate each response line with a "cost" field (input/output token counts and
    their dollar costs, priced from BATCH_PRICE_ESTIMATE_MTOK). Thinking/reasoning
    tokens are billed as output tokens.

    Returns the re-serialized JSONL content plus a dict of costs summed across all rows,
    including a "cost_by_custom_id" breakdown mapping each row's custom_id to its cost.
    """
    prices = get_batch_prices_estimate(client_name=client_name, model_name=model_name)

    annotated_lines = []
    total_input_tokens_cost = 0.0
    total_output_tokens_cost = 0.0
    cost_by_custom_id = {}

    for line in downloaded_content.splitlines():
        if not line.strip():
            continue
        response = json.loads(line)

        input_tokens = 0
        output_tokens = 0

        if client_name == "google":
            usage = response.get("response", {}).get("usageMetadata", {})
            input_tokens = usage.get("promptTokenCount", 0)
            output_tokens = usage.get("candidatesTokenCount", 0) + usage.get(
                "thoughtsTokenCount", 0
            )

        elif client_name == "openai":
            usage = response.get("response", {}).get("body", {}).get("usage", {})
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)

        elif client_name == "anthropic":
            usage = response.get("result", {}).get("message", {}).get("usage", {})
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)

        input_tokens_cost = (input_tokens / 1_000_000) * prices["input"]
        output_tokens_cost = (output_tokens / 1_000_000) * prices["output"]

        response["cost"] = {
            "input_tokens": input_tokens,
            "input_tokens_cost": input_tokens_cost,
            "output_tokens": output_tokens,
            "output_tokens_cost": output_tokens_cost,
            "total_cost": input_tokens_cost + output_tokens_cost,
        }

        total_input_tokens_cost += input_tokens_cost
        total_output_tokens_cost += output_tokens_cost
        cost_by_custom_id[response.get("custom_id")] = response["cost"]

        annotated_lines.append(json.dumps(response))

    batch_cost_summary = {
        "total_input_tokens_cost": total_input_tokens_cost,
        "total_output_tokens_cost": total_output_tokens_cost,
        "total_cost": total_input_tokens_cost + total_output_tokens_cost,
        "cost_by_custom_id": cost_by_custom_id,
    }

    return "\n".join(annotated_lines), batch_cost_summary


def download_results(
    batch_id,
    client_name: str,
    display_name: str,
    model_name: str,
    pass_name: str = "run",
) -> Path | None:

    batch = get_batch(batch_id=batch_id, client_name=client_name)
    if batch is None:
        raise Exception(f"Batch {batch_id} from client {client_name} not found.")

    output_file = response_file_path(pass_name, display_name, client_name, model_name)

    if os.path.exists(output_file):
        print(f"File already exists at {output_file}, reading from disk...")
        return output_file

    downloaded_content = ""
    batch_info = {}

    if client_name == "google":
        batch_info = {
            "batch_id": batch.name,  # type: ignore
            "batch_metadata": batch.display_name,  # type: ignore
            "batch_created_at": (
                batch.create_time.strftime("%Y-%m-%d %H:%M:%S") if batch.create_time else None  # type: ignore
            ),
            "batch_completed_at": (
                batch.end_time.strftime("%Y-%m-%d %H:%M:%S") if batch.end_time else None  # type: ignore
            ),
        }

        if batch.dest and batch.dest.file_name:  # type: ignore
            result_resource_name = batch.dest.file_name  # type: ignore
            print(f"Downloading results from: {result_resource_name}...")
            downloaded_content = (
                get_google_client().files.download(file=result_resource_name).decode("utf-8")
            )
        else:
            print("Error: no batch output")
            return None

    if client_name == "openai":
        batch_info = {
            "batch_id": batch.id,  # type: ignore
            "batch_metadata": batch.metadata,  # type: ignore
            "batch_created_at": (
                datetime.fromtimestamp(batch.created_at).strftime("%Y-%m-%d %H:%M:%S")  # type: ignore
                if isinstance(batch.created_at, int)  # type: ignore
                else None  # type: ignore
            ),  # type: ignore
            "batch_completed_at": (
                datetime.fromtimestamp(batch.completed_at).strftime("%Y-%m-%d %H:%M:%S")  # type: ignore
                if batch.completed_at and isinstance(batch.completed_at, int)  # type: ignore
                else None
            ),  # type: ignore
        }

        if batch.output_file_id:  # type: ignore
            downloaded_content = (
                get_openai_client()
                .files.content(batch.output_file_id)  # type: ignore
                .content.decode("utf-8")  # type: ignore
            )
        else:
            if batch.error_file_id:  # type: ignore
                print("Errors:", batch.errors)  # type: ignore
                print(get_openai_client().files.content(batch.error_file_id).content.decode("utf-8"))  # type: ignore
            else:
                print("Error: no batch output")
            return None

    if client_name == "anthropic":
        batch_info = {
            "batch_id": batch.id,  # type: ignore
            "batch_metadata": display_name,  # type: ignore
            "batch_created_at": (
                batch.created_at.strftime("%Y-%m-%d %H:%M:%S")  # type: ignore
                if batch.created_at  # type: ignore
                else None
            ),
            "batch_completed_at": (
                batch.ended_at.strftime("%Y-%m-%d %H:%M:%S")  # type: ignore
                if batch.ended_at  # type: ignore
                else None
            ),
        }
        downloaded_content = "\n".join(
            [json.dumps(res.model_dump()) for res in get_anthropic_client().messages.batches.results(batch.id)]  # type: ignore
        )

    # Annotate each response row with token costs, and roll up totals into batch_info
    downloaded_content, batch_cost_summary = add_cost_to_batch_results(
        downloaded_content, client_name=client_name, model_name=model_name
    )
    batch_info.update(batch_cost_summary)

    # Make location to save output
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Write text (Defaults to UTF-8 encoding)
    output_file.write_text(downloaded_content)

    info_file = batch_file_path(
        f"info_{BATCH_KINDS[pass_name][1]}", display_name, client_name, model_name
    )

    # Write text (Defaults to UTF-8 encoding)
    info_file.write_text(json.dumps(batch_info))

    print(f"Results saved to: {output_file} | info at {info_file}")
    return output_file


def extract_output(batch_response_path: Path, client_name: str) -> dict[str, str]:
    """
    Extract custom_id and text output from batch responses.
    Returns dictionary of custom_id: text_output pairs.
    Excludes reasoning tokens - only includes text output tokens.
    """
    outputs = {}

    with open(batch_response_path, "r") as f:
        for line in f:
            if not line.strip():
                continue

            response = json.loads(line)

            if client_name == "google":  # TODO: fix to make it work with reasoning
                custom_id = response.get("custom_id")
                text_parts = []
                if "response" in response and "candidates" in response["response"]:
                    for candidate in response["response"]["candidates"]:
                        for part in candidate.get("content", {}).get("parts", []):
                            if not part.get("thought", False):
                                text_parts.append(part.get("text"))
                outputs[custom_id] = "".join(text_parts)

            elif client_name == "openai":
                custom_id = response.get("custom_id")
                text_parts = []
                if (
                    "response" in response
                    and "body" in response["response"]
                    and "output" in response["response"]["body"]
                ):
                    for output in response["response"]["body"]["output"]:
                        if output.get("type") == "message":
                            for block in output.get("content", []):
                                text_parts.append(block.get("text", ""))
                    outputs[custom_id] = "".join(text_parts)

            elif client_name == "anthropic":
                custom_id = response.get("custom_id")
                text_parts = []
                if "result" in response and "message" in response["result"]:
                    for block in response["result"]["message"].get("content", []):
                        if block.get("type") == "text":
                            text_parts.append(block.get("text", ""))
                outputs[custom_id] = "".join(text_parts)

    return outputs


# Finish reasons that mean the provider itself stopped the reply rather than the
# model finishing it -- a safety filter, a blocklist, a recitation check, or an
# explicit refusal. These are the provider saying no; a refusal written into the
# reply text is the model saying no, and is read out of the text instead.
REFUSAL_FINISH_REASONS = {
    "refusal",  # anthropic stop_reason
    "SAFETY",  # google finishReason, and the rest of this line
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "IMAGE_SAFETY",
    "RECITATION",
    "content_filter",  # openai incomplete_details.reason
}


def extract_meta(batch_response_path: Path, client_name: str) -> dict[str, dict[str, str]]:
    """Per custom_id, why the reply ended and whether the provider refused it.

        stop_reason     the provider's own finish reason, normalized to a string
        refusal_reason  non-empty when that reason -- or a refusal content block,
                        or a failed request -- says the provider declined

    A refusal recorded here is a different thing from a refusal written into the
    reply text: this one never produced an answer to parse. `triage_replies`
    looks for both.
    """
    meta: dict[str, dict[str, str]] = {}

    with open(batch_response_path, "r") as f:
        for line in f:
            if not line.strip():
                continue

            response = json.loads(line)
            custom_id = response.get("custom_id")
            stop_reason, refusal_reason = "", ""

            if client_name == "google":
                body = response.get("response") or {}
                for candidate in body.get("candidates", []):
                    stop_reason = candidate.get("finishReason") or ""
                block_reason = (body.get("promptFeedback") or {}).get("blockReason") or ""
                if block_reason:
                    refusal_reason = f"blocked: {block_reason}"
                elif response.get("error"):
                    refusal_reason = f"error: {json.dumps(response['error'])[:200]}"

            elif client_name == "openai":
                body = (response.get("response") or {}).get("body") or {}
                stop_reason = body.get("status") or ""
                incomplete = (body.get("incomplete_details") or {}).get("reason") or ""
                if incomplete:
                    stop_reason = f"{stop_reason}: {incomplete}" if stop_reason else incomplete
                for output in body.get("output", []):
                    for block in output.get("content", []):
                        if block.get("type") == "refusal":
                            refusal_reason = block.get("refusal") or "refusal"
                if not refusal_reason and (response.get("error") or body.get("error")):
                    error = response.get("error") or body.get("error")
                    refusal_reason = f"error: {json.dumps(error)[:200]}"

            elif client_name == "anthropic":
                result = response.get("result") or {}
                message = result.get("message") or {}
                stop_reason = message.get("stop_reason") or ""
                if result.get("type") not in (None, "succeeded"):
                    refusal_reason = f"{result.get('type')}: {json.dumps(result)[:200]}"

            if not refusal_reason and stop_reason.split(": ")[-1] in REFUSAL_FINISH_REASONS:
                refusal_reason = stop_reason

            meta[custom_id] = {"stop_reason": stop_reason, "refusal_reason": refusal_reason}

    return meta


def extract_reasoning(batch_response_path: Path, client_name: str) -> dict[str, str]:
    """
    Extract custom_id and reasoning/thinking output from batch responses.
    Returns dictionary of custom_id: reasoning_output pairs.
    Only includes reasoning tokens - excludes text output tokens.
    """
    reasoning = {}

    with open(batch_response_path, "r") as f:
        for line in f:
            if not line.strip():
                continue

            response = json.loads(line)

            if client_name == "google":
                custom_id = response.get("custom_id")
                thinking_parts = []
                if "response" in response and "candidates" in response["response"]:
                    for candidate in response["response"]["candidates"]:
                        for part in candidate.get("content", {}).get("parts", []):
                            if part.get("thought", False):
                                thinking_parts.append(part.get("text"))
                reasoning[custom_id] = "".join(thinking_parts)

            elif client_name == "openai":
                custom_id = response.get("custom_id")
                reasoning_parts = []
                if (
                    "response" in response
                    and "body" in response["response"]
                    and "output" in response["response"]["body"]
                ):
                    for output in response["response"]["body"]["output"]:
                        if output.get("type") == "reasoning":
                            for block in output.get("summary", []):
                                reasoning_parts.append(block.get("text", ""))
                reasoning[custom_id] = "".join(reasoning_parts)

            elif client_name == "anthropic":
                custom_id = response.get("custom_id")
                thinking_parts = []
                if "result" in response and "message" in response["result"]:
                    for block in response["result"]["message"].get("content", []):
                        if block.get("type") == "thinking":
                            thinking_parts.append(block.get("thinking", ""))
                reasoning[custom_id] = "".join(thinking_parts)

    return reasoning


def log_batch_event(event: str, **fields) -> None:
    """Log a batch event to batch_registry.jsonl with timestamp and all fields."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOGS_DIR / "batch_registry.jsonl"

    record = {
        "event": event,
        "logged_at": datetime.utcnow().isoformat() + "Z",
        **fields,
    }

    with open(log_file, "a") as f:
        f.write(json.dumps(record) + "\n")
