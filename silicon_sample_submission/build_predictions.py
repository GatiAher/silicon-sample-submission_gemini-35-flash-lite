"""Aggregate the simulation's item answers into the benchmark prediction files.

    data/interim/answers.csv
        -> predictions/<team_id>_T2_<entry>_v<n>_cells_main.csv
           predictions/<team_id>_T2_<entry>_v<n>_cells_moderator.csv
        or predictions/<team_id>_T3_<entry>_v<n>.csv

Three steps, in order:

    1. one row per simulated respondent (cell x replicate x condition), with
       the 13 scored outcomes built from the raw items exactly as clean.R
       builds them -- `funding_perceptions = 100 - funding_5`, newsletter
       1/2 -> 1/0, and the composite means
    2. condition x outcome cell means (the Tier-2 main file)
    3. condition x moderator level x outcome cell means (the moderator file)

A respondent is one demographic cell in one condition: each call is
independent, so the same cell answering `planarian` and answering `neckties`
is two respondents, not one person measured twice.

Cell means are **unweighted** over the demographic grid -- every cell counts
once, so the implied population is uniform over race x party x education
rather than census-representative. See `--help` and PIPELINE.md.

The grid varies race, party, and education only. Those three moderators are
therefore real marginals of the simulation; gender, age_band, and income are
not simulated at all, so their cells repeat the main-file condition mean --
the benchmark's sanctioned "no moderation for this group" prediction
(FAQ.md). `race` is simulated as white / non-white, so the one white level
takes the white marginal and all four non-white levels take the non-white
marginal.

Run `python -m silicon_sample_submission.build_predictions --help` for usage.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys

import pandas as pd

from silicon_sample_submission.config import INTERIM_DATA_DIR, PROJ_ROOT
from silicon_sample_submission.prompts.simulation_prompts import (
    CODEBOOK_PATH,
    OUTCOME_BLOCKS,
    load_conditions,
    load_outcome_items,
)

ANSWERS_PATH = INTERIM_DATA_DIR / "answers.csv"
PREDICTIONS_DIR = PROJ_ROOT / "predictions"
METADATA_PATH = PROJ_ROOT / "metadata.json"

# One respondent = one demographic cell, one replicate, one condition.
RESPONDENT_KEYS = ["cell_id", "replicate", "condition_slug"]

# Submitted values are rounded to match the shipped example files.
DECIMALS = 3


############################################
# Spec levels, read from the files the benchmark ships
############################################

# codebook.csv states each moderator's levels as
# "Exact submission levels: A | B | C (raw Qualtrics codes ...)".
_LEVELS_RE = re.compile(r"^Exact submission levels:\s*(.*)$")
_TRAILING_PAREN_RE = re.compile(r"\s*\([^()]*\)\s*$")

# Spec order (scripts/lib/submission_spec.R). The six moderators the Tier-2
# moderator file is scored on.
MODERATOR_NAMES = ("gender", "age_band", "race", "education", "income", "party")


def submission_levels(target_label: str) -> tuple[str, ...]:
    """The exact submission level strings for one moderator, from codebook.csv."""
    with open(CODEBOOK_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["target_label"] != target_label:
                continue
            match = _LEVELS_RE.match(row["response_options"].strip())
            if not match:
                break
            body = _TRAILING_PAREN_RE.sub("", match.group(1))
            return tuple(level.strip() for level in body.split("|") if level.strip())
    raise ValueError(f"codebook.csv has no submission levels for {target_label!r}")


def moderator_levels() -> dict[str, tuple[str, ...]]:
    """{moderator: levels} for the six scored moderators, in spec order."""
    return {name: submission_levels(name) for name in MODERATOR_NAMES}


def condition_labels() -> list[str]:
    """The 17 submitted condition labels: 'control' first, then the 16 interventions.

    load_conditions() returns 19 rows because control ships as three filler
    texts; all three carry the title 'control' and pool into one label.
    """
    labels = ["control"]
    for condition in load_conditions():
        if condition.title != "control" and condition.title not in labels:
            labels.append(condition.title)
    return labels


def outcome_labels() -> list[str]:
    """The 13 scored outcomes, alphabetical (the order the example files use)."""
    return sorted(block.target_label for block in OUTCOME_BLOCKS)


############################################
# Step 1: item answers -> respondent-level outcomes
############################################


def _trust_subscales() -> dict[str, list[str]]:
    """{subscale: [qualtrics_label, ...]} for the four trust facets.

    Derived from codebook.csv's target labels (trust_competent_1 ->
    trust_competence_1), so the grouping is never restated here.
    """
    subscales: dict[str, list[str]] = {}
    for item in load_outcome_items().values():
        match = re.fullmatch(r"(trust_(?:competence|integrity|benevolence|openness))_\d", item.target_label)
        if match:
            subscales.setdefault(match.group(1), []).append(item.qualtrics_label)
    return subscales


def _composite_items() -> dict[str, tuple[str, ...]]:
    """{outcome: raw items that average into it}, from the question sets."""
    return {block.target_label: block.item_labels for block in OUTCOME_BLOCKS}


def respondent_outcomes(answers: pd.DataFrame) -> pd.DataFrame:
    """One row per simulated respondent, carrying the 13 scored outcomes.

    Reproduces the recodes clean.R applies to a Tier-1 export: the reverse-coded
    funding item, the 1/2 -> 1/0 newsletter recode, and the composite means
    (trust_multidimensional as the mean of the four subscale means, so a
    partially missing facet cannot silently reweight the primary outcome).
    """
    missing = {"qualtrics_label", "value", *RESPONDENT_KEYS} - set(answers.columns)
    if missing:
        raise ValueError(f"answers.csv is missing columns: {sorted(missing)}")

    wide = (
        answers.pivot_table(
            index=RESPONDENT_KEYS,
            columns="qualtrics_label",
            values="value",
            aggfunc="last",
        )
        .reset_index()
    )

    def column(label: str) -> pd.Series:
        """The item's values, or an all-missing column if it never came back."""
        if label in wide.columns:
            return pd.to_numeric(wide[label], errors="coerce")
        return pd.Series(pd.NA, index=wide.index, dtype="Float64")

    def item_mean(labels) -> pd.Series:
        return pd.concat([column(label) for label in labels], axis=1).mean(axis=1)

    out = wide[RESPONDENT_KEYS].copy()

    subscales = _trust_subscales()
    facet_means = pd.concat(
        [item_mean(items).rename(name) for name, items in sorted(subscales.items())], axis=1
    )
    out["trust_multidimensional"] = facet_means.mean(axis=1)

    for outcome, items in _composite_items().items():
        if outcome == "trust_multidimensional":
            continue
        if outcome == "funding_perceptions":
            out[outcome] = 100 - column("funding_5")
        elif outcome == "newsletter_signup":
            # Raw Qualtrics coding is 1 = Yes, 2 = No; submitted as 1 / 0.
            raw = column("newsletter")
            out[outcome] = raw.map({1: 1.0, 2: 0.0})
        else:
            out[outcome] = item_mean(items)

    # Demographics and the submitted condition label travel with the respondent.
    context = ["race_code", "party", "education", "condition_title"]
    carried = (
        answers.groupby(RESPONDENT_KEYS, as_index=False)[
            [c for c in context if c in answers.columns]
        ].first()
    )
    out = out.merge(carried, on=RESPONDENT_KEYS, how="left")
    return out.rename(columns={"condition_title": "condition"})


############################################
# Step 2: respondents -> Tier-2 main cells
############################################


def _cell_means(resp: pd.DataFrame, group: list[str], outcomes: list[str]) -> pd.DataFrame:
    """Long-format group means: `group` columns + outcome + mean."""
    return (
        resp.groupby(group, dropna=False)[outcomes]
        .mean()
        .reset_index()
        .melt(id_vars=group, var_name="outcome", value_name="mean")
    )


def main_cells(resp: pd.DataFrame) -> pd.DataFrame:
    """Tier-2 main file: condition x outcome, 17 x 13 = 221 cells."""
    outcomes = outcome_labels()
    cells = _cell_means(resp, ["condition"], outcomes)
    return _order(cells, ["condition", "outcome", "mean"], outcomes)


############################################
# Step 3: respondents -> Tier-2 moderator cells
############################################

# How each simulated dimension maps onto the moderator's submission levels.
# race is simulated binary, so every non-white level takes the non-white
# marginal -- the same "no moderation within this group" prediction the
# benchmark sanctions for the moderators we do not simulate at all.
_WHITE_LEVEL = "White / Caucasian"

# Moderators the grid does not vary. Their cells repeat the main-file
# condition mean (FAQ.md: a real prediction of no moderation).
UNSIMULATED = ("gender", "age_band", "income")


def _race_cells(resp: pd.DataFrame, outcomes: list[str], levels: tuple[str, ...]) -> pd.DataFrame:
    marginal = _cell_means(resp, ["condition", "race_code"], outcomes)
    frames = []
    for level in levels:
        code = "W" if level == _WHITE_LEVEL else "N"
        part = marginal[marginal["race_code"] == code].drop(columns="race_code").copy()
        part["moderator_level"] = level
        frames.append(part)
    out = pd.concat(frames, ignore_index=True)
    out["moderator"] = "race"
    return out


def _simulated_cells(
    resp: pd.DataFrame, column: str, outcomes: list[str], levels: tuple[str, ...]
) -> pd.DataFrame:
    out = _cell_means(resp, ["condition", column], outcomes).rename(
        columns={column: "moderator_level"}
    )
    out["moderator"] = column
    return out[out["moderator_level"].isin(levels)]


def _repeated_cells(
    main: pd.DataFrame, moderator: str, levels: tuple[str, ...]
) -> pd.DataFrame:
    """Every level of an unsimulated moderator gets the condition mean."""
    frames = []
    for level in levels:
        part = main.copy()
        part["moderator"] = moderator
        part["moderator_level"] = level
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def moderator_cells(resp: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    """Tier-2 moderator file: condition x moderator level x outcome, 17 x 27 x 13."""
    outcomes = outcome_labels()
    levels = moderator_levels()
    frames = []

    for moderator, mod_levels in levels.items():
        if moderator in UNSIMULATED:
            frames.append(_repeated_cells(main, moderator, mod_levels))
        elif moderator == "race":
            frames.append(_race_cells(resp, outcomes, mod_levels))
        else:  # party, education -- simulated 1:1 against the submission levels
            frames.append(_simulated_cells(resp, moderator, outcomes, mod_levels))

    cells = pd.concat(frames, ignore_index=True)
    return _order(
        cells,
        ["condition", "moderator", "moderator_level", "outcome", "mean"],
        outcomes,
        levels,
    )


############################################
# Tier 3
############################################


def tier3_effects(main: pd.DataFrame) -> pd.DataFrame:
    """Tier-3 file: each intervention's ATE against control, 16 x 13 = 208."""
    control = (
        main[main["condition"] == "control"].set_index("outcome")["mean"].to_dict()
    )
    out = main[main["condition"] != "control"].copy()
    out["ate"] = out["mean"] - out["outcome"].map(control)
    out = out.drop(columns="mean")
    return _order(out, ["condition", "outcome", "ate"], outcome_labels())


############################################
# Ordering, validation, output
############################################


def _order(
    cells: pd.DataFrame,
    columns: list[str],
    outcomes: list[str],
    levels: dict[str, tuple[str, ...]] | None = None,
) -> pd.DataFrame:
    """Sort into spec order and keep only the submitted columns."""
    conditions = [c for c in condition_labels() if c in set(cells["condition"])]
    sort_keys = {
        "condition": pd.CategoricalDtype(conditions, ordered=True),
        "outcome": pd.CategoricalDtype(outcomes, ordered=True),
    }
    if levels is not None:
        sort_keys["moderator"] = pd.CategoricalDtype(list(levels), ordered=True)

    out = cells.copy()
    for column, dtype in sort_keys.items():
        if column in out.columns:
            out[column] = out[column].astype(dtype)

    by = list(columns[:-1])
    if levels is not None:
        # "Other" is a level of gender, race and party alike, so a level only
        # sorts within its own moderator.
        rank = {
            (moderator, level): i
            for moderator, mod_levels in levels.items()
            for i, level in enumerate(mod_levels)
        }
        out["_rank"] = [
            rank[(moderator, level)]
            for moderator, level in zip(out["moderator"], out["moderator_level"])
        ]
        by = [("_rank" if c == "moderator_level" else c) for c in by]

    out = out.sort_values(by).reset_index(drop=True)
    value = columns[-1]
    out[value] = out[value].round(DECIMALS)
    return out[columns].astype({c: "object" for c in columns[:-1]})


# Per-outcome value ranges the validator enforces on Tier-2 cell means.
def _range_for(outcome: str) -> tuple[float, float]:
    if outcome == "newsletter_signup":
        return (0.0, 1.0)
    if outcome == "donation_ams":
        return (0.0, 10.0)
    return (0.0, 100.0)


def validate(cells: pd.DataFrame, value: str, expected: int, name: str) -> None:
    """Fail loudly on the three things `make check` fails on: cells, NAs, dupes."""
    keys = [c for c in cells.columns if c != value]
    problems = []

    n_na = int(cells[value].isna().sum())
    if n_na:
        sample = cells[cells[value].isna()].head(3).to_dict("records")
        problems.append(f"{n_na} missing value(s), e.g. {sample}")

    n_dup = int(cells.duplicated(subset=keys).sum())
    if n_dup:
        problems.append(f"{n_dup} duplicate cell(s)")

    if len(cells) != expected:
        problems.append(f"{len(cells)} cells, expected {expected}")

    if value == "mean":
        for outcome in cells["outcome"].unique():
            low, high = _range_for(outcome)
            values = cells.loc[cells["outcome"] == outcome, value].dropna()
            n_bad = int(((values < low) | (values > high)).sum())
            if n_bad:
                problems.append(f"{n_bad} {outcome} value(s) outside [{low}, {high}]")

    if problems:
        print(f"\nERROR: {name} is not submittable:")
        for problem in problems:
            print(f"  - {problem}")
        sys.exit(1)


def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        print(f"Error: {METADATA_PATH} not found")
        sys.exit(1)
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def output_paths(tier: int, team_id: str, entry: str, version: int) -> list[Path]:
    stem = f"{team_id}_T{tier}_{entry}_v{version}"
    if tier == 2:
        return [
            PREDICTIONS_DIR / f"{stem}_cells_main.csv",
            PREDICTIONS_DIR / f"{stem}_cells_moderator.csv",
        ]
    return [PREDICTIONS_DIR / f"{stem}.csv"]


############################################
# Driver
############################################


def select_client(answers: pd.DataFrame, client: str | None) -> pd.DataFrame:
    """Keep one model's answers.

    answers.csv accumulates across runs and is keyed by client, so it can hold
    several models at once. A submission is one model's predictions: pooling
    them would average three different simulations into one cell mean without
    saying so, hence the refusal rather than a default.
    """
    if "client" not in answers.columns:
        return answers

    clients = sorted(answers["client"].dropna().unique())
    if client is not None:
        if client not in clients:
            print(f"Error: no answers for client {client!r}; have {clients}")
            sys.exit(1)
        return answers[answers["client"] == client]

    if len(clients) > 1:
        print(
            f"Error: {ANSWERS_PATH.name} holds answers from {len(clients)} clients "
            f"({', '.join(clients)}).\n"
            f"       A submission is one model, so pick one: --client {clients[0]}"
        )
        sys.exit(1)
    return answers


def build(
    answers_path: Path,
    tier: int,
    team_id: str,
    entry: str,
    version: int,
    client: str | None = None,
) -> list[Path]:
    if not answers_path.exists():
        print(
            f"Error: {answers_path} not found.\n"
            f"       Run the simulation first: make simulate"
        )
        sys.exit(1)

    answers = select_client(pd.read_csv(answers_path), client)
    resp = respondent_outcomes(answers)

    n_conditions = resp["condition"].nunique()
    print(f"Read {len(answers)} item answers -> {len(resp)} respondents")
    print(f"  conditions: {n_conditions} of 17    cells: {resp['cell_id'].nunique()}")
    per_condition = resp.groupby("condition").size()
    print(f"  respondents per condition: min {per_condition.min()}, max {per_condition.max()}")

    unparsed = resp[outcome_labels()].isna().sum().sum()
    if unparsed:
        print(f"  WARNING: {unparsed} respondent-outcome value(s) are missing (unparsed answers)")

    main = main_cells(resp)
    n_outcomes = len(outcome_labels())
    paths = output_paths(tier, team_id, entry, version)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    if tier == 2:
        validate(main, "mean", 17 * n_outcomes, "Tier-2 main file")
        mods = moderator_cells(resp, main)
        n_levels = sum(len(levels) for levels in moderator_levels().values())
        validate(mods, "mean", 17 * n_levels * n_outcomes, "Tier-2 moderator file")
        frames = [main, mods]
    else:
        validate(main, "mean", 17 * n_outcomes, "condition cell means")
        effects = tier3_effects(main)
        validate(effects, "ate", 16 * n_outcomes, "Tier-3 file")
        frames = [effects]

    for frame, path in zip(frames, paths):
        frame.to_csv(path, index=False)
        print(f"Wrote {len(frame)} cells -> {path.relative_to(PROJ_ROOT)}")

    print("\nNext: make manifest   (fingerprints these into metadata.json)")
    print("      make check      (validates the submission)")
    return paths


def main() -> None:
    metadata = load_metadata()
    parser = argparse.ArgumentParser(
        description="Aggregate answers.csv into the Tier-2 / Tier-3 prediction files",
        epilog=(
            "Cell means are unweighted over the demographic grid: every cell counts "
            "once, so the implied population is uniform over race x party x education. "
            "gender, age_band and income are not simulated, so their moderator cells "
            "repeat the condition mean (a prediction of no moderation)."
        ),
    )
    parser.add_argument(
        "--answers", type=Path, default=ANSWERS_PATH, help=f"default: {ANSWERS_PATH}"
    )
    parser.add_argument(
        "--tier",
        type=int,
        choices=(2, 3),
        default=int(metadata.get("tier", 2)),
        help="submission tier (default: metadata.json's tier)",
    )
    parser.add_argument(
        "--team-id",
        default=metadata.get("team_id", "example"),
        help="default: metadata.json's team_id",
    )
    parser.add_argument(
        "--entry",
        default=metadata.get("entry", "primary"),
        help="primary | secondary-k (default: metadata.json's entry)",
    )
    parser.add_argument(
        "--version", type=int, default=1, help="the v<n> counter in the file name (default: 1)"
    )
    parser.add_argument(
        "--client",
        default=None,
        help="which model's answers to submit, when answers.csv holds more than one",
    )
    args = parser.parse_args()

    if args.tier not in (2, 3):
        print("Error: this builder writes Tier 2 or Tier 3; Tier 1 goes through `make clean`")
        sys.exit(1)

    build(args.answers, args.tier, args.team_id, args.entry, args.version, args.client)


if __name__ == "__main__":
    main()
