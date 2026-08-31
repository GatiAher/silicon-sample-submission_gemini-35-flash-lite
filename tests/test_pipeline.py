"""Guard the contracts between the Python pipeline and the shipped R engine.

Everything here runs offline. The point is that the parts which are only
checked at deposit time — the schema `clean.R` expects, the exact spec labels,
the item list — fail loudly in CI instead of after a batch run has been paid for.
"""

import csv
import re

import pandas as pd
import pytest

from silicon_sample_submission import build_predictions as bp
from silicon_sample_submission.config import PROJ_ROOT
from silicon_sample_submission.llm_batch import CUSTOM_ID_PATTERN, validate_df_input
from silicon_sample_submission.prompts import simulation_prompts as sp
from silicon_sample_submission import run_batch_pipeline as rb
from silicon_sample_submission.run_batch_pipeline import (
    BLOCK_IDS,
    build_prompt_frame,
    build_row_key,
    parse_row_key,
    resolve_blocks,
)

############################################
# The item list, and how it maps onto question sets
############################################


def test_codebook_yields_the_44_scored_items():
    items = sp.load_outcome_items()
    assert len(items) == 44
    assert "trust_competent_1" in items
    # Demographics are asked pre-treatment and are not outcomes.
    assert "gender" not in items and "party" not in items


def test_blocks_partition_every_item_exactly_once():
    items = sp.load_outcome_items()
    covered = [label for block in sp.OUTCOME_BLOCKS for label in block.item_labels]

    assert len(sp.OUTCOME_BLOCKS) == 13
    assert len(covered) == len(set(covered)), "an item appears in two blocks"
    assert set(covered) == set(items), "blocks do not cover the codebook items exactly"


def test_block_target_labels_exist_in_the_codebook():
    """Every block names a variable the submission schema actually scores."""
    with open(PROJ_ROOT / "codebook.csv", newline="", encoding="utf-8") as f:
        target_labels = {row["target_label"] for row in csv.DictReader(f)}

    for block in sp.OUTCOME_BLOCKS:
        assert block.target_label in target_labels, block.block_id


def test_block_ids_are_unique_and_key_safe():
    ids = [block.block_id for block in sp.OUTCOME_BLOCKS]
    assert len(set(ids)) == len(ids)
    # Underscores would break parse_row_key, which splits on them.
    assert all("_" not in block_id for block_id in ids)


def test_subheads_name_items_of_their_own_block():
    for block in sp.OUTCOME_BLOCKS:
        for label, _ in block.subheads:
            assert label in block.item_labels, (block.block_id, label)


############################################
# Answer labels
############################################


def test_answer_labels_drop_the_qualtrics_suffix_without_colliding():
    labels = sp.answer_labels()
    assert labels["trust_competent_1"] == "trust_competent"
    assert labels["policy_specific_1_1"] == "policy_specific_1"
    assert labels["concern_1_1"] == "concern_1"
    # Items that never carried the suffix are untouched.
    assert labels["donation"] == "donation"
    assert labels["funding_5"] == "funding_5"
    # The whole point of stripping: the shown label must still be unique.
    assert len(set(labels.values())) == len(labels)


def test_answer_labels_round_trip():
    inverse = sp.labels_by_answer_label()
    assert inverse["trust_competent"] == "trust_competent_1"
    assert {inverse[shown] for shown in sp.answer_labels().values()} == set(sp.load_outcome_items())


############################################
# Rendered prompts
############################################


@pytest.mark.parametrize("block", sp.OUTCOME_BLOCKS, ids=lambda b: b.block_id)
def test_every_block_names_each_of_its_items_once(block):
    rendered = sp.render_question_block(block)
    labels = sp.answer_labels()
    for label in block.item_labels:
        assert f"[{labels[label]} ·" in rendered


@pytest.mark.parametrize("block", sp.OUTCOME_BLOCKS, ids=lambda b: b.block_id)
def test_prompts_leave_no_placeholder_unfilled(block):
    system = sp.build_system_prompt(block)
    user = sp.build_user_prompt(sp.cell_demographics_block("W", 1, 4), "Some survey text.", block)

    assert "[answer_instruction]" not in system and "[answer_lines]" not in system
    for placeholder in ("[demographic_information]", "[article]", "[question_list]"):
        assert placeholder not in user
    assert "[closing_instruction]" not in user


@pytest.mark.parametrize("block", sp.OUTCOME_BLOCKS, ids=lambda b: b.block_id)
def test_expected_format_lists_one_answer_line_per_item(block):
    lines = sp.render_answer_lines(block).splitlines()
    assert len(lines) == block.n_items
    assert all(line.endswith("/>") for line in lines)


def test_qualtrics_suffix_never_reaches_the_respondent():
    """The prompt asks for the stem; a stray `_1` invites an off-by-one answer."""
    for block in sp.OUTCOME_BLOCKS:
        rendered = sp.render_question_block(block) + sp.render_answer_lines(block)
        for label in block.item_labels:
            if label.endswith("_1"):
                assert label not in rendered, label


def test_the_survey_text_lands_in_the_user_prompt():
    user = sp.build_user_prompt(
        sp.cell_demographics_block("W", 1, 4), "The wealthiest 10%.", sp.BLOCKS_BY_ID["trustmd"]
    )
    assert "**Survey Text:**\nThe wealthiest 10%." in user
    assert "How incompetent or competent are most climate scientists?" in user


def test_cleaning_annotations_do_not_reach_the_respondent():
    """codebook.csv annotates two items with cleaning notes; those are ours, not theirs."""
    assert "reverse-coded in cleaning" not in sp.render_question_block(sp.BLOCKS_BY_ID["fund"])
    assert "recoded 1/0 in cleaning" not in sp.render_question_block(sp.BLOCKS_BY_ID["news"])


def test_item_text_containing_clean_is_left_alone():
    rendered = sp.render_question_block(sp.BLOCKS_BY_ID["polspec"])
    assert "keep waterways and oceans clean" in rendered


def test_newsletter_block_carries_its_offer_page():
    """The signup item is unanswerable without the page shown just before it."""
    rendered = sp.render_question_block(sp.BLOCKS_BY_ID["news"])
    assert "Talking Climate" in rendered
    assert "subscribe to the newsletter by climate scientist Katharine Hayhoe" in rendered


def test_answer_instructions_match_the_question_set_scale():
    assert "0–100" in sp.answer_instruction(sp.BLOCKS_BY_ID["trustmd"])
    assert "$0–$10" in sp.answer_instruction(sp.BLOCKS_BY_ID["donate"])
    assert "Yes or No" in sp.answer_instruction(sp.BLOCKS_BY_ID["news"])
    # The two non-slider sets must not inherit the 0-100 wording, in either
    # the system prompt's instruction or the user prompt's closing line.
    for block_id in ("donate", "news"):
        block = sp.BLOCKS_BY_ID[block_id]
        assert "0–100" not in sp.answer_instruction(block)
        assert "number" not in sp.closing_instruction(block)


def test_single_item_sets_ask_in_the_singular():
    assert "Answer the question with a number" in sp.answer_instruction(sp.BLOCKS_BY_ID["belief"])
    assert "Answer each question" in sp.answer_instruction(sp.BLOCKS_BY_ID["concern"])


############################################
# Conditions
############################################


def test_all_19_conditions_resolve_to_a_stimulus():
    conditions = sp.load_conditions()
    assert len(conditions) == 19
    assert sum(1 for c in conditions if c.title == "control") == 3
    assert len({c.title for c in conditions}) == 17  # 16 interventions + "control"

    for condition in conditions:
        assert condition.text.strip(), condition.code_name


def test_condition_slugs_are_unique_and_key_safe():
    slugs = [condition.slug for condition in sp.load_conditions()]
    assert len(set(slugs)) == len(slugs)
    # Underscores would break parse_row_key, which splits on them.
    assert all("_" not in slug and slug.isalpha() for slug in slugs)


def test_multi_pair_code_names_are_not_split():
    """Semicolons are part of the code name; only the slug is derived from it."""
    by_slug = sp.conditions_by_slug()
    assert by_slug["gibbon"].code_name == "giant gibbon; brick bobcat"
    assert by_slug["gibbon"].title == "Corporate reliance"


def test_state_adaptive_arm_is_not_fed_verbatim():
    """questionnaire.txt says explicitly not to send this whole block.

    Our respondents have no home state, so they get the "Prefer not to say"
    path: the generic intro plus Case 4 -- and none of the case-assignment
    scaffolding, state list, or reference notes.
    """
    text = sp.conditions_by_slug()["planarian"].text
    assert "Improving Warnings for Extreme Weather Before It Strikes" in text
    assert "STIMULUS CASE ASSIGNMENT LOGIC" not in text
    assert "Prefer not to say" not in text
    assert "not displayed to participants" not in text
    assert "Case 1" not in text


############################################
# Row keys
############################################


def test_row_keys_round_trip():
    key = build_row_key("anthropic", "W_R_e4", 1, "planarian", "trustmd")
    assert key == "W_R_e4_R1_planarian_trustmd_A"
    assert parse_row_key(key) == {
        "cell_id": "W_R_e4",
        "replicate": 1,
        "condition_slug": "planarian",
        "block_id": "trustmd",
    }


def test_every_possible_row_key_is_a_valid_custom_id():
    """The longest key the grid can produce must still fit Anthropic's 64 chars."""
    longest_slug = max((c.slug for c in sp.load_conditions()), key=len)
    longest_block = max((b.block_id for b in sp.OUTCOME_BLOCKS), key=len)

    key = build_row_key("anthropic", sp.make_cell_id("W", 1, 6), 99, longest_slug, longest_block)
    assert CUSTOM_ID_PATTERN.match(key), key


@pytest.mark.parametrize("key", ["W_R_e4_planarian_trustmd_A", "nonsense", "W_R_e4_X1_p_t_A"])
def test_parse_row_key_rejects_malformed_keys(key):
    with pytest.raises(ValueError, match="Unrecognized row key"):
        parse_row_key(key)


############################################
# Question-set selection
############################################


def test_resolve_blocks_accepts_all_single_and_list():
    assert resolve_blocks("all") == BLOCK_IDS
    assert resolve_blocks(None) == BLOCK_IDS
    assert resolve_blocks("trustmd") == ["trustmd"]
    # Order in the argument is ignored; question sets keep codebook order.
    assert resolve_blocks("concern,trustmd") == ["trustmd", "concern"]


@pytest.mark.parametrize("argument", ["bogus", "trustmd,bogus", ""])
def test_resolve_blocks_rejects_bad_input(argument):
    with pytest.raises(SystemExit):
        resolve_blocks(argument)


############################################
# The prompt table
############################################


def _cells():
    return pd.DataFrame(
        [
            {
                "cell_id": "W_R_e2",
                "race_code": "W",
                "race": "white",
                "party_code": 1,
                "party": "Republican",
                "education_code": 2,
                "education": "High school diploma / GED",
            }
        ]
    )


def test_prompt_frame_is_one_row_per_cell_replicate_condition_question_set():
    frame = build_prompt_frame(_cells(), ["planarian", "gibbon"], ["trustmd", "news"], 2, "openai")
    assert len(frame) == 1 * 2 * 2 * 2
    assert frame["key"].is_unique
    assert validate_df_input(frame)


def test_prompt_frame_records_what_was_asked_alongside_the_prompts():
    frame = build_prompt_frame(_cells(), ["gibbon"], ["trustmd"], 1, "anthropic")
    row = frame.iloc[0]

    assert row["key"] == "W_R_e2_R1_gibbon_trustmd_A"
    assert row["party"] == "Republican"
    assert row["education"] == "High school diploma / GED"
    assert row["education_description"] == "Finished high school and started working"
    assert row["condition_title"] == "Corporate reliance"
    assert row["target_label"] == "trust_multidimensional"
    assert row["answer_label_list"].startswith("trust_competent,trust_intelligent")
    assert "- Finished high school and started working" in row["user_prompt"]
    assert "trust_competent. <number/>" in row["system_prompt"]


############################################
# Batch input validation
############################################


def _frame(keys):
    return pd.DataFrame(
        {"key": keys, "system_prompt": ["s"] * len(keys), "user_prompt": ["u"] * len(keys)}
    )


def test_validate_df_input_accepts_well_formed_rows():
    assert validate_df_input(_frame(["W_R_e4_R1_gibbon_trustmd_A", "N_D_e2_R1_gibbon_trustmd_A"]))


def test_validate_df_input_rejects_duplicate_keys():
    """A duplicate custom_id succeeds at the provider and silently loses a response."""
    with pytest.raises(ValueError, match="duplicate key"):
        validate_df_input(_frame(["W_R_e4_R1_gibbon_trustmd_A"] * 2))


@pytest.mark.parametrize("key", ["has spaces", "has/slash", "x" * 65])
def test_validate_df_input_rejects_invalid_custom_ids(key):
    with pytest.raises(ValueError, match="not valid custom_ids"):
        validate_df_input(_frame([key]))


############################################
# Demographic grid
############################################


def test_grid_is_48_cells_with_unique_ids():
    from itertools import product

    combinations = list(product(sp.RACES, sp.PARTIES, sp.EDUCATION))
    assert len(combinations) == 48

    ids = [sp.make_cell_id(*combination) for combination in combinations]
    assert len(set(ids)) == 48
    # Exactly three underscore-joined tokens, which parse_row_key relies on.
    assert all(len(cell_id.split("_")) == 3 for cell_id in ids)


def test_levels_match_the_codebook_submission_strings():
    with open(PROJ_ROOT / "codebook.csv", newline="", encoding="utf-8") as f:
        options = {row["target_label"]: row["response_options"] for row in csv.DictReader(f)}

    for level in sp.PARTIES.values():
        assert level in options["party"], level
    for level in sp.EDUCATION.values():
        assert level in options["education"], level


def test_every_education_level_has_a_person_facing_description():
    """The prompt says what someone did; the codebook string names a credential."""
    assert set(sp.EDUCATION_DESCRIPTIONS) == set(sp.EDUCATION)
    assert sp.EDUCATION_DESCRIPTIONS[4] == "Has a four-year college degree"


def test_demographics_block_names_the_cell_and_the_age_floor():
    block = sp.cell_demographics_block("W", 1, 2)
    assert block == (
        "- white\n- Republican\n- Finished high school and started working\n- 18 years or older"
    )


############################################
# Building the submission files from answers.csv
#
# The R validator is what actually gates a deposit, but it needs R installed
# and a fingerprinted metadata.json. These tests pin the same rules — the exact
# spec labels, the full grid, no NAs, no duplicates — against the spec file
# itself, so a wrong label fails here rather than at deposit time.
############################################

_SPEC_PATH = PROJ_ROOT / "scripts" / "lib" / "submission_spec.R"


def _spec_strings(block_name: str) -> list[str]:
    """The quoted strings of one `<name> <- c(...)` vector in submission_spec.R."""
    spec = _SPEC_PATH.read_text(encoding="utf-8")
    body = re.search(rf"\b{block_name} <- c\((.*?)\n  \)", spec, re.S).group(1)
    return re.findall(r'"([^"]*)"', body)


def _spec_moderators() -> dict[str, list[str]]:
    spec = _SPEC_PATH.read_text(encoding="utf-8")
    body = re.search(r"moderators <- list\((.*?)\n  \)\n", spec, re.S).group(1)
    return {
        m.group(1): re.findall(r'"([^"]*)"', m.group(2))
        for m in re.finditer(r"(\w+)\s*=\s*c\((.*?)\)", body, re.S)
    }


def _answers(pairs, **overrides) -> pd.DataFrame:
    """A one-respondent answers.csv frame carrying the given raw items."""
    row = dict(
        cell_id="W_R_e4",
        replicate=1,
        condition_slug="planarian",
        condition_title="Extreme weather predictions",
        race_code="W",
        party="Republican",
        education="Bachelor's degree",
    )
    row.update(overrides)
    return pd.DataFrame([{**row, "qualtrics_label": k, "value": v} for k, v in pairs])


@pytest.fixture(scope="module")
def full_grid_answers() -> pd.DataFrame:
    """Every cell x condition x item answered, so the full grid is covered."""
    cells = pd.read_csv(PROJ_ROOT / "data" / "starter" / "demographic_cells.csv")
    rows = []
    for n, cell in enumerate(cells.itertuples(index=False)):
        for condition in sp.load_conditions():
            for block in sp.OUTCOME_BLOCKS:
                for label in block.item_labels:
                    # The yes/no item's raw coding is 1 = Yes, 2 = No — never 0.
                    low = 1 if block.answer_kind == "yesno" else 0
                    high = {"dollars": 10, "yesno": 2}.get(block.answer_kind, 100)
                    rows.append(
                        dict(
                            cell_id=cell.cell_id,
                            replicate=1,
                            condition_slug=condition.slug,
                            condition_title=condition.title,
                            race_code=cell.race_code,
                            party=cell.party,
                            education=cell.education,
                            qualtrics_label=label,
                            # Vary by cell so the marginals are not all identical.
                            value=low + (n * 7 + len(label)) % (high - low + 1),
                        )
                    )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def built(full_grid_answers):
    resp = bp.respondent_outcomes(full_grid_answers)
    main = bp.main_cells(resp)
    return resp, main, bp.moderator_cells(resp, main), bp.tier3_effects(main)


def test_spec_labels_come_from_the_shipped_files_not_a_hardcoded_list():
    assert bp.condition_labels() == ["control"] + _spec_strings("interventions") or set(
        bp.condition_labels()
    ) == {"control", *_spec_strings("interventions")}
    assert sorted(bp.outcome_labels()) == sorted(_spec_strings("outcomes"))
    assert {k: list(v) for k, v in bp.moderator_levels().items()} == _spec_moderators()


def test_answers_are_keyed_by_client_so_one_model_cannot_erase_another():
    """Two models answering the same item are two answers, not a rewrite of one."""
    from silicon_sample_submission.run_batch_pipeline import ANSWERS_TABLE

    _, id_columns = ANSWERS_TABLE
    assert "client" in id_columns


def test_a_submission_refuses_to_pool_two_models(monkeypatch):
    """Averaging three simulations into one cell mean has to be a deliberate choice."""
    answers = pd.DataFrame(
        {"client": ["anthropic", "google"], "cell_id": ["W_R_e4"] * 2, "value": [1, 2]}
    )

    with pytest.raises(SystemExit):
        bp.select_client(answers, None)

    picked = bp.select_client(answers, "google")
    assert list(picked["client"]) == ["google"]

    # One model in the file needs no choice, and neither does an older file
    # written before the column existed.
    one = answers[answers["client"] == "google"]
    assert len(bp.select_client(one, None)) == 1
    assert len(bp.select_client(one.drop(columns="client"), None)) == 1


def test_funding_perceptions_is_reverse_coded():
    """clean.R: funding_perceptions = 100 - funding_5."""
    resp = bp.respondent_outcomes(_answers([("funding_5", 30)]))
    assert resp["funding_perceptions"].iloc[0] == 70


def test_newsletter_signup_recodes_the_raw_qualtrics_coding():
    """Raw 1 = Yes, 2 = No; submitted as 1 / 0."""
    assert bp.respondent_outcomes(_answers([("newsletter", 1)]))["newsletter_signup"].iloc[0] == 1
    assert bp.respondent_outcomes(_answers([("newsletter", 2)]))["newsletter_signup"].iloc[0] == 0


def test_trust_multidimensional_is_the_mean_of_the_four_facet_means():
    """Not the grand mean of 12 items — a missing item must not reweight a facet."""
    facets = {"competent": 90, "intelligent": 90, "qualified": 90,
              "honest": 0, "ethical": 0, "sincere": 0,
              "concerned": 60, "improve": 60, "considerate": 60,
              "feedback": 30, "transparent": 30, "attention": 30}
    resp = bp.respondent_outcomes(_answers([(f"trust_{k}_1", v) for k, v in facets.items()]))
    assert resp["trust_multidimensional"].iloc[0] == pytest.approx(45.0)


def test_a_respondent_is_one_cell_in_one_condition(full_grid_answers):
    """Each call is independent, so the same cell in two conditions is two people."""
    resp = bp.respondent_outcomes(full_grid_answers)
    assert len(resp) == 48 * len(sp.load_conditions())
    # The three control fillers pool into the single label the benchmark scores.
    assert (resp["condition"] == "control").sum() == 48 * 3


def test_tier2_main_file_covers_the_full_grid_exactly_once(built):
    _, main, _, _ = built
    assert list(main.columns) == ["condition", "outcome", "mean"]
    assert len(main) == 17 * 13
    assert not main["mean"].isna().any()
    assert not main.duplicated(subset=["condition", "outcome"]).any()


def test_tier2_moderator_file_covers_the_full_grid_exactly_once(built):
    _, _, mods, _ = built
    assert list(mods.columns) == ["condition", "moderator", "moderator_level", "outcome", "mean"]
    assert len(mods) == 17 * 27 * 13
    assert not mods["mean"].isna().any()
    keys = ["condition", "moderator", "moderator_level", "outcome"]
    assert not mods.duplicated(subset=keys).any()
    pairs = {(m, level) for m, levels in bp.moderator_levels().items() for level in levels}
    assert set(zip(mods["moderator"], mods["moderator_level"])) == pairs


@pytest.mark.parametrize("moderator", bp.UNSIMULATED)
def test_unsimulated_moderators_repeat_the_condition_mean(built, moderator):
    """The grid varies race/party/education only; the rest predict no moderation."""
    _, main, mods, _ = built
    expected = main.set_index(["condition", "outcome"])["mean"]
    sub = mods[mods["moderator"] == moderator]
    got = sub.set_index(["condition", "outcome"])["mean"]
    assert (got == expected.reindex(got.index)).all()


def test_binary_race_fans_out_to_the_four_non_white_levels(built):
    _, _, mods, _ = built
    race = mods[mods["moderator"] == "race"]
    by_level = {
        level: frame.set_index(["condition", "outcome"])["mean"]
        for level, frame in race.groupby("moderator_level", observed=True)
    }
    non_white = [lvl for lvl in bp.moderator_levels()["race"] if lvl != bp._WHITE_LEVEL]
    first = by_level[non_white[0]]
    for level in non_white[1:]:
        assert (by_level[level] == first.reindex(by_level[level].index)).all()
    # ...and the white marginal is a real, separately computed one.
    white = by_level[bp._WHITE_LEVEL]
    assert not (white == first.reindex(white.index)).all()


def test_simulated_moderators_are_real_marginals(built):
    """party and education are simulated, so their levels must actually differ."""
    _, _, mods, _ = built
    for moderator in ("party", "education"):
        sub = mods[mods["moderator"] == moderator]
        spread = sub.groupby(["condition", "outcome"], observed=True)["mean"].nunique()
        assert spread.max() > 1, moderator


def test_tier3_is_the_intervention_minus_control(built):
    _, main, _, effects = built
    assert list(effects.columns) == ["condition", "outcome", "ate"]
    assert len(effects) == 16 * 13
    assert "control" not in set(effects["condition"])
    cells = main.set_index(["condition", "outcome"])["mean"]
    row = effects.iloc[0]
    expected = cells[(row["condition"], row["outcome"])] - cells[("control", row["outcome"])]
    assert row["ate"] == pytest.approx(expected, abs=1e-3)


def test_cell_means_respect_each_outcomes_native_scale(built):
    """newsletter_signup is a 0-1 proportion, donation_ams 0-10, the rest 0-100."""
    _, main, mods, _ = built
    for frame in (main, mods):
        for outcome, group in frame.groupby("outcome", observed=True):
            low, high = bp._range_for(outcome)
            assert group["mean"].between(low, high).all(), outcome


def test_validate_rejects_a_grid_with_a_hole(built):
    _, main, _, _ = built
    with pytest.raises(SystemExit):
        bp.validate(main.iloc[:-1], "mean", 17 * 13, "short file")


############################################
# What a retry pass replaces
############################################
#
# `run_retry_batch` re-asks a question set a run left unanswered. What comes back
# is a whole new reply to that set, and it replaces the whole set: one
# respondent's answers to one question set have to come from one call, so the
# recovered item is never spliced into the original reply.


@pytest.fixture
def answers_table(tmp_path, monkeypatch):
    """`upsert_interim` writing answers.csv into a temporary directory."""
    monkeypatch.setattr(rb, "INTERIM_DATA_DIR", tmp_path)

    def upsert(rows):
        frame = pd.DataFrame(
            rows,
            columns=[
                "client",
                "cell_id",
                "replicate",
                "condition_slug",
                "qualtrics_label",
                "value",
            ],
        )
        rb.upsert_interim(rb.ANSWERS_TABLE, frame)
        table = pd.read_csv(tmp_path / "answers.csv")
        return dict(zip(table["qualtrics_label"], table["value"]))

    return upsert


def a_set(*values):
    """One question set's answers, item i taking values[i]."""
    return [
        ["anthropic", "W_R_e4", 1, "jaguar", f"trust_{i}_1", value]
        for i, value in enumerate(values, start=1)
    ]


def test_a_retry_replaces_every_item_of_the_question_set(answers_table):
    answers_table(a_set(70, None, 55))
    # The retry recovers item 2 and moves the other two: it is a fresh reply, and
    # all three of its answers are the ones that count.
    assert answers_table(a_set(64, 80, 51)) == {
        "trust_1_1": 64,
        "trust_2_1": 80,
        "trust_3_1": 51,
    }


def test_a_retry_that_comes_back_worse_is_still_what_stands(answers_table):
    """The cost of replacing the set: a second reply can lose an item the first had.

    Better than a set no model gave -- and `triage_replies` surfaces it again.
    """
    answers_table(a_set(70, None, 55))
    kept = answers_table(a_set(64, 80, None))
    assert (kept["trust_1_1"], kept["trust_2_1"]) == (64, 80)
    # The 55 the run had for item 3 is gone, not carried over.
    assert pd.isna(kept["trust_3_1"])
