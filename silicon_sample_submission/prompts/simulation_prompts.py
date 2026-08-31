"""Prompts for the one-stage silicon-respondent simulation.

One call per demographic cell x condition x question set. The call carries
everything the simulated respondent needs: who they are, the survey text they
read, and the questions they answer. Nothing carries across calls.

    system prompt  the task, and the exact answer format for this question set
    user prompt    demographics, the condition's survey text, the questions

Question sets are the 13 constructs in `OUTCOME_BLOCKS`, which together cover
the 44 scored items exactly once. Item wording, condition texts, and the
newsletter offer page are read from the files the benchmark ships
(codebook.csv, survey/questionnaire.txt, survey/condition_codenames.csv)
rather than duplicated here.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
import re

from silicon_sample_submission.config import PROJ_ROOT

CODEBOOK_PATH = PROJ_ROOT / "codebook.csv"
QUESTIONNAIRE_PATH = PROJ_ROOT / "survey" / "questionnaire.txt"
CODENAMES_PATH = PROJ_ROOT / "survey" / "condition_codenames.csv"

############################################
# Demographic levels
#
# `RACES`, `PARTIES` and `EDUCATION` are the exact submission strings from
# codebook.csv, so the starter grid, the interim tables, and any later export
# all agree. See `notebooks/create_starter.ipynb`.
############################################

RACES = {"W": "white", "N": "non-white"}

PARTIES = {1: "Republican", 2: "Democrat", 3: "Independent", 4: "Other"}
PARTY_CODES = {1: "R", 2: "D", 3: "I", 4: "O"}

EDUCATION = {
    1: "Less than high school",
    2: "High school diploma / GED",
    3: "Some college or Associate's degree",
    4: "Bachelor's degree",
    5: "Master's degree / Professional degree",
    6: "Doctorate degree / Ph.D.",
}

# The codebook strings name credentials; a person describes themselves by what
# they did. Same six levels, said the way the simulated person would say it.
EDUCATION_DESCRIPTIONS = {
    1: "Did not finish high school",
    2: "Finished high school and started working",
    3: "Took some college classes or earned a two-year degree",
    4: "Has a four-year college degree",
    5: "Has an advanced degree in a profession or a field of study",
    6: "Has a doctorate and works in or around research",
}


def make_cell_id(race_code: str, party_code: int, education_code: int) -> str:
    """Short, key-safe id for one demographic cell, e.g. 'W_R_e4'."""
    return f"{race_code}_{PARTY_CODES[party_code]}_e{education_code}"


def cell_demographics_block(race_code: str, party_code: int, education_code: int) -> str:
    """The demographic bullets spliced into the user prompt."""
    return "\n".join(
        [
            f"- {RACES[race_code]}",
            f"- {PARTIES[party_code]}",
            f"- {EDUCATION_DESCRIPTIONS[education_code]}",
            "- 18 years or older",
        ]
    )


############################################
# Outcome items (codebook.csv) and the 13 question sets
############################################

# codebook.csv section A also carries the six demographic/moderator rows; they
# are asked before treatment and are not outcomes, so they are dropped.
_DEMOGRAPHIC_LABELS = {"gender", "year_birth", "race", "education", "income", "party"}

_MEASURED_SECTION = "A. Measured items"


@dataclass(frozen=True)
class OutcomeItem:
    qualtrics_label: str
    target_label: str
    question_text: str
    response_options: str


@lru_cache(maxsize=1)
def load_outcome_items() -> dict[str, OutcomeItem]:
    """The 44 scored outcome items, keyed by qualtrics_label, in codebook order."""
    items = {}
    with open(CODEBOOK_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["section"] != _MEASURED_SECTION:
                continue
            label = row["qualtrics_label"]
            if label in _DEMOGRAPHIC_LABELS:
                continue
            items[label] = OutcomeItem(
                qualtrics_label=label,
                target_label=row["target_label"],
                question_text=row["question_text"],
                response_options=row["response_options"],
            )
    return items


############################################
# Answer labels
#
# Qualtrics suffixes most single-response items with `_1` (trust_competent_1,
# concern_1_1). That suffix is noise to the model and invites off-by-one
# answers, so the prompt uses the stem instead and parser.py maps it back.
############################################


def _strip_suffix(qualtrics_label: str) -> str:
    return qualtrics_label[:-2] if qualtrics_label.endswith("_1") else qualtrics_label


@lru_cache(maxsize=1)
def answer_labels() -> dict[str, str]:
    """{qualtrics_label: label shown in the prompt}, with `_1` stripped.

    Raises if stripping would make two items share a label, which is the one
    thing that would make a response ambiguous.
    """
    labels = {label: _strip_suffix(label) for label in load_outcome_items()}

    seen: dict[str, str] = {}
    for qualtrics_label, shown in labels.items():
        if shown in seen:
            raise ValueError(
                f"Stripping '_1' collides: {seen[shown]!r} and {qualtrics_label!r} both "
                f"become {shown!r}. Keep the suffix on at least one of them."
            )
        seen[shown] = qualtrics_label

    return labels


@lru_cache(maxsize=1)
def labels_by_answer_label() -> dict[str, str]:
    """Inverse of `answer_labels`, for reading a response."""
    return {shown: qualtrics for qualtrics, shown in answer_labels().items()}


############################################
# Question sets
############################################


@dataclass(frozen=True)
class OutcomeBlock:
    """One call's question set: a construct's whole item set, asked at once."""

    block_id: str
    target_label: str
    intro: str
    item_labels: tuple[str, ...]
    answer_kind: str  # "slider" | "dollars" | "yesno"
    # codebook.csv's response_options describes the data, not the scale the
    # respondent saw. For the two non-slider items that gap matters, so those
    # blocks state the on-screen scale here instead.
    scale_override: str = ""
    # (item_label, heading) pairs: the heading is printed above that item, for
    # constructs the questionnaire groups under sub-headings.
    subheads: tuple[tuple[str, str], ...] = ()

    @property
    def n_items(self) -> int:
        return len(self.item_labels)


# Intros are the on-screen block headers from survey/questionnaire.txt; they are
# not in codebook.csv, which is why this table is written out by hand.
OUTCOME_BLOCKS: tuple[OutcomeBlock, ...] = (
    OutcomeBlock(
        block_id="trustmd",
        target_label="trust_multidimensional",
        intro="Please answer the following questions on how you perceive climate scientists.",
        item_labels=(
            "trust_competent_1",
            "trust_intelligent_1",
            "trust_qualified_1",
            "trust_honest_1",
            "trust_ethical_1",
            "trust_sincere_1",
            "trust_concerned_1",
            "trust_improve_1",
            "trust_considerate_1",
            "trust_feedback_1",
            "trust_transparent_1",
            "trust_attention_1",
        ),
        answer_kind="slider",
        subheads=(
            ("trust_competent_1", "Competence"),
            ("trust_honest_1", "Integrity"),
            ("trust_concerned_1", "Benevolence"),
            ("trust_feedback_1", "Openness"),
        ),
    ),
    OutcomeBlock(
        block_id="trustp",
        target_label="trust_post",
        intro="",
        item_labels=("trust_post_1",),
        answer_kind="slider",
    ),
    OutcomeBlock(
        block_id="distr",
        target_label="distrust_post",
        intro="",
        item_labels=("distrust_1",),
        answer_kind="slider",
    ),
    OutcomeBlock(
        block_id="fund",
        target_label="funding_perceptions",
        intro="",
        item_labels=("funding_5",),
        answer_kind="slider",
    ),
    OutcomeBlock(
        block_id="polrole",
        target_label="policy_role_mean",
        intro="To what extent do you agree or disagree with the following statements?",
        item_labels=("policy_1_1", "policy_2_1", "policy_3_1", "policy_4_1"),
        answer_kind="slider",
    ),
    OutcomeBlock(
        block_id="inst",
        target_label="inst_trust_mean",
        intro="How much do you trust the following institutions?",
        item_labels=(
            "inst_trust_epa_1",
            "inst_trust_nasa_1",
            "inst_trust_noaa_1",
            "inst_trust_uni_1",
            "inst_trust_gov_1",
        ),
        answer_kind="slider",
    ),
    OutcomeBlock(
        block_id="belief",
        target_label="belief_post",
        intro="",
        item_labels=("belief_post_1",),
        answer_kind="slider",
    ),
    OutcomeBlock(
        block_id="concern",
        target_label="concern_mean",
        intro="Please indicate your views on the following questions.",
        item_labels=("concern_1_1", "concern_2_1", "concern_3_1"),
        answer_kind="slider",
    ),
    OutcomeBlock(
        block_id="polgen",
        target_label="policy_general",
        intro="",
        item_labels=("policy_general_1",),
        answer_kind="slider",
    ),
    OutcomeBlock(
        block_id="polspec",
        target_label="policy_specific_mean",
        intro="How much do you support or oppose the following policies?",
        item_labels=(
            "policy_specific_1_1",
            "policy_specific_2_1",
            "policy_specific_3_1",
            "policy_specific_4_1",
            "policy_specific_5_1",
            "policy_specific_6_1",
            "policy_specific_7_1",
        ),
        answer_kind="slider",
    ),
    OutcomeBlock(
        block_id="behav",
        target_label="behavior_mean",
        intro="How likely are you to engage in the following activities in the next twelve months?",
        item_labels=(
            "individual_meat_1",
            "individual_transport_1",
            "individual_solar_1",
            "individual_fly_1",
            "individual_talk_1",
            "individual_donate_1",
        ),
        answer_kind="slider",
    ),
    OutcomeBlock(
        block_id="donate",
        target_label="donation_ams",
        intro="",
        item_labels=("donation",),
        answer_kind="dollars",
        scale_override="Choices in $1 increments from $0 to $10.",
    ),
    OutcomeBlock(
        block_id="news",
        target_label="newsletter_signup",
        intro="",
        item_labels=("newsletter",),
        answer_kind="yesno",
        scale_override="Yes or No.",
    ),
)

BLOCKS_BY_ID = {block.block_id: block for block in OUTCOME_BLOCKS}


############################################
# Rendering the question list
############################################

# A trailing parenthetical about cleaning is codebook bookkeeping, never
# something a respondent saw (funding_5, newsletter). Anchored to a
# parenthetical so item text that merely contains the word "clean" -- e.g.
# "keep waterways and oceans clean" -- is left alone.
_CLEANING_NOTE_RE = re.compile(r"\s*\([^()]*(?:cleaning|recoded|reverse-coded)[^()]*\)\s*$", re.I)

# What the bracket before each question says the answer looks like.
_SCALE_TAGS = {"slider": "slider 0–100", "dollars": "$0–$10", "yesno": "Yes / No"}

# What a value looks like in the system prompt's expected-format example.
_VALUE_PLACEHOLDERS = {"slider": "<number/>", "dollars": "<dollars/>", "yesno": "<yes_or_no/>"}


def _item_stem(item: OutcomeItem, block: OutcomeBlock) -> str:
    """Item text as it reads under a block intro.

    codebook.csv repeats the block header inside each item's question_text
    (e.g. 'How much do you trust the following institutions? — ... (EPA)').
    When the block supplies that header as an intro, keep only the part after
    the em-dash separator.
    """
    text = _CLEANING_NOTE_RE.sub("", item.question_text).strip()
    if block.intro and " — " in text:
        return text.split(" — ", 1)[1].strip()
    return text


def render_question_block(block: OutcomeBlock) -> str:
    """The question list for one call: intro, then each item with its scale."""
    items = load_outcome_items()
    labels = answer_labels()
    lines = []

    if block.block_id == "news":
        # The signup item refers back to an offer page shown immediately before
        # it. Without that page the item is unanswerable in a single call.
        lines.append(load_newsletter_offer_page())
        lines.append("")

    if block.intro:
        lines.append(block.intro)
        lines.append("")

    tag = _SCALE_TAGS[block.answer_kind]
    brackets = {label: f"[{labels[label]} · {tag}]" for label in block.item_labels}
    width = max(len(bracket) for bracket in brackets.values())
    subheads = dict(block.subheads)

    for label in block.item_labels:
        heading = subheads.get(label)
        if heading:
            if lines and lines[-1] != "":
                lines.append("")
            lines.append(heading)
            lines.append("")

        item = items[label]
        lines.append(f"{brackets[label]:<{width}}  {_item_stem(item, block)}")
        lines.append(block.scale_override or item.response_options)

    return "\n".join(lines)


############################################
# The two prompts
############################################

SYSTEM_PROMPT_TEMPLATE = """Read the text, then answer the questions.
[answer_instruction]

Expected format:

<user_query>
Imagine a person who is ...
<demographic_information/>

**Survey Text**
<article/>

**Questions**
<question_list/>
</user_query>

<assistant_response>
[answer_lines]
</assistant_response>"""

USER_PROMPT_TEMPLATE = """Imagine a person who is:

[demographic_information]

Simulate how this person will answer questions after reading the following text.

**Survey Text:**
[article]

**Questions**

[question_list]

[closing_instruction]"""


def answer_instruction(block: OutcomeBlock) -> str:
    """The system prompt's one-line statement of this question set's scale."""
    if block.answer_kind == "dollars":
        return "Answer the question with a whole dollar amount in the range of $0–$10."
    if block.answer_kind == "yesno":
        return "Answer the question with Yes or No."
    if block.n_items == 1:
        return "Answer the question with a number in the range of 0–100."
    return "Answer each question with a number in the range of 0–100."


def closing_instruction(block: OutcomeBlock) -> str:
    """The line that closes the user prompt, restating the answer format."""
    if block.answer_kind == "dollars":
        return "Answer with a whole dollar amount from $0 to $10."
    if block.answer_kind == "yesno":
        return "Answer with Yes or No."
    if block.n_items == 1:
        return "Answer the question with a number."
    return "Answer each question with a number."


def render_answer_lines(block: OutcomeBlock) -> str:
    """The expected-format example: one labeled line per item in this set."""
    labels = answer_labels()
    placeholder = _VALUE_PLACEHOLDERS[block.answer_kind]
    return "\n".join(f"{labels[label]}. {placeholder}" for label in block.item_labels)


def build_system_prompt(block: OutcomeBlock) -> str:
    """The system prompt for one question set."""
    return SYSTEM_PROMPT_TEMPLATE.replace(
        "[answer_instruction]", answer_instruction(block)
    ).replace("[answer_lines]", render_answer_lines(block))


def build_user_prompt(demographics: str, survey_text: str, block: OutcomeBlock) -> str:
    """The user prompt for one demographic cell x condition x question set."""
    return (
        USER_PROMPT_TEMPLATE.replace("[demographic_information]", demographics)
        .replace("[article]", survey_text.strip())
        .replace("[question_list]", render_question_block(block))
        .replace("[closing_instruction]", closing_instruction(block))
    )


############################################
# Conditions (survey/condition_codenames.csv + survey/questionnaire.txt)
############################################


@dataclass(frozen=True)
class Condition:
    code_name: str  # raw survey code name, semicolons and all
    slug: str  # short key-safe id, e.g. "planarian"
    title: str  # canonical condition label, e.g. "Corporate reliance"
    tag: str  # thematic grouping from condition_codenames.csv
    text: str  # the stimulus a respondent reads


_CONDITION_HEADER_RE = re.compile(r"^### (.+)$", re.MULTILINE)
_CONTROL_HEADER_RE = re.compile(r"^control\s+—\s+filler text \d of \d:\s*(.+)$")
_OFFER_PAGE_START = "--- offer page (verbatim, shown before the scored item) ---"
_OFFER_PAGE_END = "--- end offer page ---"


@lru_cache(maxsize=1)
def _questionnaire_text() -> str:
    return QUESTIONNAIRE_PATH.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def load_newsletter_offer_page() -> str:
    """The verbatim newsletter offer page that precedes the signup item."""
    text = _questionnaire_text()
    start = text.index(_OFFER_PAGE_START) + len(_OFFER_PAGE_START)
    end = text.index(_OFFER_PAGE_END, start)
    # The page is indented as a block quote in questionnaire.txt; strip the
    # common indent so it reads as a survey page inside the prompt.
    body = text[start:end].strip("\n")
    lines = [line[4:] if line.startswith("    ") else line for line in body.split("\n")]
    return "\n".join(lines).strip("\n")


def _extreme_weather_text(raw: str) -> str:
    """Compose the one version of the state-adaptive arm our simulation can show.

    questionnaire.txt says explicitly not to feed this block verbatim: a
    participant sees one intro paragraph plus exactly one of four case texts,
    chosen by home state. Our respondents have no state, so this is the
    "Prefer not to say" path -- the generic intro plus Case 4.
    """
    intro_marker = "IF state=”Prefer not to say”:"
    intro_start = raw.index(intro_marker) + len(intro_marker)
    intro = raw[intro_start : raw.index("ELSE:", intro_start)].strip()

    # "Case 4 – Fallback for ..." also appears in the (not displayed) case
    # assignment logic, so take the last bare "Case 4" heading, which is the
    # stimulus itself on intervention page 3.
    case_start = raw.rindex("\nCase 4\n") + len("\nCase 4\n")
    case_end = raw.index("References [not displayed to participants]", case_start)
    case = raw[case_start:case_end].strip()

    return f"{intro}\n\n{case}"


@lru_cache(maxsize=1)
def _condition_texts_by_title() -> dict[str, str]:
    """Parse the `### <title>` stimulus blocks out of questionnaire.txt.

    Control keys are the filler's own headline (e.g. 'The History of Neckties');
    intervention keys are the canonical condition titles.
    """
    text = _questionnaire_text()
    headers = list(_CONDITION_HEADER_RE.finditer(text))
    if not headers:
        raise ValueError(f"No '### ' condition blocks found in {QUESTIONNAIRE_PATH}")

    # The stimulus section ends at the transition into the outcome measures.
    section_end = text.index("POST-TREATMENT OUTCOMES", headers[-1].end())

    blocks = {}
    for i, header in enumerate(headers):
        title = header.group(1).strip()
        body_end = headers[i + 1].start() if i + 1 < len(headers) else section_end
        body = text[header.end() : body_end].strip()

        control_match = _CONTROL_HEADER_RE.match(title)
        if control_match:
            blocks[control_match.group(1).strip()] = body
        elif title == "Extreme weather predictions":
            blocks[title] = _extreme_weather_text(body)
        else:
            blocks[title] = body

    return blocks


def _slug_for(code_name: str) -> str:
    """Short id for a condition: the animal of its first code-name pair.

    Code names are alliterative pairs, sometimes semicolon-joined
    ('giant gibbon; brick bobcat'). The semicolons are part of the name and are
    never split for lookup -- this only derives a display/key id, and the second
    word of the first pair is unique across all 19 rows.
    """
    first_pair = code_name.split(";")[0].strip()
    return first_pair.split()[-1].lower()


@lru_cache(maxsize=1)
def load_conditions() -> tuple[Condition, ...]:
    """All 19 conditions: 16 interventions plus the 3 control fillers."""
    texts = _condition_texts_by_title()
    conditions = []

    with open(CODENAMES_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            code_name = row["code_name"]
            title = row["title"]
            slug = _slug_for(code_name)

            if title == "control":
                # Three fillers, three code names. The filler's headline names
                # its topic, which is exactly the code name's second word.
                matches = [key for key in texts if slug in key.lower()]
                if len(matches) != 1:
                    raise ValueError(
                        f"Control code name {code_name!r} matched {len(matches)} filler "
                        f"texts (expected 1): {matches}"
                    )
                body = texts[matches[0]]
            else:
                if title not in texts:
                    raise ValueError(
                        f"No '### {title}' block in {QUESTIONNAIRE_PATH} for code name "
                        f"{code_name!r}"
                    )
                body = texts[title]

            conditions.append(
                Condition(code_name=code_name, slug=slug, title=title, tag=row["tag"], text=body)
            )

    slugs = [c.slug for c in conditions]
    if len(set(slugs)) != len(slugs):
        raise ValueError(f"Condition slugs are not unique: {slugs}")

    return tuple(conditions)


def conditions_by_slug() -> dict[str, Condition]:
    return {condition.slug: condition for condition in load_conditions()}
