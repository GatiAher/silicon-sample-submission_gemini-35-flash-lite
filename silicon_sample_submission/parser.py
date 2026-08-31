"""Read a simulated respondent's reply into scored item values.

The prompt asks for one `label. value` line per item in the question set. Models
comply loosely, and a run costs money, so this module is about recovering the
answer a reply *did* give rather than re-running it. The shapes seen in practice
(see the failure modes each helper names):

    <assistant_response>  the tag from the format example, echoed back
    **47**                the value bolded, the label bolded, or both
    trust_attenti. 53     a label truncated or mistyped
    65-72                 a range instead of a point estimate
    # Response: 35        a lone answer buried in a paragraph of reasoning
    one line per item     the right count in the right order, one label wrong
    5. <dollars/>         the format's placeholder tag echoed beside the answer
    60. <number>60</number>  the placeholder filled, and the value repeated
    fifty-five            the number spelled out instead of typed
    Fifty? Must number. 55  spelled out, then corrected into digits

What it will not do is invent an answer. A value that is missing, ambiguous, out
of range, or only guessable comes back as None, along with the text that could
not be read, so `collect_answers` can count and show the unparsed rows instead
of writing a number nobody said.
"""

from __future__ import annotations

import difflib
import re
from typing import NamedTuple

from silicon_sample_submission.prompts.simulation_prompts import (
    OutcomeBlock,
    answer_labels,
    labels_by_answer_label,
)

# Top of each answer scale. Sliders are 0-100; the donation item is $0-$10.
SCALE_MAX = {"slider": 100, "dollars": 10}

# Ratio at which a mistyped label is taken to mean the item it resembles.
LABEL_MATCH_CUTOFF = 0.85


############################################
# Text cleanup
############################################

# The system prompt's expected-format example is wrapped in <assistant_response>
# tags. Models copy the tag often enough -- sometimes with paragraphs of
# reasoning trailing after it -- that the answers are looked for inside it first.
_WRAPPER_RE = re.compile(
    r"<assistant_response>(.*?)</assistant_response>", re.DOTALL | re.IGNORECASE
)

# Markdown that decorates a value or a label without being part of it.
_MARKUP = "*_`\"' \t"

# The expected-format example writes the slot an answer goes in as <number/> or
# <dollars/>. Models echo the slot alongside the value they put in it -- as
# '5. <dollars/>', '65 <number/>', or '<number>20</number>' -- so the tags are
# stripped off a value the same way bold markers are. Any tag goes: a stray
# '</assistant_response>' left on an answer line is decoration too.
_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9_-]*\s*/?>")


def strip_answer_wrapper(text: str) -> str | None:
    """The contents of an echoed <assistant_response> tag, if there is one."""
    match = _WRAPPER_RE.search(text)
    return match.group(1).strip() if match else None


def clean_value(raw: str) -> str:
    """Strip the markdown, format tags, currency sign and punctuation off a value.

    '**$2**' -> '2', '`47`,' -> '47', '5. <dollars/>' -> '5'. Only decoration is
    removed; whatever the model actually wrote is left for the value parsers to
    accept or reject.
    """
    value = _TAG_RE.sub(" ", raw).strip().strip(_MARKUP)
    value = value.lstrip("$").strip()
    return value.strip(_MARKUP + ".,;:!?").strip()


############################################
# Values
############################################

# A point estimate, possibly written as a decimal or a percentage.
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

# 'around 65-72' -- an uncertainty range where a point estimate was asked for.
_RANGE_RE = re.compile(r"^(-?\d+(?:\.\d+)?)\s*(?:[-–—]|to)\s*(-?\d+(?:\.\d+)?)")

_YES_RE = re.compile(r"\byes\b", re.IGNORECASE)
_NO_RE = re.compile(r"\bno\b", re.IGNORECASE)

# Numbers spelled out. Every scale here tops out at 100, so the vocabulary stops
# there. Longer words come first in each alternation so 'sixteen' is not read as
# 'six', and the tens are allowed to run into their unit with either a hyphen or
# a space because models write both ('fifty-five', 'sixty five').
_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_ONES = {word: value for word, value in _UNITS.items() if 1 <= value <= 9}


def _alternation(words) -> str:
    return "|".join(sorted(words, key=len, reverse=True))


_WORD_NUMBER_RE = re.compile(
    r"^(?:(?:one|a)[ \t]+)?(?P<hundred>hundred)\b"
    rf"|^(?P<tens>{_alternation(_TENS)})\b(?:[ \t-](?P<ones>{_alternation(_ONES)})\b)?"
    rf"|^(?P<unit>{_alternation(_UNITS)})\b",
    re.IGNORECASE,
)

# Digits closing out a value, e.g. the '55' of 'Fifty? Must number. 55'.
_FINAL_NUMBER_RE = re.compile(r"(-?\d+(?:\.\d+)?)[ \t]*[.?!]?[ \t]*$")


def read_number_word(value: str) -> tuple[int, str] | None:
    """(number, the rest of the value) if `value` opens with a number in words.

    Only the leading number is read, and only up to a hundred, which is the top
    of every scale asked about here. Anything that does not start with a number
    word -- 'maybe', 'a few' -- is not a number and comes back None.
    """
    match = _WORD_NUMBER_RE.match(value)
    if not match:
        return None
    if match.group("hundred"):
        number = 100
    elif match.group("tens"):
        number = _TENS[match.group("tens").lower()]
        if match.group("ones"):
            number += _ONES[match.group("ones").lower()]
    else:
        number = _UNITS[match.group("unit").lower()]
    return number, value[match.end() :]


def parse_number(raw: str, high: int) -> int | None:
    """A 0..`high` answer, or None if it is unreadable or out of range.

    Read leniently, from the front of the value: 'about 47' is not offered but
    '47 (moderate trust)' and '47%' are. A range is read as its midpoint,
    rounded down -- a model that answers '65-72' has given an interval it thinks
    the person sits in, and the midpoint is the point estimate that says.

    A value written out in words ('fifty-five') is the same answer typed the
    long way. Where the model then talked itself back into digits -- the real
    reply 'Fifty? Must number. 55' -- the digits it settled on are the answer,
    and they only count because a number word opened the value: a value that
    merely ends in a figure is still prose about a number, not an answer.
    """
    value = clean_value(raw)

    span = _RANGE_RE.match(value)
    if span:
        low, top = round(float(span.group(1))), round(float(span.group(2)))
        if low > top:
            return None
        number = (low + top) // 2
    elif match := _NUMBER_RE.match(value):
        number = round(float(match.group(0)))
    elif spelled := read_number_word(value):
        number, rest = spelled
        corrected = _FINAL_NUMBER_RE.search(rest)
        if corrected:
            number = round(float(corrected.group(1)))
    else:
        return None

    return number if 0 <= number <= high else None


def parse_yesno(raw: str) -> int | None:
    """Raw Qualtrics coding for the newsletter item: 1 = Yes, 2 = No.

    clean.R recodes this to newsletter_signup 1/0; keeping the raw coding here
    means the interim tables match a Qualtrics export column for column. A reply
    carrying both words is not a decision, so it is left blank.
    """
    value = clean_value(raw)
    yes, no = bool(_YES_RE.search(value)), bool(_NO_RE.search(value))
    if yes and not no:
        return 1
    if no and not yes:
        return 2
    return None


def parse_answer(raw: str, answer_kind: str) -> int | None:
    """Read one answer on the scale its question set uses."""
    if answer_kind == "yesno":
        return parse_yesno(raw)
    return parse_number(raw, SCALE_MAX[answer_kind])


############################################
# Labeled answer lines
############################################

# One answer line, e.g. 'trust_competent. 47'. Bullets, headings and bold
# markers around the label are tolerated because models add them unprompted; the
# label itself is only accepted if this question set actually asked for it.
_ANSWER_RE = re.compile(
    r"^[ \t]*(?:[-*+]|#{1,6})?[ \t]*"  # bullet or heading
    r"(?:\*\*|__)?([A-Za-z][A-Za-z0-9_]*)(?:\*\*|__)?"  # the label, maybe bolded
    r"[ \t]*[.:][ \t]*(\S.*?)[ \t]*$",  # separator, then the value
    re.MULTILINE,
)

_TRAILING_DIGITS_RE = re.compile(r"\d+$")


def _trailing_digits(label: str) -> str:
    match = _TRAILING_DIGITS_RE.search(label)
    return match.group(0) if match else ""


def recover_label(observed: str, wanted: list[str]) -> str | None:
    """Map a mistyped label back onto the item it meant, or None if unclear.

    'trust_attenti' and 'trust_attenttion' are both plainly trust_attention. The
    danger is the opposite case: sibling items in a construct differ only by a
    trailing number (concern_1 vs concern_2), and no amount of similarity makes
    one of those a typo for another, so a differing trailing number disqualifies
    a match outright. Anything still ambiguous is refused rather than guessed.
    """
    digits = _trailing_digits(observed)
    close = [
        label
        for label in wanted
        if _trailing_digits(label) == digits
        and difflib.SequenceMatcher(None, observed, label).ratio() >= LABEL_MATCH_CUTOFF
    ]
    return close[0] if len(close) == 1 else None


def answer_lines(text: str, block: OutcomeBlock) -> list[tuple[str, str]]:
    """The (qualtrics_label, raw value) of every answer line naming this block's items.

    In reply order, and only the lines that name an item of this question set:
    a label from another set is an answer to something we did not ask here, and
    a line of prose that happens to read like 'Reasoning: the person would ...'
    is not an answer at all.
    """
    shown_labels = answer_labels()
    known_elsewhere = labels_by_answer_label()
    # Both what the prompt asked for ('trust_competent') and the underlying
    # column ('trust_competent_1'), since models sometimes restore the suffix.
    wanted = {shown_labels[label]: label for label in block.item_labels}
    wanted.update({label: label for label in block.item_labels})

    lines = []
    for observed, value in _ANSWER_RE.findall(text):
        label = wanted.get(observed)
        if label is None and observed not in known_elsewhere:
            typo = recover_label(observed, [shown_labels[item] for item in block.item_labels])
            label = wanted.get(typo) if typo else None
        if label is not None:
            lines.append((label, value))
    return lines


def find_labeled_answers(text: str, block: OutcomeBlock) -> dict[str, str]:
    """{qualtrics_label: raw value} for every item the reply labeled an answer to.

    Answers are matched by the label the prompt asked for, so a reordered or
    partial response still lands on the right items. Where a label repeats, the
    first answer wins: models restate their answers in a closing summary, and
    the answer block itself comes first.
    """
    answers: dict[str, str] = {}
    for label, value in answer_lines(text, block):
        answers.setdefault(label, value)
    return answers


def recover_by_position(text: str, block: OutcomeBlock, answers: dict[str, str]) -> dict[str, str]:
    """The one answer a reply put in the right place under the wrong label.

    Real reply, for a six-item set: 'individual_transport' was typed twice and
    'individual_fly' never appeared, leaving the fly answer stranded on the
    fourth line -- which is the line the fourth item was asked on.

    Reading answers by position is exactly what label matching exists to avoid,
    so this only fires on the shape that leaves no room for doubt: one line per
    item, every other line already sitting on the item it was asked for, and a
    single unanswered item at the one position left over. Anything looser --
    two items missing, a short reply, a reordered one -- recovers nothing.
    """
    unanswered = [label for label in block.item_labels if label not in answers]
    if len(unanswered) != 1:
        return {}

    lines = answer_lines(text, block)
    if len(lines) != block.n_items:
        return {}

    index = block.item_labels.index(unanswered[0])
    for position, (label, _) in enumerate(lines):
        if position != index and label != block.item_labels[position]:
            return {}
    return {unanswered[0]: lines[index][1]}


############################################
# An unlabeled answer
############################################

# 'Answer: 35', '# Response: $2', '**My estimate:** 72'. The value has to follow
# the colon directly -- 'Estimate: this person would say around 50' is prose
# about an answer, not the answer.
_ANSWER_PHRASE_RE = re.compile(
    r"\b(?:answer|response|estimate|rating|score|amount|donation"
    r"|signup|sign-up|newsletter|subscription|subscribe)\b"
    r"[^\n:]{0,40}:[ \t]*(?:\*\*|__)?[ \t]*(\$?\s*-?\d[^\n*_]*|yes\b|no\b)",
    re.IGNORECASE,
)

# A bolded value, e.g. '**72**' or '**$2**', anywhere in the reasoning.
_BOLD_VALUE_RE = re.compile(r"(?:\*\*|__)[ \t]*(\$?\s*-?\d[^\n*_]*?)[ \t]*(?:\*\*|__)")

# A bolded yes or no -- real reply: 'That said, **No** is the more probable
# answer.' Only offered for the newsletter item, where the word is the value.
_BOLD_YESNO_RE = re.compile(r"(?:\*\*|__)[ \t]*(yes|no)\b[^\n*_]{0,20}(?:\*\*|__)", re.IGNORECASE)

# A dollar amount anywhere. Only used for the donation item, where the currency
# sign is itself the marker that a number is the answer.
_DOLLAR_RE = re.compile(r"\$\s*\d+(?:\.\d+)?")

# What a bare value may look like on a line of its own, once markup is stripped.
# The yes/no word is allowed to repeat because a reply that is only 'Yes. Yes'
# has still said one thing; 'Yes. No' is caught as a contradiction downstream.
_BARE_VALUE_RE = re.compile(
    r"^(?:-?\d+(?:\.\d+)?(?:\s*(?:[-–—]|to)\s*-?\d+(?:\.\d+)?)?\s*%?"
    r"|(?:yes|no)(?:[.,;:!\s]+(?:yes|no))*)$",
    re.IGNORECASE,
)


# The same number twice, e.g. '60. <number>60</number>' -- the value written into
# the format's placeholder slot and again in front of it, which is what is left
# once the tags come off. Repeating a number is not a second answer, so it reads
# as the one number it says. Two *different* numbers are not one answer and are
# left alone, which is why this matches on a backreference rather than on shape.
_REPEATED_NUMBER_RE = re.compile(r"^(-?\d+(?:\.\d+)?)\s*%?(?:[.,;:!\s]+\1\s*%?)+$")


def _is_bare_value(value: str) -> bool:
    """Whether the whole of a cleaned value is a value, in digits or in words."""
    if _BARE_VALUE_RE.match(value) or _REPEATED_NUMBER_RE.match(value):
        return True
    spelled = read_number_word(value)
    return spelled is not None and not spelled[1].strip()


def _bare_value(raw: str, answer_kind: str) -> int | None:
    """Parse `raw` only if the whole of it is a value, nothing else.

    The lenient read-from-the-front rule is right for a line the model labeled
    as an answer and wrong for a line found by searching: '76% of Americans
    trust climate scientists' is a sentence from the stimulus, not a 76.
    """
    value = clean_value(raw)
    return parse_answer(value, answer_kind) if _is_bare_value(value) else None


def find_unlabeled_answer(text: str, answer_kind: str) -> int | None:
    """The answer in a reply that never labeled it, or None if there isn't one.

    Only ever used for a one-item question set, where an unlabeled value is
    unambiguous. The order below is the order of how strongly each shape says
    "this is my answer", and the first candidate that is a well-formed, in-range
    value wins. A reply that only reasons about numbers yields none of them.
    """
    candidates = [text, *text.splitlines()]
    candidates += [match.group(1) for match in _ANSWER_PHRASE_RE.finditer(text)]
    candidates += [match.group(1) for match in _BOLD_VALUE_RE.finditer(text)]
    if answer_kind == "yesno":
        candidates += [match.group(1) for match in _BOLD_YESNO_RE.finditer(text)]
    if answer_kind == "dollars":
        candidates += [match.group(0) for match in _DOLLAR_RE.finditer(text)]

    for candidate in candidates:
        value = _bare_value(candidate, answer_kind)
        if value is not None:
            return value
    return None


############################################
# One reply
############################################


class Answer(NamedTuple):
    """One item's answer, and -- when there isn't one -- the text that wasn't read.

    `unparsed_text` is the value the model gave where that value was unreadable
    or out of range, and the whole reply where the item was never answered at
    all. Whenever there is a value it is empty, and whenever it is non-empty the
    value is None -- so as a warning column it holds exactly what a person has
    to read to see why a row is blank. A reply that never arrived is the one
    blank it cannot say anything about.
    """

    value: int | None
    unparsed_text: str = ""


def parse_reply(text: str | None, block: OutcomeBlock) -> dict[str, Answer]:
    """Read one reply into {qualtrics_label: Answer} for this question set.

    Every item the block asked for gets a key, so a partial reply is visible as
    blanks rather than as missing columns.
    """
    answers: dict[str, str] = {}
    unlabeled: int | None = None

    if text:
        # What is inside an echoed <assistant_response> tag is the model's
        # answer; anything after the tag is commentary, which may restate the
        # answer or reason out loud about other numbers entirely. So the tag is
        # read on its own first, and the whole reply only if it held nothing.
        wrapped = strip_answer_wrapper(text)
        for candidate in [wrapped, text] if wrapped else [text]:
            answers = find_labeled_answers(candidate, block)
            if answers:
                answers.update(recover_by_position(candidate, block, answers))
                break
            if block.n_items == 1:
                unlabeled = find_unlabeled_answer(candidate, block.answer_kind)
                if unlabeled is not None:
                    break

    reply = (text or "").strip()
    parsed: dict[str, Answer] = {}
    for label in block.item_labels:
        raw = answers.get(label)
        if raw is not None:
            value = parse_answer(raw, block.answer_kind)
            parsed[label] = Answer(value, "" if value is not None else raw.strip())
        elif unlabeled is not None:
            parsed[label] = Answer(unlabeled)
        else:
            # Nothing in the reply was this item's answer, so the reply itself
            # is what has to be looked at.
            parsed[label] = Answer(None, reply)
    return parsed


############################################
# Refusals
############################################

# What a reply that declined the task says instead of answering. Two shapes show
# up: an outright declination ("I cannot ethically simulate this person"), and
# the objection that precedes one ("I need to flag an important issue: the survey
# text about dance has no connection to the questions"), where the model is
# arguing with the premise rather than answering it. Both are first-person and
# about the task, which is what keeps them clear of the reasoning models write
# around an answer they did give.
_REFUSAL_RE = re.compile(
    r"\bI(?:\s+|['’]m\s+)"  # 'I ...' or 'I'm ...'
    r"(?:cannot|can'?t|can not|will not|won'?t|refuse to|must decline|need to decline"
    r"|should not|shouldn'?t"
    r"|(?:am\s+)?not\s+(?:going to|able to|willing to)"
    r"|(?:am\s+)?unable to"
    r"|(?:do not|don'?t)\s+feel comfortable"
    r"|need to\s+(?:flag|be transparent|point out|note that))\b",
    re.IGNORECASE,
)


def refusal_phrase(text: str | None) -> str:
    """The declination a reply opens with, or '' if it did not decline.

    Returned rather than a bool because the phrase is the evidence: a triage
    file that says a call was refused has to show what it read as the refusal,
    since the judgement is a heuristic over free text and nothing else in the
    reply proves it.
    """
    match = _REFUSAL_RE.search(text or "")
    return match.group(0).strip() if match else ""


def parse_outcome_block(text: str | None, block: OutcomeBlock) -> dict[str, int | None]:
    """The values `parse_reply` read, without the unparsed text."""
    return {label: answer.value for label, answer in parse_reply(text, block).items()}
