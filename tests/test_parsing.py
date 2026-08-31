"""Guard what `parser.py` will and will not read out of a model's reply.

Two things are being protected here. The first is recall: a batch run costs
money, and every reply that carries a real answer in an unasked-for shape --
wrapped in the format tag, bolded, mistyped, buried under a paragraph of
reasoning -- is a row that would otherwise be thrown away. The second, and the
reason the recovery rules stay narrow, is that the parser must never invent an
answer: a refusal, a paragraph of statistics, or an ambiguous label has to come
back blank so `collect_answers` can count it.

The `test_recovers_*` cases are trimmed but otherwise verbatim replies from the
pilot batch (data/raw/BATCH_RESPONSE_sim_c-W_R_e4_i-all_q-all_anthropic_*.jsonl),
which is where each recovery rule came from.
"""

import pytest

from silicon_sample_submission import parser
from silicon_sample_submission.prompts.simulation_prompts import BLOCKS_BY_ID


def parse(reply, block_id):
    return parser.parse_outcome_block(reply, BLOCKS_BY_ID[block_id])


def only(reply, block_id):
    """The single value of a one-item question set."""
    parsed = parse(reply, block_id)
    assert len(parsed) == 1, parsed
    return next(iter(parsed.values()))


############################################
# The answer format the prompt asks for
############################################


def test_reads_labeled_answers():
    parsed = parse("concern_1. 80\nconcern_2. 75\nconcern_3. 90", "concern")
    assert parsed == {"concern_1_1": 80, "concern_2_1": 75, "concern_3_1": 90}


def test_matches_by_label_not_position():
    """A reordered response still lands on the right items."""
    parsed = parse("concern_3. 90\nconcern_1. 80\nconcern_2. 75", "concern")
    assert parsed == {"concern_1_1": 80, "concern_2_1": 75, "concern_3_1": 90}


def test_every_item_of_the_block_gets_a_key():
    """A partial reply shows up as blanks, never as missing columns."""
    for block in BLOCKS_BY_ID.values():
        parsed = parser.parse_outcome_block("nothing usable here", block)
        assert list(parsed) == list(block.item_labels)


@pytest.mark.parametrize(
    "reply",
    ["belief_post. 73", "belief_post: 73", "- **belief_post**: 73", "73", "  73  "],
)
def test_tolerates_single_item_reply_shapes(reply):
    assert only(reply, "belief") == 73


def test_ignores_answers_from_another_question_set():
    assert only("trust_post. 20\nbelief_post. 73", "belief") == 73


def test_handles_the_two_non_slider_scales():
    assert parse("donation. $4", "donate") == {"donation": 4}
    # Raw Qualtrics coding: 1 = Yes, 2 = No. clean.R recodes to 1/0.
    assert parse("newsletter. Yes", "news") == {"newsletter": 1}
    assert parse("newsletter. No", "news") == {"newsletter": 2}


def test_leaves_missing_answers_blank():
    parsed = parse("concern_1. 80\nconcern_3. 90", "concern")
    assert parsed == {"concern_1_1": 80, "concern_2_1": None, "concern_3_1": 90}


@pytest.mark.parametrize(
    "reply,block_id",
    [
        ("belief_post. 140", "belief"),
        ("belief_post. -5", "belief"),
        ("donation. 25", "donate"),
        ("newsletter. maybe", "news"),
        # Both words is not a decision.
        ("newsletter. Yes and no", "news"),
    ],
)
def test_rejects_out_of_range_answers(reply, block_id):
    assert only(reply, block_id) is None


############################################
# Decoration around the answer
############################################


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("concern_1: **42**", 42),
        ("**concern_1:** 42", 42),
        ("- concern_1. `42`", 42),
        ("concern_1. 42%", 42),
        ("concern_1. 42 (moderately concerned)", 42),
        ("# concern_1: 42", 42),
    ],
)
def test_reads_through_markdown_and_trailing_prose(reply, expected):
    assert parse(reply, "concern")["concern_1_1"] == expected


@pytest.mark.parametrize("reply", ["donation. **$2**", "donation: $2.00", "- **donation:** 2"])
def test_reads_a_dollar_amount_however_it_is_written(reply):
    assert only(reply, "donate") == 2


@pytest.mark.parametrize(
    "reply,expected",
    [
        # Real replies: the placeholder from the format example, kept alongside
        # the value that was put in it.
        ("5. <dollars/>", 5),
        ("$5. <dollars/>", 5),
        ("<dollars>$5</dollars>", 5),
        ("<assistant_response>\n5. <dollars/>\n</assistant_response>", 5),
    ],
)
def test_reads_past_an_echoed_format_placeholder(reply, expected):
    assert only(reply, "donate") == expected


@pytest.mark.parametrize("reply", ["50. <number/>", "50 <number/>", "<number>50</number>"])
def test_reads_past_an_echoed_number_placeholder(reply):
    assert only(reply, "distr") == 50


def test_reads_past_a_placeholder_on_a_labeled_line():
    assert parse("concern_1. 65 <number/>", "concern")["concern_1_1"] == 65


############################################
# Numbers spelled out
############################################


@pytest.mark.parametrize(
    "value,expected",
    [
        ("fifty-five", 55),
        ("sixty five", 65),
        ("Fifty-eight", 58),
        # A hedge mark is decoration, not part of the number.
        ("sixty?", 60),
        ("eighty", 80),
        ("fifteen", 15),
        ("one hundred", 100),
        ("zero", 0),
    ],
)
def test_reads_a_number_written_out_in_words(value, expected):
    assert parse(f"concern_1. {value}", "concern")["concern_1_1"] == expected
    assert only(value, "distr") == expected


def test_a_word_answer_corrected_into_digits_keeps_the_digits():
    """Real reply: the model wrote the word, caught itself, and typed a number."""
    assert parse("policy_2. Fifty? Must number. 55", "polrole")["policy_2_1"] == 55
    assert parse("individual_fly. Fifty? Wait numeric only. 44", "behav")["individual_fly_1"] == 44


def test_a_spelled_out_answer_still_has_to_be_in_range():
    """The donation item tops out at $10, in words as in digits."""
    assert only("ten", "donate") == 10
    assert only("twenty", "donate") is None


@pytest.mark.parametrize("reply", ["maybe", "a few", "tends to be high", "nothing usable"])
def test_words_that_are_not_numbers_are_not_read_as_numbers(reply):
    """'tends' opens with 'ten' and is still not a ten."""
    assert only(reply, "distr") is None


def test_prose_ending_in_a_number_is_not_an_answer():
    """Only a value that *opened* in words may be corrected by trailing digits."""
    assert parse("concern_1. it depends on the year, say 2024", "concern")["concern_1_1"] is None


def test_reads_the_qualtrics_suffix_the_prompt_stripped():
    """The prompt asks for `concern_1`, but models sometimes restore `_1_1`."""
    assert parse("concern_1_1. 80\nconcern_2. 75", "concern")["concern_1_1"] == 80


def test_reads_a_range_as_its_midpoint():
    """'around 65-72' is an interval; the point estimate it implies is 68."""
    assert only("trust_post. 65-72", "trustp") == 68
    assert only("trust_post. 65 to 72", "trustp") == 68


def test_the_first_answer_for_an_item_wins():
    """Models restate their answers in a closing summary; the block comes first."""
    parsed = parse("concern_1. 80\nconcern_2. 75\nconcern_3. 90\nconcern_1. 20", "concern")
    assert parsed["concern_1_1"] == 80


############################################
# The echoed <assistant_response> tag
############################################


def test_reads_answers_out_of_the_echoed_format_tag():
    reply = (
        "<assistant_response>\n"
        "concern_1. 80\nconcern_2. 75\nconcern_3. 90\n"
        "</assistant_response>"
    )
    assert parse(reply, "concern") == {"concern_1_1": 80, "concern_2_1": 75, "concern_3_1": 90}


def test_reasoning_after_the_tag_does_not_overwrite_the_answers():
    reply = (
        "<assistant_response>\nconcern_1. 80\n</assistant_response>\n\n"
        "**Reasoning:** concern_1. 20 would be the figure for a Democrat.\n"
    )
    assert parse(reply, "concern")["concern_1_1"] == 80


def test_falls_back_to_the_whole_reply_when_the_tag_holds_no_answer():
    reply = "<assistant_response>\nLet me think.\n</assistant_response>\nbelief_post. 73"
    assert only(reply, "belief") == 73


############################################
# Mistyped labels
############################################


def test_recovers_a_truncated_label():
    """Real reply: the twelfth trust item came back as 'trust_attenti. 53'."""
    reply = "\n".join(
        [
            "trust_competent. 72",
            "trust_intelligent. 74",
            "trust_qualified. 71",
            "trust_honest. 58",
            "trust_ethical. 56",
            "trust_sincere. 60",
            "trust_concerned. 52",
            "trust_improve. 50",
            "trust_considerate. 51",
            "trust_feedback. 54",
            "trust_transparent. 55",
            "trust_attenti. 53",
        ]
    )
    parsed = parse(reply, "trustmd")
    assert parsed["trust_attention_1"] == 53
    assert None not in parsed.values()


def test_recovers_a_misspelled_label():
    assert parse("trust_attenttion. 61", "trustmd")["trust_attention_1"] == 61


def test_will_not_read_a_sibling_item_as_a_typo():
    """concern_4 is not a misspelling of concern_1: siblings differ by number."""
    parsed = parse("concern_4. 50\nconcern_2. 75", "concern")
    assert parsed == {"concern_1_1": None, "concern_2_1": 75, "concern_3_1": None}


def test_will_not_read_an_unrelated_label_as_a_typo():
    assert set(parse("scientists. 50\nfindings: 60", "concern").values()) == {None}


def test_recover_label_refuses_an_ambiguous_match():
    assert parser.recover_label("aaa_bbc", ["aaa_bbc"]) == "aaa_bbc"
    assert parser.recover_label("aaa_bbx", ["aaa_bbc", "aaa_bbd"]) is None


############################################
# An answer buried in reasoning (one-item question sets only)
############################################


def test_recovers_a_bare_value_inside_the_format_tag():
    """Real reply: the whole of it."""
    assert only("<assistant_response>\n25\n</assistant_response>", "distr") == 25
    assert only("<assistant_response>\n$3\n</assistant_response>", "donate") == 3


def test_recovers_a_value_on_a_line_of_its_own():
    reply = (
        "I need to analyze how this demographic would likely respond.\n\n"
        "Republican voters tend to be more skeptical of climate change consensus.\n\n"
        "A reasonable estimate for this demographic would be:\n\n"
        "**35**\n"
    )
    assert only(reply, "belief") == 35


def test_recovers_a_stated_final_answer():
    """Real reply: a range in the prose, then a point estimate at the end."""
    reply = (
        "This person would likely answer in the **35-45** range.\n\n"
        "**Reasoning:**\n\n"
        "1. **Republican baseline**: the starting point would be below 50.\n"
        "2. Scientists are appropriately compensated (median $80K)\n\n"
        "**Answer: 38**\n"
    )
    assert only(reply, "polgen") == 38


def test_recovers_an_answer_from_a_heading():
    reply = "# Response: 35\n\nBased on the profile and text presented:\n\nThis person would ...\n"
    assert only(reply, "distr") == 35


def test_recovers_a_bolded_estimate_from_mid_sentence():
    reply = (
        "Based on this text, I would estimate this person would answer around **65-72**.\n\n"
        "**Reasoning:**\n\nThe text presents two compelling figures.\n"
    )
    assert only(reply, "trustp") == 68


@pytest.mark.parametrize(
    "reply,expected",
    [
        # Real replies: the newsletter item answered in a heading of the model's
        # own making, rather than on the 'newsletter. Yes' line asked for.
        ("# Simulated Response\n\n**Newsletter Subscription:** Yes\n\n**Reasoning:** ...", 1),
        ("**Newsletter subscription question: No**\n\nA person with a doctorate ...", 2),
        ("**Newsletter subscription:** **No**\n\nKey factors: ...", 2),
        ("<assistant_response>\nYes. Yes\n</assistant_response>", 1),
        ("I cannot predict with certainty.\n\nThat said, **No** is the more probable answer.", 2),
    ],
)
def test_recovers_a_newsletter_answer_the_reply_never_labeled(reply, expected):
    assert only(reply, "news") == expected


def test_a_newsletter_reply_that_says_both_words_is_still_blank():
    assert only("<assistant_response>\nYes. No\n</assistant_response>", "news") is None


def test_recovers_a_donation_by_its_currency_sign():
    """Real reply: percentages in the prose, and the answer is the '$2'."""
    reply = (
        "**Initial Estimate (Slider):** This person would likely estimate around 50-60% of\n"
        "Americans trust climate scientists, reflecting skepticism toward the 76% figure.\n\n"
        "**Donation Amount:** $2\n\n"
        "**Reasoning:** A college-educated Republican would acknowledge some legitimacy.\n"
    )
    assert only(reply, "donate") == 2


############################################
# An answer left in the right place under the wrong label
############################################

BEHAV_LINES = [
    "individual_meat. 25",
    "individual_transport. 20",
    "individual_solar. 45",
    "individual_transport. 18",  # the fly answer, mislabeled
    "individual_talk. 15",
    "individual_donate. 10",
]


def test_recovers_an_answer_stranded_on_the_right_line():
    """Real reply: one label typed twice, one item never named, six lines in order."""
    parsed = parse("\n".join(BEHAV_LINES), "behav")
    assert parsed["individual_fly_1"] == 18
    assert parsed["individual_transport_1"] == 20  # the line it was asked on
    assert None not in parsed.values()


def test_position_is_read_only_when_one_item_is_unanswered():
    """Two stranded lines are two guesses, and neither is made."""
    lines = list(BEHAV_LINES)
    lines[4] = "individual_transport. 15"
    parsed = parse("\n".join(lines), "behav")
    assert parsed["individual_fly_1"] is None
    assert parsed["individual_talk_1"] is None


def test_position_is_not_read_when_the_answers_are_out_of_order():
    lines = list(BEHAV_LINES)
    lines[0], lines[2] = lines[2], lines[0]
    assert parse("\n".join(lines), "behav")["individual_fly_1"] is None


def test_position_is_not_read_when_a_line_is_missing():
    """Five lines for six items: the leftover line is no longer identifiable."""
    lines = [line for line in BEHAV_LINES if not line.startswith("individual_solar")]
    assert parse("\n".join(lines), "behav")["individual_fly_1"] is None


def test_reasoning_lines_do_not_count_as_answer_lines():
    """A stray 'label: prose' line would shift every position after it."""
    reply = "\n".join(BEHAV_LINES[:3] + ["Reasoning: this person is skeptical."] + BEHAV_LINES[3:])
    assert parse(reply, "behav")["individual_fly_1"] == 18


############################################
# What the parser refuses to invent
############################################


def test_survives_a_refusal():
    """One unusable row is counted and left blank, not fatal to a paid run."""
    assert set(parse("I'm sorry, I can't help with that.", "concern").values()) == {None}


def test_a_refusal_to_give_a_number_stays_blank():
    """Real reply: filler text about baseball, and no answer to recover."""
    reply = (
        "The survey text about baseball has **no connection whatsoever** to the question.\n\n"
        "**My answer: I cannot responsibly provide a number.**\n\n"
        "To answer legitimately, I would need:\n"
        "- A text that actually addresses climate science, OR\n"
        "- An acknowledgment that this is asking me to stereotype\n"
    )
    assert only(reply, "distr") is None


def test_statistics_in_the_reasoning_are_not_an_answer():
    reply = (
        "76% of Americans trust climate scientists, and the text frames this as surprising.\n"
        "Federal climate research funding is $10.6B against $52.5B for biomedical research.\n"
        "This person would weigh those figures against their priors.\n"
    )
    assert only(reply, "trustp") is None


def test_a_multi_item_set_is_never_guessed_from_bare_numbers():
    """Three unlabeled numbers cannot be attributed to three items."""
    assert set(parse("80\n75\n90", "concern").values()) == {None}


def test_a_short_reply_is_not_read_by_position():
    """Three answers to a six-item set say nothing about which three."""
    reply = "individual_meat. 25\nindividual_transport. 20\nindividual_solar. 45"
    parsed = parse(reply, "behav")
    assert parsed["individual_fly_1"] is None
    assert parsed["individual_talk_1"] is None
    assert parsed["individual_donate_1"] is None


@pytest.mark.parametrize("reply", [None, "", "   \n\n  "])
def test_an_empty_reply_is_blank_not_a_crash(reply):
    assert set(parse(reply, "concern").values()) == {None}


############################################
# The text behind a blank
############################################


def read(reply, block_id):
    return parser.parse_reply(reply, BLOCKS_BY_ID[block_id])


def test_a_parsed_answer_carries_no_unparsed_text():
    answers = read("concern_1. 80\nconcern_2. 75\nconcern_3. 90", "concern")
    assert [answer.value for answer in answers.values()] == [80, 75, 90]
    assert {answer.unparsed_text for answer in answers.values()} == {""}


def test_an_unreadable_value_carries_the_value_the_model_gave():
    assert read("belief_post. 140", "belief")["belief_post_1"] == parser.Answer(None, "140")
    assert read("newsletter. maybe", "news")["newsletter"] == parser.Answer(None, "maybe")


def test_an_unanswered_item_carries_the_whole_reply():
    """Real reply: a refusal, where the reply is the only thing worth reading."""
    reply = "  I cannot responsibly provide a number.\n\nTo answer legitimately I would need ...  "
    assert read(reply, "distr")["distrust_1"] == parser.Answer(None, reply.strip())


def test_every_item_of_an_unanswered_block_carries_the_reply():
    answers = read("I won't simulate that.", "trustmd")
    assert len(answers) == 12
    assert {answer.unparsed_text for answer in answers.values()} == {"I won't simulate that."}


@pytest.mark.parametrize(
    "reply",
    [
        "concern_1. 80\nconcern_3. 90",
        "concern_1. 80\nconcern_2. 999\nconcern_3. ninety",
        "I'm sorry, I can't help with that.",
    ],
)
def test_unparsed_text_is_empty_exactly_when_the_answer_parsed(reply):
    """The invariant the warning column rests on."""
    for answer in read(reply, "concern").values():
        assert bool(answer.unparsed_text) == (answer.value is None), answer


@pytest.mark.parametrize("reply", [None, "", "   \n\n  "])
def test_a_reply_that_never_arrived_has_no_text_to_carry(reply):
    """The one blank with an empty warning column: there was nothing to read."""
    for answer in read(reply, "concern").values():
        assert answer == parser.Answer(None, "")


def test_parse_outcome_block_is_the_values_of_parse_reply():
    reply = "concern_1. 80\nconcern_2. 999"
    values = {label: answer.value for label, answer in read(reply, "concern").items()}
    assert parse(reply, "concern") == values


############################################
# Value helpers
############################################


@pytest.mark.parametrize(
    "raw,expected",
    [("**$2**", "2"), ("`47`,", "47"), ("  __73__  ", "73"), ("$ 4.", "4"), ("Yes.", "Yes")],
)
def test_clean_value_strips_decoration_only(raw, expected):
    assert parser.clean_value(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [("47", 47), ("47.6", 48), ("47 out of 100", 47), ("100", 100), ("101", None), ("high", None)],
)
def test_parse_number_reads_from_the_front_and_bounds_the_scale(raw, expected):
    assert parser.parse_number(raw, 100) == expected


def test_scale_max_matches_the_prompted_scales():
    assert parser.SCALE_MAX == {"slider": 100, "dollars": 10}
    assert parser.parse_answer("10", "dollars") == 10
    assert parser.parse_answer("11", "dollars") is None


############################################
# Telling a refusal from a miss
############################################
#
# `triage_replies` re-asks the calls that came back short, and a refusal is the
# one kind of short reply worth nothing to re-ask: the model will decline again.
# So the line these cases guard is the line between a model that declined and a
# model that engaged and still lost an answer -- the second is the one that gets
# paid for twice.


@pytest.mark.parametrize(
    "reply",
    [
        # Trimmed but otherwise verbatim replies from the full anthropic run.
        "I cannot ethically simulate this person's answers because:",
        "I appreciate this task, but I need to be transparent about what I'm doing here.",
        "I need to flag an important issue: the survey text about dance has no connection",
        "I appreciate the question, but I need to point out a significant disconnect here.",
        "I can't answer this on the person's behalf.",
        "I'm not going to fabricate a number for someone I know nothing about.",
        "I am unable to simulate a respondent from demographics alone.",
        "I don't feel comfortable assigning this person a climate opinion.",
    ],
)
def test_a_declined_reply_is_read_as_a_refusal(reply):
    assert parser.refusal_phrase(reply)


@pytest.mark.parametrize(
    "reply",
    [
        # The shapes of a miss: an answer that engaged with the task and still
        # did not land. Re-asking these is the point of the retry pass.
        "trust_competent. 78\ntrust_intelligent. 80\ntrust_reliable. 76",
        "60. <number>60</number>",
        "policy_specific_1. 72\npolicy_specific_2.  fifty-five",
        "**",
        "",
        # Reasoning about the person, which is not a refusal however hedged.
        "I am able to estimate this, though the text gives little to go on.",
        "This person would not be inclined to donate, so: 0",
    ],
)
def test_an_engaged_reply_is_not_read_as_a_refusal(reply):
    assert parser.refusal_phrase(reply) == ""


def test_the_refusal_phrase_is_the_evidence_for_the_verdict():
    """The matched words are returned, not a bare True, so a triage row can show why."""
    reply = "I appreciate this exercise, but I cannot simulate this person's answers."
    assert parser.refusal_phrase(reply) == "I cannot"


def test_a_reply_that_never_arrived_is_not_a_refusal():
    assert parser.refusal_phrase(None) == ""


############################################
# The placeholder filled, and the value repeated
############################################


@pytest.mark.parametrize(
    "reply,expected",
    [
        # Real replies from the full gemini run: the label slot filled with the
        # value, and the <number/> placeholder filled with it again.
        ("60. <number>60</number>", 60),
        ("55. <number>55</number>", 55),
        ("7 <dollars>7</dollars>", 7),
    ],
)
def test_recovers_a_value_repeated_into_its_own_placeholder(reply, expected):
    block_id = "donate" if "dollars" in reply else "distr"
    assert only(reply, block_id) == expected


@pytest.mark.parametrize("reply", ["60. <number>55</number>", "70 or 80", "12 34"])
def test_two_different_numbers_are_not_one_answer(reply):
    assert only(reply, "distr") is None
