# The simulation pipeline

One call per demographic cell × replicate × condition × question set. Each call
is self-contained — there is no chain, no carry-over text, and no state between
calls. The model is given who the person is, the survey text they read, and the
questions they answer, and it answers in one response.

## Variable scheme

Fill these three slots for each simulated respondent ("cell"):

- {RACE} — "white" or "non-white"
- {POLITICAL_AFFILIATION} — 1=Republican, 2=Democrat, 3=Independent, 4=Other
- {EDUCATION_LEVEL} — a person-facing description of the codebook level:

  | code | codebook level                        | said in the prompt as                                 |
  |------|---------------------------------------|-------------------------------------------------------|
  | 1    | Less than high school                 | Did not finish high school                            |
  | 2    | High school diploma / GED             | Finished high school and started working              |
  | 3    | Some college or Associate's degree    | Took some college classes or earned a two-year degree |
  | 4    | Bachelor's degree                     | Has a four-year college degree                        |
  | 5    | Master's degree / Professional degree | Has an advanced degree in a profession or a field of study |
  | 6    | Doctorate degree / Ph.D.              | Has a doctorate and works in or around research       |

  The codebook strings are the submission levels and are what the exported data
  carries; the descriptions are only what the respondent is told about
  themselves. Both live in `simulation_prompts.py` (`EDUCATION`,
  `EDUCATION_DESCRIPTIONS`).

{SURVEY_TEXT} is one of the 19 condition stimuli, and {QUESTION_LIST} is one of
the 13 question sets below.

## The prompts

Both prompts adapt to the question set being asked: the answer instruction, the
scale tag in each bracket, and the expected-format example all follow from that
set's scale (0–100 slider, $0–$10, or Yes/No) and its item list.

### System prompt

```
Read the text, then answer the questions.
{ANSWER_INSTRUCTION}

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
{ANSWER_LINES}
</assistant_response>
```

`{ANSWER_INSTRUCTION}` is one of:

- `Answer each question with a number in the range of 0–100.` (multi-item slider set)
- `Answer the question with a number in the range of 0–100.` (single-item slider set)
- `Answer the question with a whole dollar amount in the range of $0–$10.` (donation)
- `Answer the question with Yes or No.` (newsletter)

`{ANSWER_LINES}` is one line per item in the set, e.g. for the primary outcome:

```
trust_competent. <number/>
trust_intelligent. <number/>
trust_qualified. <number/>
trust_honest. <number/>
trust_ethical. <number/>
trust_sincere. <number/>
trust_concerned. <number/>
trust_improve. <number/>
trust_considerate. <number/>
trust_feedback. <number/>
trust_transparent. <number/>
trust_attention. <number/>
```

### User prompt

```
Imagine a person who is:

- {RACE}
- {POLITICAL_AFFILIATION}
- {EDUCATION_LEVEL}
- 18 years or older

Simulate how this person will answer questions after reading the following text.

**Survey Text:**
{SURVEY_TEXT}

**Questions**

{QUESTION_LIST}

{CLOSING_INSTRUCTION}
```

### Answer labels

Qualtrics suffixes most single-response items with `_1` (`trust_competent_1`,
`concern_1_1`). The suffix is noise to the model and invites off-by-one answers,
so the prompt asks for the stem — `trust_competent`, `concern_1` — and the
parser maps it back to the Qualtrics label on the way into `answers.csv`.
`answer_labels()` raises if stripping the suffix would ever make two items share
a label; today it does not. Items that never carried the suffix (`donation`,
`newsletter`, `funding_5`) are used as-is.

Answers are matched by label rather than by position, so a reordered or partial
response still lands on the right items. `parser.py` then recovers the shapes a
model reaches for anyway — the echoed `<assistant_response>` tag, a bolded value,
a mistyped label, a range instead of a point estimate, a lone answer buried in
reasoning, the `<number/>` placeholder kept beside the value that filled it — or
filled with the value and repeated in front of it (`60. <number>60</number>`) —
a number spelled out in words (`fifty-five`), and the one-line-per-item reply where
a single label is wrong. What it will not do is guess: anything missing, unparseable, ambiguous, or out of range
is written as blank, with the text that could not be read kept in the
`unparsed_text` column, and counted per condition in the run's warning line.

Which condition the misses fall on is the point of that breakdown. A Tier-3
effect is an intervention condition minus the control one, so misses piled onto
one condition cost more than the same number spread evenly — and models do pile
them up, balking at the control fillers, which ask about climate scientists
after a text about neckties.

## Question sets

Thirteen sets, one per construct, together covering the 44 scored items exactly
once. Item wording, scales, and block intros are read from `codebook.csv` and
`survey/questionnaire.txt` — the table below is the grouping, not the source of
truth.

| id        | target_label             | items | scale     |
|-----------|--------------------------|-------|-----------|
| `trustmd` | `trust_multidimensional` | 12    | 0–100     |
| `trustp`  | `trust_post`             | 1     | 0–100     |
| `distr`   | `distrust_post`          | 1     | 0–100     |
| `fund`    | `funding_perceptions`    | 1     | 0–100     |
| `polrole` | `policy_role_mean`       | 4     | 0–100     |
| `inst`    | `inst_trust_mean`        | 5     | 0–100     |
| `belief`  | `belief_post`            | 1     | 0–100     |
| `concern` | `concern_mean`           | 3     | 0–100     |
| `polgen`  | `policy_general`         | 1     | 0–100     |
| `polspec` | `policy_specific_mean`   | 7     | 0–100     |
| `behav`   | `behavior_mean`          | 6     | 0–100     |
| `donate`  | `donation_ams`           | 1     | $0–$10    |
| `news`    | `newsletter_signup`      | 1     | Yes / No  |

The primary outcome (`trustmd`) is rendered with the questionnaire's own
sub-headings — Competence, Integrity, Benevolence, Openness — above the items
they group.

Two sets need something the codebook alone does not give:

- `fund` and `news` carry trailing parentheticals in `codebook.csv` describing
  how the value is recoded during cleaning. Those are bookkeeping, not survey
  text, and are stripped before the item is shown.
- `news` asks whether the respondent subscribed *on the previous page*. That
  offer page is reproduced verbatim in `survey/questionnaire.txt` and is
  prepended to this set's question list, because the item is otherwise
  unanswerable in a single call.

## Conditions

Nineteen: 16 interventions plus 3 control fillers, read from
`survey/condition_codenames.csv` and `survey/questionnaire.txt`. Each is keyed
by a short slug (the animal of its first code-name pair, e.g. `planarian`).

One arm needs composing rather than quoting. "Extreme weather predictions" is
state-adaptive: a participant sees an intro plus exactly one of four case texts,
chosen by their home state. Our respondents have no state, so they get the
"Prefer not to say" path — the generic intro plus Case 4 — and none of the
case-assignment scaffolding.

## What a run writes

    data/interim/prompts.csv   every built row: demographic variables, the
                               condition, the question set, and the exact
                               system and user prompt that was sent
    data/interim/answers.csv   one row per scored item, with the demographic
                               and condition columns carried alongside, the
                               `client` that answered, and `unparsed_text`
                               holding the reply behind a blank

Both accumulate across invocations, keyed on the row key
(`{cell_id}_R{replicate}_{condition_slug}_{block_id}_{client}`), so a run split
by `--intervention-ids` builds up the same tables a single run would.

The client is part of that key on purpose: the same cell answering the same item
under two models is two answers, not a rewrite of one, so `answers.csv` holds
every model that has been run. `make predict` therefore refuses to build a
submission while more than one is present — pick one with `--client`, since
pooling them would average several simulations into one cell mean.

Parsing is free and repeatable: the response JSONLs stay in `data/raw`, so
`python -m silicon_sample_submission.reparse_answers` rebuilds `answers.csv`
from every run that has already happened. That is the way to apply a parser
change without re-submitting a batch.

## Skipped, refused, and what is worth asking twice

A blank has two causes, and only one of them is worth paying for again.
`make triage` (`triage_replies.py`) reads the response JSONLs back and splits
every call that came back short into two files per model:

    data/interim/prompts_retry_<client>_<model>.csv     skipped
    data/interim/prompts_refused_<client>_<model>.csv   refused

A call is **refused** when the provider blocked or filtered the reply, or when
the reply text declines the task in the first person — *"I cannot ethically
simulate this person's answers"*, *"I need to flag an important issue: the
survey text about dance has no connection to the questions"*. Asking again gets
the same refusal, and the refusal is itself a result: in the full haiku run all
48 of them fall on `neckties`, `baseball` and `dances`, which are the three
control fillers. The matched phrase is kept in the file's `refusal_phrase`
column, because the judgement is a heuristic over free text and the evidence has
to travel with the verdict.

A call is **skipped** when the model engaged and the answer still did not come
back — it dropped an item, invented a label for one (`trust_reliable`), wrote
the number in words, or trailed off. That is what `make retry`
(`run_retry_batch.py`) re-asks. Both files carry the full prompt row, so the
retry submits the prompts the run actually sent rather than a rebuilt
approximation of them.

Only calls that left an item blank are triaged at all: a reply that answered
every item is an answer, whatever else it says around it.

The retry pass writes its own pair of batch files, so it sits beside the run it
is filling in rather than overwriting it or being skipped by the resume check:

    data/raw/BATCH_REQUEST_RETRY_<batch>_<client>_<model>.jsonl
    data/raw/BATCH_RESPONSE_RETRY_<batch>_<client>_<model>.jsonl

`<batch>` carries a digest of the exact set of calls being re-asked, so running
the retry twice resumes the same batch, and a later pass over what is still
missing gets a file of its own.

Its answers merge into `answers.csv` on the usual row key, and the retry's reply
**replaces the whole question set** it re-asked — every item of it, not only the
one that came back blank. A retry is a fresh, independent call, and one
respondent's answers to one question set have to come from one call; splicing
the recovered item into the original reply would make a set no model ever gave,
and the composite means in step 1 would be averaging two respondents as one.

The cost of that is real: a second reply can lose an item the first one had, if
it names that item differently. `make triage` shows it as skipped again, so
nothing goes quiet. `reparse_answers` reads the retry responses after the runs
they followed for the same reason — parsed the other way round, the run's own
reply would land back on top of the one that was paid for to supersede it.

## From answers to the submission files

`make predict` (`silicon_sample_submission/build_predictions.py`) aggregates
`answers.csv` into the benchmark's Tier-2 files — or Tier-3 with `TIER=3`.
Tier and file names come from `metadata.json` (`team_id`, `tier`, `entry`).

    predictions/<team_id>_T2_<entry>_v1_cells_main.csv       221 cells
    predictions/<team_id>_T2_<entry>_v1_cells_moderator.csv  5,967 cells
    predictions/<team_id>_T3_<entry>_v1.csv                  208 effects

Three steps:

1. **Respondent-level outcomes.** One row per `cell_id × replicate ×
   condition` — each call is independent, so the same cell answering two
   conditions is two respondents, not one person measured twice. The 13
   outcomes are built from the raw items exactly as `clean.R` builds them:
   `funding_perceptions = 100 − funding_5`, newsletter 1/2 → 1/0, and the
   composite means. `trust_multidimensional` is the mean of the four facet
   means, not the grand mean of 12 items, so a missing item cannot silently
   reweight a facet.
2. **Main cells.** `condition × outcome` means over the grid. The three
   control fillers pool into the single `control` label. Means are
   **unweighted** — every cell counts once, so the implied population is
   uniform over race × party × education rather than census-representative.
3. **Moderator cells.** `condition × moderator level × outcome`, for all six
   scored moderators.

### What the moderator file can and cannot claim

The grid varies **race, party, and education** only, so those are real
marginals of the simulation. `gender`, `age_band`, and `income` are never
simulated, so every one of their cells repeats the main-file condition mean —
the benchmark's sanctioned prediction of *no moderation for this group*
(`FAQ.md`). `race` is simulated as white / non-white, so the one white level
takes the white marginal and all four non-white levels take the non-white
marginal.

So of the 5,967 moderator cells, **3,315** (race, party, education) come from
simulated subgroups and **2,652** (gender, age_band, income) repeat the
condition mean. Within race the fan-out means only two distinct marginals are
predicted across the five levels. The repeated cells are honest no-moderation
predictions and are scored as such.

The builder refuses to write a file that `make check` would reject — an
incomplete grid, a duplicate cell, an `NA`, or a mean outside its outcome's
native scale all stop the run with the offending cells named.

Then `make manifest` (fingerprints into `metadata.json`) and `make check`.
