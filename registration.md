# Silicon Sample Benchmark — method registration form

Fill in every item before the prediction lock; this file ships inside your repo's Zenodo release
(see the README's _Deposit_ step). This form covers **one entry** (one repo / one Zenodo release,
`primary` or `secondary-k` — see the README's _What counts as a submission_); if you submit several
entries, fill one form per entry. Items marked **★**
must be disclosed **fully publicly** (never escrowed or withheld). Items marked **†** must be at
minimum escrowed — they may be sealed from the public, but never withheld from the core team. Items
not applicable to your approach: write `N/A`. When several models serve different pipeline stages, complete the model
sections (B) once per model. See the call's _Disclosure policy_ for escrow rules.

---

## 0 · Approach identity and output

- **0.1 Team ★** — name, the one or two members (teams are at most two, unless a larger team was approved on request), affiliations, corresponding contact:
  Gati Aher
  Phd Student
  Machine Learning Department
  Carnegie Mellon Univeristy
  gaher@cs.cmu.edu

Rosa I. Arriaga
Associate Professor,
School of Interactive Computing
Georgia Institute of Technology
arriaga@cc.gatech.edu

- **0.2 Plain-language summary ★** — one paragraph, what the approach does (not how):
  We use a **minimal silicon subject** apporach. The zero-shot prompt includes (1) political party, (2) race (limited to white vs. non-white), (3) education levels, (4) intervention text, and (5) a set of survey questions corresponding to one outcome. We run a batch of prompts, one for each combination of party x binary race x education level.

- **0.3 Submission tier & approach family ★** — tier (1/2/3); family (e.g. per-respondent simulation / agent / direct forecast; single model / ensemble / multi-agent; zero-shot / literature-conditioned):
  Tier 2 / per-respondent simulation / single model / zero-shot.

- **0.4 Pipeline diagram** — ordered steps from raw inputs to submitted file:
  Raw Inputs -> Fill in Zero-Shot Prompt Template -> Batch API -> Download Batch Response.

- **0.5 Coverage ★** — number of respondents/cells/estimates; mapping to conditions. Full coverage is required: every submission predicts **all 16 interventions and all 13 outcomes** (partial coverage is not accepted). Confirm here:
  Total number of estimates: 4 parties x 2 races x 6 education levels x 19 interventions (16 interventions + 3 controls) x 13 outcomes = 11856.

Total number of respondents = 1 respondent x 48 cells.

Full coverage acquired.

## A · Scope of LLM use

- **A.1 Purpose** — every workflow stage where LLMs are used:

1. Intital Research. We used ChatGPT (online website) used to summarize literature and rank interaction effects between moderators. We used this to eliminate moderators that had weak connection to climate change beliefs.

2. Initial Prompting. We used ChatGPT and Anthropic Sonnet-5 (online website) to check the face validity of two prompting approaches: the zero-shot, minimal prompting approach, and a more involved multi-stage prompt. We saw that our multi-stage prompts tended to introduce story-lines and settings that seemed inplausible to us and did not produce results that seemed that different from the zero-short, minimal prompting approach. We decided to go with the minimal prompting approach after doing this face validity check with three cells.

3. Clustering Outcomes and Possible Effects. We used ChatGPT and Anthropic Sonnet-5 (online website) to cluster (i) the titles of each intervention, and (ii) texts of each intervention, and make an inference about what each intervention / set of interventions were trying to do. We used this to get a better understanding of the challenge, but this did not influence the design of the minimal silicon sample prompt.

4. Parsing LLM Responses. We used Claude Code with the Opus model to scan model responses and write regex parsers to extract the numeric or multiple choice values from the LLM responses. Opus wrote tests to check the regex.

5. Adapting existing LLM Batch Pipeline Code. We used Claude Code with the Opus model to adapt Batch calling API code we had used for previous LLM-as-Judge project. Opus wrote tests to check the pipeline logic.

- **A.2 Degree of automation ★** — confirm fully automated, no human in the loop at prediction time; note any exception:
  No human in the loop at prediction time.

## B · Model / system details (once per model)

- **B.1 Model name(s)** — exact identifiers incl. provider, size, version/timestamp, source link:
  Provider: Google
  Model Version: "gemini-3.5-flash-lite"
  Source Link: https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite

- **B.2 Access & context mode** — API/web/local; API name + version; chat vs stateless; exact call dates:
  API; Google Batch API https://ai.google.dev/gemini-api/docs/batch-api
  Stateless.
  Time-Stamp: 2026-08-27T04:07:35.730678Z

{"event": "submitted", "logged_at": "2026-08-27T04:07:35.730678Z", "run_id": "6285815c-2a6b-4fac-ae20-6a9fb04624f4", "client": "google", "model": "gemini-3.5-flash-lite", "batch_id": "batches/huod4vrkd8w1l8ys4as3yt8pymsh9cbzi05e", "display_batch_name": "sim_c-all_i-all_q-all", "num_requests": 11856}

- **B.3 Configuration** — temperature, top-p/top-k, max tokens, penalties, stop sequences, seeds, reasoning effort, completions per item:
  Max Tokens: 20_000
  Reasoning Effort: Low
  Completions: 1 per item

- **B.4 Customization** — fine-tuning, RAG, prompt optimization, tool use, web search, agentic scaffolds (cross-ref H):
  N/A

- **B.5 Persistent memory** — across interactions? what persisted:
  N/A

- **B.6 Inference stack** — for local models: serving framework + version, quantization, hardware:
  N/A

- **B.7 Ensembles** — members + exact aggregation rule:
  N/A

## C · Prompts

- **C.1 Exact prompts** — verbatim text or link to deposited file; were they iteratively refined? pre-specified vs in response to outputs:
  {"custom_id": "W_R_e1_R1_neckties_trustp_G", "request": {"contents": [{"parts": [{"text": "Imagine a person who is:\n\n- white\n- Republican\n- Did not finish high school\n- 18 years or older\n\nSimulate how this person will answer questions after reading the following text.\n\n**Survey Text:**\nNeckties date back hundreds of years, coming into existence as the direct result of a war. In 1660, in celebration of its hard-fought victory over the Ottoman Empire, a regiment from Croatia (then part of the Habsburg Monarchy) visited Paris. The soldiers were presented as heroes to Louis XIV, a monarch well known for his tendency toward personal adornment. The officers of this regiment were wearing brightly colored handkerchiefs fashioned of silk around their necks. These neck cloths - which probably descended from the Roman fascalia worn by orators to warm the vocal chords - struck the fancy of the king, and he soon made them an insignia of royalty as he created a regiment of Royal Cravattes. Vanity reigns supreme. The word \"cravat,\" is derived from the word \"Croat.\"\n\nIt wasn't long before this new style crossed the channel to England. Soon, no gentleman would have considered himself well-dressed without sporting some sort of cloth around his neck-the more decorative, the better. At times, cravats were worn so high that a man could not move his head without turning his whole body. There were even reports of cravats worn so thick that they stopped sword thrusts. The various styles knew no bounds, as cravats of tasseled strings, plaid scarves, tufts and bows of ribbon, lace and embroidered linen all had their staunch adherents.\n\nHow can we account for the continued popularity of neckties? For years, fashion historians and sociologists predicted their demise - the one element of a man's attire with no obvious function. Perhaps they are merely part of an inherited tradition. As long as world leaders continue to wear ties, the youth of the world will follow suit and ties will remain a key component to any man's professional wardrobe. Moreover, the adaptability of neckties to various styles and occasions ensures their enduring relevance in the ever-evolving landscape of men's fashion.\n\n**Questions**\n\n[trust_post \u00b7 slider 0\u2013100] How much do you trust climate scientists?\n0 = not at all \u2026 100 = very strongly\n\nAnswer the question with a number."}]}], "system_instruction": {"parts": [{"text": "Read the text, then answer the questions.\nAnswer the question with a number in the range of 0\u2013100.\n\nExpected format:\n\n<user_query>\nImagine a person who is ...\n<demographic_information/>\n\n**Survey Text**\n<article/>\n\n**Questions**\n<question_list/>\n</user_query>\n\n<assistant_response>\ntrust_post. <number/>\n</assistant_response>"}]}, "generation_config": {"thinking_config": {"thinking_level": "low", "include_thoughts": true}, "max_output_tokens": 20000}}}

silicon-sample-submission-gemini/raw_data_deposit/raw/BATCH_REQUESTS_sim_c-all_i-all_q-all_google_gemini-35-flash-lite.jsonl

- **C.2 System-wide instructions**:

Read the text, then answer the questions.\nAnswer the question with a number in the range of 0\u2013100.\n\nExpected format:\n\n<user_query>\nImagine a person who is ...\n<demographic_information/>\n\n**Survey Text**\n<article/>\n\n**Questions**\n<question_list/>\n</user_query>\n\n<assistant_response>\ntrust_post. <number/>\n</assistant_response>

- **C.3 Prompt-design rationale** — brief rationale for the prompt design: why prompts were structured as they were, and the reasoning behind major design choices (recommended, not required):
  Well structured, human-readable, cheap.

## D · Persona / profile construction (Tiers 1–2)

- **D.1 Profile source** — source of demographic profiles you constructed: a public survey (e.g. GSS / ANES / Census), other survey, fully synthetic, or none. The benchmark ships no participant pool; report how you built yours, incl. condition assignments:
  None, as weighting depends on the survey's sampling method, which we did not have enough detail on.

- **D.2 Profile verbalization** — which variables, rendered how (template vs generated narrative; if generated: model + prompt):
  Template: (1) political party, (2) race (limited to white vs. non-white), (3) education levels

- **D.3 Assignment & weighting** — number of personas, assignment to conditions (your responsibility, all 17 conditions), reuse, weighting/matching:
  48 Combinations of variables: 4 parties x 2 races (white vs. non-white) x 6 education levels.

## E · Stimulus and survey administration

- **E.1 Stimulus presentation** — verbatim vs paraphrase; how state-contingent content is handled:
  Verbatim

- **E.2 Survey walk-through** — one item/call vs blocks vs whole survey; context carry-over; item/option ordering & randomization; scale display; attention/comprehension handling:
  One intervention text x outcome questions per call. Zero-shot, single-stage prompt.

- **E.3 Response elicitation** — free text / constrained choice / structured output / token log-probabilities (if logprobs: normalization & mapping):
  Structured output directly corresponding to the survey text.

## F · Stochasticity and aggregation

- **F.1 Runs & seeds** — runs per respondent/item/estimate; seeds; reproducibility under identical settings:
  1 run per respondent/item.

- **F.2 Aggregation rule** — how multiple generations become submitted values (mean/median/mode/first/sampled/…):
  First.

## G · Validation & post-processing

- **G.1 Human validation** — any human review of outputs (often N/A):
  N/A

- **G.2 Post-processing** — parsing rules; handling of refusals/malformed/missing/out-of-range; exclusions; for approaches that generate individual responses, the resulting effective N per condition (descriptive disclosure, not a scoring input):
  Regex parsing.

Re-run malformed/missing per cell x intervention x outcome until get a correctly formed outcome.

Do not re-run refusals (e.g., "I cannot generate poltically biased text"). These are expensive and go beyond the model provider's intended terms of use. Anthropic's haiku refused to answer specifically for the 3 control conditions.

- **G.3 Calibration corrections** — any post-hoc scaling/shifting/debiasing and exactly what data it was fit on (cross-ref H/I):
  N/A

## H · Learning and conditioning components

- **H.1 Fine-tuning data** — exact corpus (hashes/DOIs), hyperparameters, checkpoints:
  N/A

- **H.2 Context & retrieval corpora** — exact document set in context / indexed, archived in the deposit:
  N/A

## I · Data inputs, blinding, and competing interests

- **I.1 Competing interests ★** — funding, in-kind compute/model access, relationships with LLM-interested entities:
  None

- **I.2 External human data †** — all external human datasets that informed the approach anywhere (training/fine-tuning/retrieval/ICL/calibration):
  None

- **I.3 Blinding attestation ★** — **mandatory.** Signed attestation that no team member accessed, solicited, or was shown any human outcome data from this study, including pilots, before the prediction lock:
  No team member accessed, solicited, or was shown any human outcome data from this study, including pilots, before the prediction lock.

- Gati Aher and Rosa I. Arriaga

- **I.4 Contamination note †** — training cutoff of every model vs public release dates of this project's materials; note any known exposure:
  Gemini gemini-3.5-flash-lite
  Latest Updates: July 2026

OpenAI GPT-5.6 Luna
Latest Updates: Feb 16, 2026 knowledge cutoff

## J · Internal selection procedure

- **J.1 Design-space search †** — how the final pipeline was chosen: how many configurations tried, internal validation criterion, what data it ran against:
  The two authors agreed that they wanted to create the cheapest, most accessible method possible. We tried two main configurations. Our main internal validation criteria were: (1) plausibility/face validity, and (2) alignment with trends reported in Pew Research (e.g., Democrat more likely than Republican to agree that climate change was caused by human activity.)

The two authors contrasted the face validity of a multi-step narrative pipeline vs. the minimal silicon sampling prompt.
Both agreed that over three personas (cells of party x race x education level), the narrative pipeline seemed to introduce implausible settings and behaviors. Thus a multi-stage narrative prompt was not worth the extra cost.

The two authors agreed that this survey was checking more instinctual, subliminal patterns rather than problem-solving. Thus, reasoning tokens were not worth the extra cost.

The two authors agreed that this survey was targeting how a person would act alone (e.g., while filling out a survey). Thus, multi-narrative stories or multi-agent debating, multi-perspective pipelines were likely not needed.

## K · Reproducibility & frozen artifacts

- **K.1 Code & materials** — link/DOI, secrets removed, determinism/seeds documented (also record the link in `metadata.json` → `code_repository` / `code_doi`):
  Code Link: https://github.com/GatiAher/silicon-sample-submission_gemini-35-flash-lite

- **K.2 Raw output logs †** — complete unprocessed model responses archived, hashed, time-stamped (required for Tiers 1–2, public or escrowed; Tier 3 where intermediate generations exist; oversized logs may be a separate linked Zenodo upload):
  silicon-sample-submission-gemini/raw_data_deposit/raw/BATCH_RESPONSE_sim_c-W_R_e4_i-all_q-all_google_gemini-35-flash-lite.jsonl

- **K.3 Computational resources** — API-call counts, total tokens, cost, compute time:
  API-call counts: 11856
  Input tokens: 9461056
  Output tokens: 878242
  Input tokens cost: $1.42
  Output tokens cost: $1.10
  Rate_BATCH_PRICE_PER_MTOK: {
  "gemini-3.5-flash-lite": {"input": 0.15, "output": 1.25}
  }
  Batch submitted at 2026-08-27T04:07:35.730678Z
  Batch completed at 2026-08-27T04:14:37.682732Z
  Compute Time: Less than 7 minutes (+- minute, polled API to download every 60 seconds)

## L · Disclosure class

Each item above is deposited as **public**, **escrowed** (sealed from the public but available to the
core team and auditors under confidentiality, with a public SHA-256 hash + timestamp so the lock is
still verifiable — an embargo with a sunset date is encouraged), or **withheld** (permitted only for
items marked neither ★ nor †). Your entry's class is set by its **most restricted item** and recorded
in `metadata.json` → `disclosure_class` (and `escrow_doi` if anything is escrowed):

- **A · Open** — all items public. Full results-table standing; all features enter the design-choice analysis.
- **B · Escrowed** — some items sealed but every item is available to the core team/auditors under confidentiality. Full standing with an _escrowed_ badge; only publicly disclosed features enter the design-choice analysis.
- **C · Sealed** — one or more permitted items withheld even from escrow. Scored and reported with a _not independently verifiable_ flag; excluded from the approach catalogue and design-choice analysis.

★ items must always be public (never escrowed or withheld); † items must be at minimum escrowed. Full
policy: <https://janpfander.github.io/llm_predictions_megastudy/#disclosure>
