.PHONY: help check clean manifest zenodo_citation

help:
	@echo "make check                  validate this submission (files, metadata, data)"
	@echo "make clean                  clean the raw Tier-1 export in raw_data_deposit/ into predictions/"
	@echo "make clean INPUT=raw.csv    clean a specific raw export instead"
	@echo "make manifest               fingerprint predictions/ and record them in metadata.json"
	@echo "make zenodo_citation        (re)generate .zenodo.json from metadata.json (Zenodo deposit metadata)"
	@echo ""
	@echo "make requirements           install/update the Python conda environment"
	@echo "make starter                build the 48-cell demographic grid -> data/starter/"
	@echo "make prompts                build every prompt -> data/interim/prompts.csv (no API calls)"
	@echo "make pilot                  one demographic cell, all conditions (price the full run)"
	@echo "make simulate               starter + the full grid -> data/"
	@echo "make simulate REPLICATES=4  ...sampling 4 respondents per cell, split by intervention"
	@echo "                            override with e.g. CLIENT=openai MODEL=gpt-5.6-terra CELL=N_D_e2"
	@echo "                            see run.txt for the same sequence as plain commands"
	@echo "make triage                 split the calls that came back short into skipped vs refused"
	@echo "make retry                  re-ask the skipped ones (make retry DRY_RUN=1 to price it)"
	@echo "make predict                answers.csv -> predictions/ (Tier 2 or 3, per metadata.json)"

check:
	Rscript scripts/check.R

clean:
	@if [ -n "$(INPUT)" ]; then Rscript scripts/clean.R "$(INPUT)"; else Rscript scripts/clean.R; fi

manifest:
	Rscript scripts/manifest.R

zenodo_citation:
	Rscript scripts/zenodo_citation.R

################
# NEW COMMANDS #
################

## Install Python dependencies
.PHONY: requirements
requirements:
	conda env update --name silicon-sample-submission --file environment.yml --prune

# Simulation knobs. Override on the command line, e.g.
#   make simulate CLIENT=openai MODEL=gpt-5.6-terra
CLIENT ?= anthropic
MODEL  ?= claude-sonnet-5
RUN     = python -m silicon_sample_submission.run_batch_pipeline \
              --client $(CLIENT) --model $(MODEL)

STARTER = data/starter/demographic_cells.csv

# The demographic cell used by `make pilot`.
CELL ?= W_R_e4

# Simulated respondents per demographic cell. One replicate over the whole grid
# is 48 * 19 * 13 = 11,856 rows, which fits the 20,000-row per-batch cap; more
# than one does not, so `simulate` splits by intervention above REPLICATES=1.
REPLICATES ?= 1

# Override to run a subset, e.g. make simulate INTERVENTIONS="planarian gibbon".
INTERVENTIONS ?= planarian cockroach fish haddock jaguar parrotfish chicken \
                 wildfowl partridge dog gibbon llama prawn orangutan aardvark \
                 hummingbird neckties baseball dances

## Build the 48-cell demographic grid (2 races x 4 parties x 6 education levels)
.PHONY: starter
starter: $(STARTER)

$(STARTER): notebooks/create_starter.ipynb
	jupyter nbconvert --to notebook --execute --inplace notebooks/create_starter.ipynb

## Every prompt the full grid would send, with no API calls and no key needed.
## Read this before spending anything.
.PHONY: prompts
prompts: starter
	$(RUN) --prompts-only --replicates $(REPLICATES)

## One demographic cell, all 19 conditions, all 13 question sets (247 calls).
## Run this first: read data/raw/info_BATCH_RESPONSE_*.json for the measured
## cost, then multiply by 48 cells to price the full grid.
.PHONY: pilot
pilot: starter
	$(RUN) --cells $(CELL) --replicates $(REPLICATES)

## Full grid. One replicate fits a single batch; more is split by intervention.
.PHONY: simulate
simulate: starter
	@if [ "$(REPLICATES)" -le 1 ]; then \
		$(RUN) --replicates 1 || exit 1; \
	else \
		for iv in $(INTERVENTIONS); do \
			$(RUN) --replicates $(REPLICATES) --intervention-ids $$iv || exit 1; \
		done; \
	fi

## Split every call that came back short into the two files below, per model:
##   data/interim/prompts_retry_<client>_<model>.csv     skipped -- worth re-asking
##   data/interim/prompts_refused_<client>_<model>.csv   the model declined
## Both carry the prompt that was sent, so the retry file is a batch input.
## Every model that has been run is triaged; narrow it with CLIENT_ONLY=openai.
## (Not CLIENT, which defaults to anthropic and would silently hide the rest.)
.PHONY: triage
triage:
	python -m silicon_sample_submission.triage_replies $(if $(CLIENT_ONLY),--client $(CLIENT_ONLY),)

## Re-ask the skipped calls and merge what comes back into answers.csv. The
## retry's reply replaces the whole question set it re-asked, not just the item
## that was blank. Price it first with make retry DRY_RUN=1, which writes the
## batch file and submits nothing.
.PHONY: retry
retry:
	python -m silicon_sample_submission.run_retry_batch \
	    $(if $(CLIENT_ONLY),--client $(CLIENT_ONLY),) $(if $(DRY_RUN),--dry-run,)

## Aggregate data/interim/answers.csv into the submission file(s). Tier and
## file names come from metadata.json (team_id, tier, entry); override with
## e.g. make predict TIER=3, or --version to bump the v<n> counter by hand.
##
## NOTE: `make clean` is the Tier-1 path and expects a Qualtrics-shaped export
## in raw_data_deposit/. This pipeline is Tier 2/3, so it does not use it.
.PHONY: predict
predict:
	python -m silicon_sample_submission.build_predictions $(if $(TIER),--tier $(TIER),)
	@echo "Now run: make manifest && make check"

