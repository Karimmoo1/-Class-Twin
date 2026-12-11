.PHONY: api web test-api install test test-live test-forced test-tashkeel test-grounding phase1 live latency clean

PY ?= python

install:            ## install dependencies and the package (editable)
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

test: test-live test-tashkeel test-grounding test-forced test-api   ## all offline tests (no key, no audio, no GPU)

test-live:          ## greetings, conversation, Egyptian Arabic, crash fallback
	$(PY) -m tests.test_live_layer
test-tashkeel:      ## harakat step
	$(PY) -m tests.test_tashkeel
test-grounding:     ## the claim-grounding self-test
	$(PY) -m class_twin.agent.grounding
test-forced:        ## the 5 required Phase 2 tests + 3 extra (writes outputs/live/forced_tests_output.txt)
	$(PY) -m tests.forced_tests

test-api:           ## event bus, web controls, API and demo mode
	$(PY) -m tests.test_api

api:                ## dashboard server on http://127.0.0.1:8010
	$(PY) -m class_twin.api.app
web:                ## dashboard on http://localhost:3010 (needs: cd frontend && npm install)
	cd frontend && npm run dev

phase1:             ## Phase 1: the 8 typed test questions (needs GROQ_API_KEY)
	$(PY) -m class_twin.cli.phase1_tests --mode text
live:               ## talk to it without any audio output
	$(PY) -m class_twin.cli.live --dry --source mic
latency:            ## latency table from the logs in outputs/live/
	$(PY) -m class_twin.live.latency_report

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
