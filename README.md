# Part B - Versioned Prompt Registry with Schema-Validated Evaluation and Model Migration

PCAM\* ZG516 Applied Generative AI - Assignment 2, Part B (individual) - Pratyusha Y N (2025paml614)

A production-shaped prompt registry for an **IT service desk** (Org-X, an illustrative organisation): four versioned prompts
(triage -> KB-grounded resolution -> SLA audit -> RCA/closure record), Pydantic v2 input/output contracts with
business-rule validators, a 24-case golden set, a one-command evaluation harness, and a cross-model comparison of
**Qwen3-8B, DeepSeek-R1-Distill-Qwen-14B and gpt-oss-20b** that ends in a per-prompt model assignment with
regression gates and a rollback plan. It extends our Assignment 1 project (context-grounded QA with refusal,
evidence and JSON validation).

## 1. Repository map (brief Section 4.7)

| Path | What it is |
|---|---|
| `registry/prompts/*.yaml` | 4 prompts, 5 versions (`ticket_triage` 1.0.0 and 1.1.0), one file per `id@semver` |
| `registry/registry.py`, `python -m registry` | load / list / get / render / diff / lint API and CLI |
| `schemas/*.py` | Pydantic v2 input/output models; business rules BR-T*, BR-R*, BR-S*, BR-C* |
| `data/golden_set.jsonl` | 24 checked cases (8 edge/adversarial), built from `data/golden_src/cases.yaml` |
| `data/golden_set_card.md`, `data/DATA_STATEMENT.md` | composition and provenance; data handling statement |
| `data/kb/kb_articles.yaml`, `data/sla_engine.py` | synthetic KB; SOP-7 reference engine that computes the SLA ground truth |
| `eval/evaluate.py`, `eval/metrics.py` | harness (first pass / local repair / re-prompt reported separately) and task metrics |
| `eval/summarise.py`, `eval/select_models.py`, `eval/gates.yaml` | summary tables; model-to-prompt selection; gates, canary and rollback |
| `eval/results/` | per-case logs (`<model>/<prompt>@<version>/cases.jsonl`), `summary.csv` per model and overall, `summary.md` |
| `models/config.yaml` | endpoints, quantisation, hardware, prices per model; `models/assignment.yaml` = selection result |
| `token_count.py` | proves >= 4,000 tokens with the Qwen3 (and gpt-oss) tokenizer -> `token_counts.csv` |
| `pipeline.py` | chained end-to-end run of the 4 prompts on one ticket |
| `notebooks/PartB_Colab_Runner.ipynb` | Colab T4 + Ollama runner used for the reported results |
| `tests/` | 59 tests: every validator, registry behaviour, golden set, harness on mock models |
| `report/report.md`, `report/build_report.py`, `report.pdf` | report source, builder (tables filled from results), PDF |
| `AI_DECLARATION.md` | declaration of AI-assistant use |

## 2. Setup (any machine, no GPU needed for steps 2-3)

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m registry lint                              # registry entries, few-shots and variants render and validate
python -m pytest -q                                  # 59 tests, offline
python token_count.py                                # downloads the Qwen3 / gpt-oss tokenizers from Hugging Face
python data/build_golden.py --check                  # re-validate the golden set
```

## 3. Reproduce the evaluation - ONE command

**a) Re-derive every reported number from the committed logs (no GPU, about 1 minute).** The per-case logs of
the reported runs are in `eval/results/<model>/<prompt>@<version>/cases.jsonl` (raw model output, parsed output,
validation errors, latency, tokens, metrics). From them:

```bash
python eval/summarise.py            # -> eval/results/summary.{csv,md}
python eval/select_models.py        # -> models/assignment.yaml and eval/results/model_selection.md
python report/build_report.py       # -> report.pdf (needs Edge or Chrome for the PDF; checks <= 8 pages)
```

Only the "Generated ..." timestamps change (checked on a fresh clone).

**b) Re-run the models (GPU with >= 16 GB, e.g. a Colab T4).** Install [Ollama](https://ollama.com), then:

```bash
ollama serve &                      # local server on http://localhost:11434 (set OLLAMA_HOST_URL to use another)
ollama pull qwen3:8b && ollama pull deepseek-r1:14b && ollama pull gpt-oss:20b
python eval/evaluate.py --model all --prompt all --prompt-version all
python pipeline.py --case TC15      # chained run with the selected model per prompt
```

The evaluate command runs every case of the golden set on every reported model (`default_eval_models` in
`models/config.yaml`) for every active prompt version, with the decoding fixed in the registry (temperature 0,
seed 42; the DeepSeek-R1 variant samples at T=0.6, top-p 0.95 with the same seed, following its model card), and
then regenerates the summaries as in (a). Each run is recorded in `eval/results/<model>/run_meta.json` (model
config, arguments, host, warm-up time); `eval/results/environment.txt` records the Ollama version, model
quantisations and GPU (taken in the 29 Nov session; the notebook installs the current Ollama release each session).
Do not expect byte-identical outputs: even at temperature 0 with a fixed seed, Ollama on a GPU gave a different
answer for the same request in two sessions (TC15 triage, resolver group), and a different GPU, Ollama release or
quantisation adds further variation. Compare a re-run with the reported one through the metrics and the gates in
`eval/gates.yaml`. Chained outputs of `pipeline.py` for TC04 and TC15 are in `eval/results/pipeline/` (their
latencies include loading the models, which swap between stages). The reported DeepSeek run was resumed after the Colab Ollama server stopped: two restarts
found the server down (warm-up 0.0 s in its `run_meta.json`), the API-error records they wrote were removed, and
those cases were re-run in the final session, so no reported case ended in an API error (`--resume` now does
this removal itself).

Useful options: `--model qwen3-8b`, `--prompt ticket_triage --prompt-version 1.0.0`, `--cases TC01,TC15`,
`--resume` (skip cases already logged), `--no-repair` (first pass only). Offline dry run without any LLM:
`python eval/evaluate.py --model mock-noisy --prompt all` (written to `eval/results_dryrun/`, never reported).

**On Google Colab (how the reported results were produced):** upload `partB-prompt-registry.zip` to
`MyDrive/`, open `notebooks/PartB_Colab_Runner.ipynb` on a T4 runtime and run the cells. The notebook installs
Ollama, pulls the models and runs one model per cell with `--resume`; all outputs stay on Google Drive.
If gpt-oss-20b does not fit on the T4, use `--model gpt-oss-20b-openrouter` or `gpt-oss-20b-groq` after setting the
API key in the environment (the same open weights, hosted; record the provider in the report).

## 4. Using the registry

```python
from registry import PromptRegistry
reg = PromptRegistry()
reg.list()                                               # ids, versions, owners, schemas, variants
p = reg.get("ticket_triage", version="1.1.0", model="deepseek-r1:14b")
p.params            # {'temperature': 0.6, 'top_p': 0.95, 'max_tokens': 4096, 'seed': 42, 'think': True}
msgs = p.render({"ticket": {...}}).messages              # input validated against TriageInput first
print(reg.diff("ticket_triage", "1.0.0", "1.1.0"))
```

`python -m registry show kb_resolution --model qwen3-8b --case TC20` prints the exact prompt for a golden case.

**Versioning policy.** MAJOR = output-contract change; MINOR = rules, examples or variants; PATCH = wording.
Published files are never edited: copy to `<id>@<new-version>.yaml`, add a changelog entry, run
`python -m registry lint`, `pytest` and the golden-set evaluation, and compare with `eval/gates.yaml`
(regression section) before setting `status: active`. `latest` resolves to the highest active version.

**Model variants.** The model name is normalised (`deepseek-r1:14b` -> `deepseek-r1-14b`) and the longest
`model_variants` key that is a prefix wins (`deepseek-r1`). Variants change parameters (`think`, temperature,
token budget), the chat layout (DeepSeek-R1: no system prompt) and the reasoning-tag handling.

## 5. Data, privacy and AI use

All data is synthetic with masked identifiers; see `data/DATA_STATEMENT.md`. Only open-weight models are used
for the reported results. The use of an AI coding assistant is declared in `AI_DECLARATION.md`.
