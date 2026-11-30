# Declaration of AI-assistant use (constraint 17)

**Tool.** Claude Code (Anthropic) in VS Code, used as a coding assistant in November 2026. It was **not** used
to produce any reported result: all evaluated outputs come from the open-weight models listed in
`models/config.yaml`.

**What the assistant produced.**
- Code: the registry API and CLI, the Pydantic schema code, the evaluation harness, metrics, inference clients,
  summary and selection scripts, tests, the Colab notebook and the report builder.
- First drafts of the domain content, based on the author's choice of an IT service-desk use case: the prompt
  texts, the business-rule wording, the synthetic KB articles, the golden-set cases and labels, the data
  statement, the golden-set card, the figures, the README and the report sections that do not depend on results.
- Troubleshooting of the Colab runs and the resulting harness changes (untimed warm-up call, clearer validator
  messages after the smoke test, re-running API-error cases on resume, starting Ollama in its own session).
- In the final review: checked the report text against the results and corrected one claim, and re-checked the
  three golden labels the models disputed most (none changed).
- At the author's request on the due date (30 Nov 2026), it drafted the remaining report text from the per-case
  logs - the Org-X context and baseline paragraphs, the golden-set review note, the error analysis, the version
  comparison, the model-selection justification, the reflection and the report's declaration paragraph - and
  the matching parts of `data/DATA_STATEMENT.md` and of this file. The brief asks for the analysis to be the
  student's own work; this declaration states that it was AI-drafted so that the reader can judge it accordingly.

**What the author did.** Chose the IT service-desk use case and Colab T4 with Ollama as the inference set-up;
ran the smoke test and every reported evaluation on Colab (including recovering the DeepSeek run after the
Ollama server stopped), the chained pipeline demo and the environment record; returned the results for analysis;
and decided what to submit.

**Verification.** The code is covered by the test suite (`python -m pytest`), the golden set is validated by
`python data/build_golden.py --check`, and every number in the report is generated from, or was checked against,
the committed per-case logs in `eval/results/`.
