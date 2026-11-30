# Declaration of AI-assistant use (constraint 17)

[TO COMPLETE AND CONFIRM by the author before submission - keep only what is true.]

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
- In the final review: checked the report text against the results and corrected one claim, and extracted a fact
  sheet (numbers and case details from the per-case logs) for the analysis sections. It did not write the error
  analysis, version comparison, selection justification, reflection or this declaration's author section.

**What the author did.** [TO WRITE - for example: chose the use case and process from own work context;
supplied / corrected the SOP rules and thresholds (list them); reviewed every golden label and changed cases
...; edited prompts ...; ran all evaluations on Colab; wrote the error analysis, version comparison, model
selection justification and reflection.]

**Verification.** [TO CONFIRM: every generated artefact was reviewed by the author.] The code is covered by the test suite
(`python -m pytest`), and the golden set is validated by `python data/build_golden.py --check`.
