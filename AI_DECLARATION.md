# Declaration of AI-assistant use (constraint 17)

[TO COMPLETE AND CONFIRM by the author before submission - keep only what is true.]

**Tool.** Claude Code (Anthropic) in VS Code, used as a coding assistant in November 2026. It was **not** used
to produce any reported result: all evaluated outputs come from the open-weight models listed in
`models/config.yaml`.

**What the assistant produced.**
- Code: the registry API and CLI, the Pydantic schema code, the evaluation harness, metrics, inference clients,
  summary and selection scripts, tests, the Colab notebook and the report builder.
- First drafts of the domain content, based on the author's choice of an IT service-desk use case: the prompt
  texts, the business-rule wording, the synthetic KB articles, the golden-set cases and labels, and the report
  sections that do not depend on results.

**What the author did.** [TO WRITE - for example: chose the use case and process from own work context;
supplied / corrected the SOP rules and thresholds (list them); reviewed every golden label and changed cases
...; edited prompts ...; ran all evaluations on Colab; wrote the error analysis, version comparison, model
selection justification and reflection.]

**Verification.** Every generated artefact was reviewed by the author; the code is covered by the test suite
(`python -m pytest`), and the golden set is validated by `python data/build_golden.py --check`.
