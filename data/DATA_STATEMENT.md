# Data handling statement

**Statement (as in the report).** All data in this repository is synthetic. Org-X is an illustrative IT
managed-services provider, and its records were written for this assignment following common ITSM practice - the
ticket fields, the SOP-3 priority matrix, the SOP-4 routing and escalation rules, the SOP-7 SLA rules, the KB
article format and the problem-management (PRB) rules. No real ticket, journal, KB article or closure note was
copied, and no rule value or threshold was taken from a real organisation's documents, so nothing confidential
had to be generalised or removed. Identifiers are masked: tickets
`INC#######`, users `USR-####`, agents `AGT-###`, sites `SITE-XXX`; services use generic names (ERP-Fin, VPN);
URLs use the reserved `.example` domain. No client names, personal data, real hostnames, IP addresses,
financial figures or secrets are included; log lines in TC17 show amounts as `***masked***`. The only
IP address and hostname in the repository (`10.20.4.15`, `smtp-out01.corp`, a private-range address and a made-up
name) appear in `tests/test_schemas.py` as the violation the DH-02 validator must reject. The reported runs
used open-weight models on a Colab GPU (Ollama); no data was sent to a closed-model API.

## Provenance of the ground truth

| Prompt | How the expected output was produced | How it was checked |
|---|---|---|
| ticket_triage | applying SOP-1 scope, SOP-3 matrix and overrides, SOP-4 routing and escalation to each ticket | validated by `TriageOutput` (BR-T1..T5 re-derive priority, escalation and flags from the labels) |
| kb_resolution | choosing the approved KB article that fixes the problem, or a hand-off when none does (SOP-12); evidence copied from the article | validated by `ResolutionOutput` with the case's KB articles as context (3-gram evidence check, approved/L1-only articles, no secret requests) |
| sla_validator | **computed** by `data/sla_engine.py` (reference implementation of SOP-7) from hand-labelled journal events; the model sees only the rendered free-text journal | validated by `SLAOutput` (BR-S1..S4); `tests/test_golden.py` recomputes every case |
| rca_summary | classifying the closure note with the root-cause taxonomy; PRB-1..3 for problem records and actions | validated by `RCAOutput` with priority and recurrence as context (BR-C1..C4) |

`python data/build_golden.py` rebuilds `golden_set.jsonl` and fails if any input or expected output violates
its schema. Few-shot examples in the registry are separate from the golden cases (checked by a test).
**Review.** No independent second reviewer was available; this is a stated limitation. Beyond the automatic checks
above, the three labels the models disputed most were re-checked against the written rules after the runs and
kept: TC04 (`configuration_change`: the firmware fault came with change CHG-2231), TC13 (P4: tone is not urgency,
rule J1) and TC18 (P2 security incident: a lost laptop). No case was changed after the results were seen.
