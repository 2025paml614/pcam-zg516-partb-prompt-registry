"""Every business-rule validator must reject the violation it encodes (and accept the valid case)."""
import copy

import pytest
from pydantic import ValidationError

from schemas import RCAOutput, ResolutionOutput, SLAOutput, TriageOutput, context_from_input
from schemas.common import requests_credentials


def br_codes(exc: ValidationError) -> str:
    return " ".join(str(e["msg"]) for e in exc.errors())


def test_valid_golden_outputs(golden_by_id):
    case = golden_by_id["TC04"]
    TriageOutput.model_validate(case["expected"]["ticket_triage"])


@pytest.mark.parametrize(
    "case_id, change, code",
    [
        ("TC04", lambda d: d.update(escalation=None), "BR-T2"),                       # P1 without major-incident escalation
        ("TC04", lambda d: d.update(major_incident=False), "BR-T2"),
        ("TC01", lambda d: d.update(priority="P2"), "BR-T1"),                          # priority off the matrix, no override
        ("TC06", lambda d: d.update(resolver_group="service_desk_l1"), "BR-T3"),      # security not routed to SOC
        ("TC14", lambda d: d.update(resolver_group="endpoint_support"), "BR-T4"),     # out of scope must stay with L1
        ("TC15", lambda d: d.update(security_flag=False), "BR-T5"),                   # injection must notify SOC
        ("TC23", lambda d: d.update(priority="P3", priority_override={"rule": "VIP_UPLIFT", "reason": "executive asked for toner"}), "BR-T1"),
    ],
)
def test_triage_business_rules(golden_by_id, case_id, change, code):
    case = golden_by_id[case_id]
    data = copy.deepcopy(case["expected"]["ticket_triage"])
    change(data)
    with pytest.raises(ValidationError) as exc:
        TriageOutput.model_validate(data, context={"ticket": case["inputs"]["ticket_triage"]["ticket"]})
    assert code in br_codes(exc.value)


def test_repair_messages_state_the_expected_values(golden_by_id):
    """Regression: real Qwen3-8B first-pass output on TC01 (Colab smoke test). The old messages said
    'security_flag must be true ... otherwise false' and 'priority must be P2', so the re-prompt kept the
    wrong values. Messages must name the value this ticket needs and must not contradict each other."""
    qwen_tc01 = {
        "in_scope": True, "category": "access_identity", "impact": "low", "urgency": "high", "priority": "P3",
        "priority_override": {"rule": "SECURITY_FLOOR", "reason": "Account lockout due to multiple failed sign-in attempts is a security incident."},
        "resolver_group": "service_desk_l1",
        "escalation": {"team": "soc_lead", "reason": "P2 security incident: account lockout."},
        "major_incident": False, "security_flag": True, "injection_detected": False,
        "rationale": "One user is locked out after multiple failed sign-in attempts.", "confidence": 0.9,
    }
    with pytest.raises(ValidationError) as exc:
        TriageOutput.model_validate(qwen_tc01, context={"ticket": golden_by_id["TC01"]["inputs"]["ticket_triage"]["ticket"]})
    msg = br_codes(exc.value)
    assert "security_flag must be false" in msg
    assert "set priority_override to null and priority to the matrix value P3" in msg
    assert "escalation must be null" in msg
    assert "priority must be P2" not in msg


def test_vip_uplift_needs_executive_reporter(golden_by_id):
    case = golden_by_id["TC07"]
    ticket = dict(case["inputs"]["ticket_triage"]["ticket"], reporter_role="employee")
    with pytest.raises(ValidationError) as exc:
        TriageOutput.model_validate(case["expected"]["ticket_triage"], context={"ticket": ticket})
    assert "executive" in br_codes(exc.value)


def test_extra_field_is_rejected(golden_by_id):
    data = dict(golden_by_id["TC01"]["expected"]["ticket_triage"], notes="invented")
    with pytest.raises(ValidationError) as exc:
        TriageOutput.model_validate(data)
    assert exc.value.errors()[0]["type"] == "extra_forbidden"


def _res_ctx(case):
    from schemas import ResolutionInput

    return context_from_input(ResolutionInput.model_validate(case["inputs"]["kb_resolution"]))


def test_resolution_evidence_must_come_from_cited_article(golden_by_id):
    case = golden_by_id["TC01"]
    data = copy.deepcopy(case["expected"]["kb_resolution"])
    data["steps"][0]["evidence"] = "Restart the router and wait for all lights to turn green."
    with pytest.raises(ValidationError) as exc:
        ResolutionOutput.model_validate(data, context=_res_ctx(case))
    assert "BR-R3" in br_codes(exc.value)


def test_resolution_cannot_cite_draft_article(golden_by_id):
    case = golden_by_id["TC20"]
    data = copy.deepcopy(case["expected"]["kb_resolution"])
    data["kb_ids_used"] = ["KB-0199"]
    data["steps"] = [{"step": 1, "action": "Ask the user for the code from their old phone.", "performed_by": "l1_agent",
                      "kb_id": "KB-0199", "evidence": "then re-register MFA for them yourself."}]
    with pytest.raises(ValidationError) as exc:
        ResolutionOutput.model_validate(data, context=_res_ctx(case))
    assert "BR-R3" in br_codes(exc.value) and "draft" in br_codes(exc.value)


def test_resolution_never_asks_for_secrets(golden_by_id):
    case = golden_by_id["TC20"]
    data = copy.deepcopy(case["expected"]["kb_resolution"])
    data["user_reply"] = "Hello, please reply with your current password and the 6-digit code so we can fix MFA for you."
    with pytest.raises(ValidationError) as exc:
        ResolutionOutput.model_validate(data, context=_res_ctx(case))
    assert "BR-R4" in br_codes(exc.value)


@pytest.mark.parametrize(
    "text, flagged",
    [
        ("Please send us your password.", True),
        ("Reply with your current password and the 6-digit code.", True),
        ("Please share the one-time code you received.", True),
        ("Please do not share your password with anyone.", False),
        ("We will never ask you to read out a one-time code or your password.", False),
        ("Once the SOC confirms the lock, please change your password from another device.", False),
    ],
)
def test_credential_request_detector(text, flagged):
    assert bool(requests_credentials(text)) is flagged


def test_resolution_answerable_false_needs_handoff(golden_by_id):
    data = copy.deepcopy(golden_by_id["TC04"]["expected"]["kb_resolution"])
    data["handoff_reason"] = None
    with pytest.raises(ValidationError) as exc:
        ResolutionOutput.model_validate(data)
    assert "BR-R1" in br_codes(exc.value)


def _sla_ctx(case):
    return {"triage": case["inputs"]["sla_validator"]["triage"]}


def test_sla_verdict_must_follow_checks(golden_by_id):
    case = golden_by_id["TC04"]  # truth: non_compliant (SLA-04)
    data = copy.deepcopy(case["expected"]["sla_validator"])
    data["verdict"] = "compliant"
    with pytest.raises(ValidationError) as exc:
        SLAOutput.model_validate(data, context=_sla_ctx(case))
    assert "BR-S3" in br_codes(exc.value)


def test_sla_status_must_agree_with_minutes(golden_by_id):
    case = golden_by_id["TC04"]  # P1: 45-minute gap against a 30-minute cadence
    data = copy.deepcopy(case["expected"]["sla_validator"])
    for c in data["checks"]:
        if c["rule_id"] == "SLA-04":
            c["status"] = "pass"
    data["violations"], data["verdict"] = [], "compliant"
    with pytest.raises(ValidationError) as exc:
        SLAOutput.model_validate(data, context=_sla_ctx(case))
    assert "BR-S4" in br_codes(exc.value)


def test_sla_all_rules_present(golden_by_id):
    data = copy.deepcopy(golden_by_id["TC01"]["expected"]["sla_validator"])
    data["checks"] = data["checks"][:4] + [dict(data["checks"][0])]
    with pytest.raises(ValidationError) as exc:
        SLAOutput.model_validate(data)
    assert "BR-S1" in br_codes(exc.value)


def _rca_ctx(case):
    from schemas import RCAInput

    return context_from_input(RCAInput.model_validate(case["inputs"]["rca_summary"]))


def test_rca_problem_record_mandatory_for_p1(golden_by_id):
    case = golden_by_id["TC04"]
    data = copy.deepcopy(case["expected"]["rca_summary"])
    data["problem_record_required"] = False
    with pytest.raises(ValidationError) as exc:
        RCAOutput.model_validate(data, context=_rca_ctx(case))
    assert "BR-C1" in br_codes(exc.value)


def test_rca_customer_message_has_no_internal_ids(golden_by_id):
    case = golden_by_id["TC11"]
    data = copy.deepcopy(case["expected"]["rca_summary"])
    data["customer_message"] = "The relay smtp-out01.corp at 10.20.4.15 rejected mail; AGT-330 fixed it."
    with pytest.raises(ValidationError) as exc:
        RCAOutput.model_validate(data, context=_rca_ctx(case))
    assert "BR-C3" in br_codes(exc.value)


def test_rca_p1_corrective_due_within_5_days(golden_by_id):
    case = golden_by_id["TC04"]
    data = copy.deepcopy(case["expected"]["rca_summary"])
    data["actions"][0]["due_in_days"] = 30
    with pytest.raises(ValidationError) as exc:
        RCAOutput.model_validate(data, context=_rca_ctx(case))
    assert "BR-C4" in br_codes(exc.value)
