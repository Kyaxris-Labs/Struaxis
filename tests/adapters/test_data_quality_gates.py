"""Data-quality gates: PII detection, near-duplicate detection and AI gate nodes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from struaxis import JSON, Pipeline, Value
from struaxis.adapters.gates import (
    DedupGate,
    NearDuplicateGate,
    PiiFinding,
    PiiGate,
    scan_pii,
)
from struaxis.adapters.gates.dedup import DedupGate as DedupGateDirect
from struaxis.adapters.gates.pii import PiiGate as PiiGateDirect
from struaxis.ai.nodes import make_dedup_gate_node, make_pii_gate_node
from struaxis.artifacts.refs import ArtifactRef
from struaxis.core.errors import GateRejected
from struaxis.runtime.engine import Engine

# ---------------------------------------------------------------------------
# PII scanning
# ---------------------------------------------------------------------------


def test_scan_pii_detects_builtin_types_with_masked_previews():
    email = "Alice.Smith+tag@Example.COM"
    phone = "555-123-4567"
    ssn = "123-45-6789"
    card = "4111 1111 1111 1111"
    ipv4 = "192.168.1.10"
    ipv6 = "2001:db8::1"
    text = (
        f"Contact {email}, call {phone}, SSN {ssn}, "
        f"card {card}, host {ipv4} or {ipv6}."
    )

    findings = scan_pii(text)

    assert all(isinstance(finding, PiiFinding) for finding in findings)
    assert [finding.kind for finding in findings] == [
        "email",
        "phone",
        "ssn",
        "credit_card",
        "ip_address",
        "ip_address",
    ]
    # Findings are ordered and non-overlapping, with valid spans.
    previous_end = 0
    for finding in findings:
        assert 0 <= finding.start < finding.end <= len(text)
        assert finding.start >= previous_end
        previous_end = finding.end

    by_kind = {finding.kind: finding for finding in findings}
    assert text[by_kind["email"].start : by_kind["email"].end] == email
    assert text[by_kind["phone"].start : by_kind["phone"].end] == phone
    assert text[by_kind["ssn"].start : by_kind["ssn"].end] == ssn
    assert text[by_kind["credit_card"].start : by_kind["credit_card"].end] == card

    masked = {kind: [f.masked for f in findings if f.kind == kind] for kind in by_kind}
    assert email not in masked["email"][0]
    assert "Alice.Smith" not in masked["email"][0]
    assert masked["email"][0].startswith("a")
    assert phone not in masked["phone"][0]
    assert masked["phone"][0].endswith("4567")
    assert ssn not in masked["ssn"][0]
    assert masked["ssn"][0].endswith("6789")
    assert card not in masked["credit_card"][0]
    assert masked["credit_card"][0].endswith("1111")
    assert ipv4 not in masked["ip_address"][0]
    assert ipv6 not in masked["ip_address"][1]
    assert "2001" not in masked["ip_address"][1]
    for finding in findings:
        assert "[REDACTED]" not in finding.masked


def test_scan_pii_luhn_validation_and_other_card_lengths():
    amex = "3782 822463 10005"
    mastercard = "5500-0000-0000-0004"
    text = f"Amex {amex} and MC {mastercard}"
    cards = [f for f in scan_pii(text, types=("credit_card",)) if f.kind == "credit_card"]
    assert len(cards) == 2
    assert text[cards[0].start : cards[0].end] == amex
    assert text[cards[1].start : cards[1].end] == mastercard
    assert cards[0].masked.endswith("0005")
    assert cards[1].masked.endswith("0004")

    # Fails Luhn check -> not a credit card.
    assert scan_pii("4111 1111 1111 1112", types=("credit_card",)) == []
    assert scan_pii("4111111111111112", types=("credit_card",)) == []
    # Too short / too long, or all zeroes.
    assert scan_pii("4111 1111 1111", types=("credit_card",)) == []
    assert scan_pii("0000 0000 0000 0000", types=("credit_card",)) == []
    assert scan_pii("4111 1111 1111 1111 1", types=("credit_card",)) == []


def test_scan_pii_avoids_common_false_positives():
    text = (
        "user@localhost 555-1234 123-456-789 123456789 12-345-6789 "
        "999.1.1.1 1.2.3 2001:db8:::1 2024-01-15"
    )
    assert scan_pii(text) == []

    for phone_text in (
        "Reach me at (555) 123-4567 or +1 555 123 4567.",
        "Reach me at (555)123-4567 or +1 (555) 123-4567.",
    ):
        phone = scan_pii(phone_text)
        assert [f.kind for f in phone] == ["phone", "phone"]
        assert phone[0].masked.endswith("4567")
        assert phone[1].masked.endswith("4567")

    # Classic dummy SSNs still match strict 3-2-4 formatting.
    assert [f.kind for f in scan_pii("SSN 987-65-4321")] == ["ssn"]

    # A card must not be double-counted as a phone number.
    assert [f.kind for f in scan_pii("4111-1111-1111-1111")] == ["credit_card"]

    # A valid match after invalid candidates is still found.
    mixed = scan_pii("999.1.1.1 then 10.0.0.1")
    assert len(mixed) == 1
    assert mixed[0].masked.startswith("10.")


def test_scan_pii_type_filtering_custom_patterns_and_no_overlaps():
    email = "person@example.com"
    text = f"mail {email} id EMP-12345"

    only_email = scan_pii(text, types=("email",))
    assert [f.kind for f in only_email] == ["email"]

    custom = scan_pii(
        text,
        types=("employee_id",),
        custom_patterns={"employee_id": r"EMP-\d{5}"},
    )
    assert [f.kind for f in custom] == ["employee_id"]
    assert text[custom[0].start : custom[0].end] == "EMP-12345"
    assert "EMP-12345" not in custom[0].masked

    # Custom patterns are included when types is omitted.
    both = scan_pii(text, custom_patterns={"employee_id": r"EMP-\d{5}"})
    assert [f.kind for f in both] == ["email", "employee_id"]

    # Overlapping matches are resolved deterministically to one longer finding.
    overlapping = scan_pii(
        email,
        types=("email", "contact"),
        custom_patterns={"contact": r"person@\w+"},
    )
    assert [f.kind for f in overlapping] == ["email"]
    assert scan_pii(
        email,
        types=("email", "contact"),
        custom_patterns={"contact": r"person@\w+"},
    ) == overlapping


def test_scan_pii_configuration_validation():
    with pytest.raises(TypeError):
        scan_pii(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        scan_pii("x", types=("unknown",))
    with pytest.raises(ValueError):
        scan_pii("x", custom_patterns={"custom": "("})
    with pytest.raises(ValueError):
        scan_pii("x", types=("email",), custom_patterns={"email": r".+"})
    with pytest.raises(TypeError):
        scan_pii("x", custom_patterns=[("custom", r".+")])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        scan_pii("x", types=())
    assert scan_pii("") == []


# ---------------------------------------------------------------------------
# PII gate
# ---------------------------------------------------------------------------


def test_pii_gate_reports_safe_errors_and_stats():
    gate = PiiGate(name="privacy")
    records = [
        {"id": "clean-1", "text": "Nothing sensitive here."},
        {"id": "row-2", "text": "Mail alice@example.com for details."},
        {"id": "row-3", "text": "SSN 123-45-6789 on file."},
    ]
    res = gate.check(records)

    assert res.gate == "privacy"
    assert res.accepted is False
    assert res.stats == {
        "records": 3,
        "findings": 2,
        "by_type": {"email": 1, "ssn": 1},
    }
    assert len(res.errors) == 2
    joined = "\n".join(res.errors)
    assert "row-2" in res.errors[0]
    assert "text" in res.errors[0]
    assert "email" in res.errors[0]
    assert "row-3" in res.errors[1]
    assert "ssn" in res.errors[1]
    assert "alice@example.com" not in joined
    assert "123-45-6789" not in joined
    assert "a***" in res.errors[0]
    assert "6789" in res.errors[1]
    assert repr(res).find("alice@example.com") == -1
    assert repr(res).find("123-45-6789") == -1

    with pytest.raises(GateRejected) as excinfo:
        gate.require(records)
    assert "privacy" in str(excinfo.value)
    assert "alice@example.com" not in str(excinfo.value)
    assert gate(records) == res
    assert gate.check(records).require is not None


def test_pii_gate_accepts_clean_and_plain_string_records():
    gate = PiiGate(types=("phone",), text_fields=("body",), id_field="key")
    clean = gate.check([{"key": "ok-1", "body": "No numbers at all."}])
    assert clean.accepted is True
    assert clean.errors == []
    assert clean.stats == {"records": 1, "findings": 0, "by_type": {}}
    assert clean.require() is clean

    flagged = gate.check(
        [
            {"key": "k1", "body": "ignore 555-123-4567 in the wrong field", "notes": "555-123-4567"},
            "plain 555-123-4567",
        ]
    )
    assert flagged.accepted is False
    assert flagged.stats == {"records": 2, "findings": 2, "by_type": {"phone": 2}}
    assert "k1" in flagged.errors[0]
    assert "'1'" in flagged.errors[1]
    assert "body" in flagged.errors[0]
    assert "text" in flagged.errors[1]
    assert "555-123-4567" not in "\n".join(flagged.errors)


def test_pii_gate_skips_missing_empty_and_whitespace_fields():
    gate = PiiGate()
    records = [
        {"id": "empty", "text": ""},
        {"id": "none", "text": None},
        {"id": "ws", "text": "   \n"},
        {"id": "missing"},
        {"id": "other", "notes": "alice@example.com"},
    ]
    res = gate.check(records)
    assert res.accepted is True
    assert res.errors == []
    assert res.stats == {"records": 5, "findings": 0, "by_type": {}}


def test_pii_gate_custom_patterns_and_configuration_errors():
    gate = PiiGate(
        types=("employee_id",),
        custom_patterns={"employee_id": r"EMP-\d{5}"},
        name="custom_pii",
    )
    res = gate.check([{"id": "e1", "text": "Employee EMP-12345"}])
    assert res.accepted is False
    assert res.gate == "custom_pii"
    assert res.errors[0].find("EMP-12345") == -1
    assert "employee_id" in res.errors[0]

    for bad_kwargs in (
        {"types": ("bogus",)},
        {"types": ()},
        {"types": "email"},  # single string is normalized, not iterated as chars
        {"custom_patterns": {"email": r".+"}},
        {"custom_patterns": {"custom": "("}},
        {"custom_patterns": "nope"},
        {"custom_patterns": {1: r".+"}},
        {"text_fields": ()},
        {"text_fields": ("",)},
        {"id_field": ""},
        {"name": "  "},
    ):
        if bad_kwargs == {"types": "email"}:
            assert PiiGate(**bad_kwargs).types == ("email",)
            continue
        with pytest.raises((TypeError, ValueError)):
            PiiGate(**bad_kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Dedup gate
# ---------------------------------------------------------------------------


def test_dedup_gate_detects_exact_normalized_duplicates():
    text_a = "The quick brown fox jumps over the lazy dog."
    records = [
        {"id": "r1", "text": text_a},
        {"id": "r2", "text": "  THE QUICK   brown fox\tjumps over the lazy dog.  "},
        {"id": "r3", "text": "Unrelated sentence about a different topic entirely."},
    ]
    gate = DedupGate()
    res = gate.check(records)

    assert res.gate == "dedup"
    assert res.accepted is False
    assert res.stats == {
        "records": 3,
        "duplicate_pairs": 1,
        "exact_duplicates": 1,
        "near_duplicates": 0,
    }
    assert len(res.errors) == 1
    error = res.errors[0]
    assert "exact duplicate" in error
    assert "1.000" in error
    assert "r1" in error and "r2" in error
    assert "text" in error
    assert text_a not in error
    assert "brown fox" not in error

    with pytest.raises(GateRejected) as excinfo:
        gate.require(records)
    assert "dedup" in str(excinfo.value)
    assert "r1" in str(excinfo.value)
    assert text_a not in str(excinfo.value)
    assert gate(records) == res


def test_dedup_gate_near_duplicates_threshold_and_exact_exclusion():
    base = "the quick brown fox jumps over the lazy dog"
    near = "the quick brown fox jumps over the lazy cat"
    records = [{"id": "base", "text": base}, {"id": "near", "text": near}]

    gate = DedupGate(ngram_size=5, jaccard_threshold=0.6)
    res = gate.check(records)
    assert res.accepted is False
    assert res.stats == {
        "records": 2,
        "duplicate_pairs": 1,
        "exact_duplicates": 0,
        "near_duplicates": 1,
    }
    error = res.errors[0]
    assert "near duplicate" in error
    assert "0.667" in error
    assert "base" in error and "near" in error
    assert "text" in error
    assert base not in error and near not in error

    strict = DedupGate(ngram_size=5, jaccard_threshold=0.8)
    accepted = strict.check(records)
    assert accepted.accepted is True
    assert accepted.errors == []
    assert accepted.stats["near_duplicates"] == 0
    assert accepted.stats["duplicate_pairs"] == 0

    # Exact duplicates count only as exact, never also as near.
    exact = gate.check(
        [
            {"id": "a", "text": "identical normalized text here"},
            {"id": "b", "text": "IDENTICAL normalized   text here"},
        ]
    )
    assert exact.stats == {
        "records": 2,
        "duplicate_pairs": 1,
        "exact_duplicates": 1,
        "near_duplicates": 0,
    }
    assert len(exact.errors) == 1
    assert "exact duplicate" in exact.errors[0]
    assert "near duplicate" not in exact.errors[0]


def test_dedup_gate_reports_all_pairs_and_handles_empty_texts():
    gate = DedupGate()
    triples = [
        {"id": "a", "text": "same exact text"},
        {"id": "b", "text": "same exact text"},
        {"id": "c", "text": "same exact text"},
    ]
    res = gate.check(triples)
    assert res.stats == {
        "records": 3,
        "duplicate_pairs": 3,
        "exact_duplicates": 3,
        "near_duplicates": 0,
    }
    assert len(res.errors) == 3
    assert any("'a'" in e and "'b'" in e for e in res.errors)
    assert any("'a'" in e and "'c'" in e for e in res.errors)
    assert any("'b'" in e and "'c'" in e for e in res.errors)

    empty_records = [
        {"id": "e1", "text": ""},
        {"id": "e2", "text": "   \n"},
        {"id": "e3", "text": None},
        {"id": "e4"},
    ]
    empty = gate.check(empty_records)
    assert empty.accepted is True
    assert empty.errors == []
    assert empty.stats == {
        "records": 4,
        "duplicate_pairs": 0,
        "exact_duplicates": 0,
        "near_duplicates": 0,
    }

    # Punctuation-only normalized text still has exact duplicates.
    punct = gate.check([{"id": "p1", "text": "!!!"}, {"id": "p2", "text": "  !!! "}])
    assert punct.stats["exact_duplicates"] == 1
    assert punct.accepted is False


def test_dedup_gate_plain_strings_custom_fields_ids_and_min_chars():
    gate = DedupGate(text_fields=("title", "body"), id_field="key", min_chars=3)
    records = [
        {"key": "one", "title": "ab", "body": "abcd"},
        {"key": "two", "title": "ab", "body": "other body"},
        # Same record with repeated field text is not compared with itself.
        {"key": "three", "title": "zzzz", "body": "zzzz"},
        "  plain string record  ",
        " plain   string record ",
    ]
    res = gate.check(records)
    # "ab" is below min_chars; "three" self-match ignored; plain strings match.
    assert res.stats["records"] == 5
    assert res.stats["exact_duplicates"] == 1
    error = res.errors[0]
    assert "'3'" in error and "'4'" in error
    assert "text" in error

    custom = DedupGate(text_fields="title", id_field="key")
    cross = custom.check(
        [
            {"key": "x", "title": "shared title value"},
            {"key": "y", "title": "other title value"},
        ]
    )
    assert cross.accepted is True
    assert custom.check(
        [{"key": "x", "title": "shared title value"}, {"key": "y", "title": "SHARED title  value"}]
    ).stats["exact_duplicates"] == 1


def test_dedup_gate_reference_records_and_repeated_checks():
    references = [
        {"id": "ref-1", "text": "reference text one alpha beta gamma delta"},
        {"id": "ref-2", "text": "another reference sentence with different words entirely"},
    ]
    gate = DedupGate(
        reference_records=references,
        ngram_size=3,
        jaccard_threshold=0.5,
        name="against_refs",
    )
    exact = gate.check(
        [
            {"id": "cand-clean", "text": "a fresh candidate text"},
            {"id": "cand-exact", "text": "REFERENCE text one alpha beta gamma delta"},
        ]
    )
    assert exact.gate == "against_refs"
    assert exact.accepted is False
    assert exact.stats == {
        "records": 2,
        "duplicate_pairs": 1,
        "exact_duplicates": 1,
        "near_duplicates": 0,
    }
    error = exact.errors[0]
    assert "cand-exact" in error and "ref-1" in error
    assert "reference" in error
    assert "text" in error
    assert "reference text one" not in error.lower()

    near = gate.check(
        [{"id": "cand-near", "text": "reference text one alpha beta gamma omega"}]
    )
    assert near.accepted is False
    assert near.stats["near_duplicates"] == 1
    assert "cand-near" in near.errors[0] and "ref-1" in near.errors[0]
    assert "near duplicate" in near.errors[0]

    # Re-running the gate does not accumulate candidate state.
    clean_again = gate.check([{"id": "cand-clean-2", "text": "a fresh candidate text"}])
    assert clean_again.accepted is True
    assert clean_again.stats["duplicate_pairs"] == 0
    assert gate.check([{"id": "r", "text": "whatever"}]).stats["records"] == 1

    # References alone do not trigger anything.
    assert DedupGate(reference_records=references).check([]).accepted is True


def test_dedup_gate_normalize_false_and_threshold_one():
    records = [{"id": "a", "text": "Hello World"}, {"id": "b", "text": "hello world"}]
    normalized = DedupGate()
    assert normalized.check(records).stats["exact_duplicates"] == 1

    raw = DedupGate(normalize=False)
    res = raw.check(records)
    assert res.accepted is True
    assert res.stats["exact_duplicates"] == 0

    # Similar shingle sets with different punctuation can score 1.0.
    punctuation = DedupGate(ngram_size=5, jaccard_threshold=1.0)
    near_one = punctuation.check(
        [{"id": "a", "text": "hello"}, {"id": "b", "text": "hello!"}]
    )
    assert near_one.accepted is False
    assert near_one.stats["near_duplicates"] == 1
    assert "1.000" in near_one.errors[0]


def test_dedup_gate_configuration_validation():
    for bad_size in (0, -1, True, 1.5, "5"):
        with pytest.raises(ValueError):
            DedupGate(ngram_size=bad_size)  # type: ignore[arg-type]
    for bad_threshold in (-0.1, 0.0, 1.5, float("nan"), True, "0.5"):
        with pytest.raises(ValueError):
            DedupGate(jaccard_threshold=bad_threshold)  # type: ignore[arg-type]
    for bad_min in (-1, True, 1.5, "3"):
        with pytest.raises(ValueError):
            DedupGate(min_chars=bad_min)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DedupGate(normalize="yes")  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        DedupGate(reference_records="not-a-record-list")  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        DedupGate(text_fields=())
    with pytest.raises((TypeError, ValueError)):
        DedupGate(id_field="")
    with pytest.raises((TypeError, ValueError)):
        DedupGate(name="  ")
    assert DedupGate(jaccard_threshold=1).jaccard_threshold == 1.0
    assert DedupGate(ngram_size=1).ngram_size == 1


def test_dedup_gate_scales_to_many_records_and_finds_late_duplicates():
    records = [
        {"id": f"r-{index}", "text": f"unique document number {index} with words alpha beta gamma delta"}
        for index in range(120)
    ]
    records.append(
        {
            "id": "late-near",
            "text": "unique document number 7 with words alpha beta gamma omega",
        }
    )
    gate = DedupGate(ngram_size=3, jaccard_threshold=0.5)
    res = gate.check(records)
    assert res.accepted is False
    assert res.stats["records"] == 121
    assert res.stats["near_duplicates"] == 1
    assert "late-near" in res.errors[0]
    assert "'r-7'" in res.errors[0]


def test_data_quality_package_exports():
    import struaxis.adapters.gates as gates

    assert gates.PiiGate is PiiGateDirect
    assert gates.PiiFinding is PiiFinding
    assert gates.scan_pii is scan_pii
    assert gates.DedupGate is DedupGateDirect
    assert NearDuplicateGate is DedupGate
    assert {
        "PiiGate",
        "PiiFinding",
        "scan_pii",
        "DedupGate",
        "NearDuplicateGate",
    } <= set(gates.__all__)


# ---------------------------------------------------------------------------
# AI gate node factories
# ---------------------------------------------------------------------------


def _engine(tmp_path: Path) -> Engine:
    return Engine(home=tmp_path / ".home", workspace=tmp_path)


def _json_output(engine: Engine, ref: ArtifactRef):
    return json.loads(engine.artifacts.read_bytes(ref))


def test_make_pii_gate_node_is_uncached_and_reports(tmp_path):
    node = make_pii_gate_node(name="privacy_check")
    assert node.cache is False
    assert "candidates" in node.inputs and "report" in node.outputs
    assert "candidates" in node.outputs
    assert node.name == "privacy_check"

    pipe = Pipeline(
        name="pii-gate",
        nodes=[node],
        inputs={"candidates": Value},
        bindings={"privacy_check.candidates": "candidates"},
    )
    engine = _engine(tmp_path)
    try:
        clean = engine.run(
            pipe,
            inputs={"candidates": [{"id": "ok", "text": "nothing to see"}]},
        )
        assert clean.status == "succeeded", clean.errors
        assert _json_output(engine, clean.outputs["privacy_check"]["candidates"]) == [
            {"id": "ok", "text": "nothing to see"}
        ]
        report = _json_output(engine, clean.outputs["privacy_check"]["report"])
        assert report["gate"] == "privacy_check"
        assert report["accepted"] is True
        assert report["stats"]["records"] == 1

        # Wrapped payloads with a "records" list are accepted too.
        wrapped = engine.run(
            pipe,
            inputs={
                "candidates": {
                    "records": [{"id": "wrapped", "text": "still clean"}]
                }
            },
        )
        assert wrapped.status == "succeeded", wrapped.errors

        blocked = engine.run(
            pipe,
            inputs={
                "candidates": [
                    {"id": "leaky", "text": "mail alice@example.com now"}
                ]
            },
        )
        assert blocked.status == "failed"
        message = blocked.errors["privacy_check"]
        assert "privacy_check" in message
        assert "alice@example.com" not in message
        assert "leaky" in message

        malformed = engine.run(pipe, inputs={"candidates": {"not": "a list"}})
        assert malformed.status == "failed"
        assert "candidates" in malformed.errors["privacy_check"]
    finally:
        engine.close()


def test_make_dedup_gate_node_is_uncached_and_reports(tmp_path):
    node = make_dedup_gate_node(
        reference_records=[{"id": "sealed", "text": "sealed reference text alpha beta gamma"}],
        ngram_size=3,
        jaccard_threshold=0.5,
        name="dedup_check",
    )
    assert node.cache is False
    assert node.name == "dedup_check"
    assert "candidates" in node.inputs and "report" in node.outputs

    pipe = Pipeline(
        name="dedup-gate",
        nodes=[node],
        inputs={"candidates": Value},
        bindings={"dedup_check.candidates": "candidates"},
    )
    engine = _engine(tmp_path)
    try:
        clean = engine.run(
            pipe,
            inputs={"candidates": [{"id": "fresh", "text": "completely fresh content"}]},
        )
        assert clean.status == "succeeded", clean.errors
        assert _json_output(engine, clean.outputs["dedup_check"]["candidates"]) == [
            {"id": "fresh", "text": "completely fresh content"}
        ]
        report = _json_output(engine, clean.outputs["dedup_check"]["report"])
        assert report["gate"] == "dedup_check"
        assert report["accepted"] is True
        assert report["stats"]["records"] == 1

        blocked = engine.run(
            pipe,
            inputs={
                "candidates": {
                    "records": [
                        {"id": "a", "text": "duplicate candidate text here"},
                        {"id": "b", "text": "duplicate   candidate TEXT here"},
                    ]
                }
            },
        )
        assert blocked.status == "failed"
        message = blocked.errors["dedup_check"]
        assert "dedup_check" in message
        assert "'a'" in message and "'b'" in message
        assert "duplicate candidate text here" not in message.lower()

        malformed = engine.run(pipe, inputs={"candidates": "not-a-list"})
        assert malformed.status == "failed"
        assert "candidates" in malformed.errors["dedup_check"]
    finally:
        engine.close()


def test_default_gate_node_names_and_versions():
    pii_a = make_pii_gate_node()
    pii_b = make_pii_gate_node(types=("email",))
    assert pii_a.name == "pii_gate"
    assert make_dedup_gate_node().name == "dedup_gate"
    assert pii_a.cache is False
    assert pii_a.version != pii_b.version
    dedup_a = make_dedup_gate_node(jaccard_threshold=0.8)
    dedup_b = make_dedup_gate_node(jaccard_threshold=0.5)
    assert dedup_a.version != dedup_b.version
    # Invalid gate parameters fail eagerly when building the node.
    with pytest.raises(ValueError):
        make_pii_gate_node(types=("unknown",))
    with pytest.raises(ValueError):
        make_dedup_gate_node(jaccard_threshold=0.0)
    # Input/output type markers are declared.
    assert pii_a.inputs == {"candidates": JSON}
    assert pii_a.outputs == {"candidates": JSON, "report": JSON}
