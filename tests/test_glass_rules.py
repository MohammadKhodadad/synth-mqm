import json
from pathlib import Path

import pytest

from synth_mqm.glass_rules import generate_rules
from synth_mqm.pairwise_token_base import BUNDLE, LEGACY_SEPARATOR, SEPARATOR
from synth_mqm.triplets import _compose_multi_perturbation, errors_in_distinct_sentences

CONFIG = Path("configs", "pairwise", "glass-v1.json")
FIRST = (
    "The scientific committee (which met in early spring) published 130 detailed recommendations, "
    "and several ministers welcomed the proposals."
)
SECOND = "The visiting engineer Alice Brown delivered remarkable speeches about sustainable practices at the conference."
DONOR = "The journalist Robert Smith investigated industrial developments in northern regions during winter."


@pytest.fixture
def config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def _row(text, tier="short"):
    return {
        "id": "abc", "tier": tier, "origin": "segment", "provenance": {},
        "sides": [{"text": "Unchanged source.", "language": "fr"}, {"text": text, "language": "en"}],
    }


@pytest.mark.parametrize("tier,n", [("short", 2), ("medium", 8), ("long", 22)])
def test_strengths_replay_full_target(config, tier, n):
    text = "\n\n".join([FIRST, SECOND] * n)
    row = _row(text, tier)
    rules = config["rule_perturbation"]
    outcomes = generate_rules(row, config, len, [])
    assert [r["method"] for r in outcomes] == ["rule_sparse", "rule_medium", "rule_heavy"]
    assert outcomes == generate_rules(row, config, len, [])
    assert len({text, *(r["text"] for r in outcomes)}) == 4
    for result in outcomes:
        assert result["status"] == "ok"
        low, high = rules["strength_tiers"][tier][result["method"].removeprefix("rule_")]
        assert low <= len(result["errors"]) <= high
        assert errors_in_distinct_sentences(result["text"], result["errors"])
        replayed = text
        for edit in reversed(result["replay"]):
            left, right = edit["original_span"]
            part, _ = _compose_multi_perturbation(
                text[left:right], edit["operations"], edit["seed"], {}, per_op_attempts=rules["attempts_per_operation"]
            )
            replayed = replayed[:left] + part["text"] + replayed[right:]
        assert result["text"] == replayed
        assert result["token_count"] == len(replayed)
        for error in result["errors"]:
            assert replayed[error["span_start"]:error["span_end"]] == error["span_text"]
    assert row == _row(text, tier)


def test_each_configured_operation_and_donor_eligibility(config):
    row = _row(f"{FIRST} {SECOND}")
    rules = config["rule_perturbation"]
    for op in rules["operations"]:
        rules["operations"] = [op]
        sparse, medium, heavy = generate_rules(row, config, len, [DONOR])
        assert sparse["status"] == "ok", op
        assert sparse["errors"][0]["perturbation"] == op
        assert medium["status"] == heavy["status"] == "no_candidate"
        if op in {"unrelated_insert", "ne_swap"}:
            assert sparse["errors"][0]["span_text"] in DONOR
            assert generate_rules(row, config, len, [])[0]["reason"] == "insufficient_eligible_operations"


@pytest.mark.parametrize("separator", [SEPARATOR, LEGACY_SEPARATOR])
def test_multi_member_global_offsets_and_lineage(config, separator):
    parts = [FIRST, SECOND, FIRST, SECOND, FIRST, SECOND, FIRST, SECOND]
    row = _row(separator.join(parts), "medium")
    row["origin"] = BUNDLE
    members = []
    start = 0
    for part in parts:
        end = start + len(part)
        members.append({"output_char_spans": [[0, 1], [start, end]]})
        start = end + len(separator)
    row["provenance"] = {"members": members, "separator": separator}
    heavy = generate_rules(row, config, len, [DONOR])[2]
    assert heavy["status"] == "ok"
    assert len({e["member_index"] for e in heavy["errors"]}) >= 5
    negative = heavy["text"].split(separator)
    assert len(negative) == len(parts)
    for error in heavy["errors"]:
        index = error["member_index"]
        assert parts[index] != negative[index]
        offset = sum(len(p) + len(separator) for p in negative[:index])
        start, end = error["span_start"] - offset, error["span_end"] - offset
        assert 0 <= start <= end <= len(negative[index])
        assert negative[index][start:end] == error["span_text"]
    members[1]["output_char_spans"][1][0] -= 1
    with pytest.raises(ValueError, match="member span"):
        generate_rules(row, config, len, [])


def test_internal_paragraph_break_is_not_a_member_boundary(config):
    first = FIRST + "\n\n" + SECOND
    second_start = len(first) + len(SEPARATOR)
    text = first + SEPARATOR + SECOND
    row = _row(text, "medium")
    row["origin"] = BUNDLE
    row["provenance"] = {"separator": SEPARATOR, "members": [
        {"output_char_spans": [[0, 1], [0, len(first)]]},
        {"output_char_spans": [[3, 4], [second_start, len(text)]]},
    ]}
    sparse = generate_rules(row, config, len, [])[0]
    assert sparse["status"] == "ok"
    for edit in sparse["replay"]:
        left, right = edit["original_span"]
        if edit["member_index"] == 0:
            assert right <= len(first)
        else:
            assert edit["member_index"] == 1 and left >= second_start


def test_duplicate_token_limit_and_ineligible_shortfalls(config):
    rules = config["rule_perturbation"]
    rules["operations"] = ["case_error"]
    rules["strength_tiers"]["short"] = dict.fromkeys(("sparse", "medium", "heavy"), [1, 1])
    config["validation"]["max_tokens_per_side"] = 9000
    sparse, *rest = generate_rules(_row(FIRST), config, lambda _: 8192, [])
    assert sparse["status"] == "ok"
    assert all(r["reason"] == "duplicate_or_unchanged" for r in rest)
    for result in generate_rules(_row(FIRST), config, lambda _: 8193, []):
        assert result["status"] == "no_candidate" and result["reason"] == "token_limit"
        assert "text" not in result
    for result in generate_rules(_row("ISBN 123456789."), config, len, [DONOR]):
        assert result["reason"] == "no_eligible_prose"
        assert result["attempts"] == 0
