#!/usr/bin/env python
"""Unit tests for deterministic scoring helpers in eval_benchmarks.py (no model needed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_benchmarks as ev  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"


def load_rows(name: str):
    return [json.loads(l) for l in (DATA / name).open()]


def test_choice_extraction():
    cases = [
        ("C", "C"),
        ("The correct answer is B.", "B"),
        ("Answer: D", "D"),
        ("\\boxed{E}", "E"),
        ("**A**", "A"),
        ("After reasoning...\nFinal answer: J", "J"),
        ("I think the answer is option (F).", "F"),
    ]
    for resp, expected in cases:
        got = ev.extract_choice_letter(resp)
        assert got == expected, (resp, got, expected)
    assert ev.extract_choice_letter("<think>thinking A</think>\nThe answer is C.") == "C"
    assert ev.extract_choice_letter("no idea") is None


def test_mmlu_real():
    rows = load_rows("mmlu_pro_100.jsonl")
    assert len(rows) == 100
    assert len({r["category"] for r in rows}) == 14
    penalties = 0
    for r in rows:
        score, _ = ev.score_mmlu_pro(r, f"The correct answer is {r['answer']}.")
        assert score == 1.0
        score_bad, _ = ev.score_mmlu_pro(r, "The correct answer is Z.")
        assert score_bad == 0.0
        penalties += 1
    assert penalties == 100


def test_math_scorers():
    assert ev.score_math_comp({"ground_truth": "C"}, "The answer is C.")[0] == 1.0
    assert ev.score_math_comp({"ground_truth": "C"}, "CCCC")[0] == 1.0
    assert ev.score_math_comp({"ground_truth": "C"}, "The answer is B.")[0] == 0.0

    # AMPS_Hard numeric / symbolic
    s, _ = ev.score_math_amps_hard({"ground_truth": "3"}, "The final answer is \\boxed{3}.")
    assert s == 1.0
    s, _ = ev.score_math_amps_hard({"ground_truth": "3"}, "The final answer is \\boxed{4}.")
    assert s == 0.0
    s, _ = ev.score_math_amps_hard({"ground_truth": "\\frac{1}{2}"}, "\\boxed{0.5}")
    assert s == 1.0
    s, _ = ev.score_math_amps_hard({"ground_truth": "x^2+2x+1"}, "\\boxed{(x+1)^2}")
    assert s == 1.0

    # Olympiad sequence
    s, _ = ev.score_math_olympiad({"ground_truth": "1,6,7,2,3"}, "Answer: 1, 6, 7, 2, 3")
    assert s == 1.0
    s, _ = ev.score_math_olympiad({"ground_truth": "1,6,7,2,3"}, "Answer: 1, 6, 7, 0, 3")
    assert abs(s - 0.8) < 1e-9


def test_reasoning_scorers():
    rows = load_rows("livebench_reasoning.jsonl")
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    # spatial: feed ground truth directly to official scorer
    r = by_task["spatial"][0]
    s, parsed = ev.score_livebench_example(r, r["ground_truth"])
    assert s == 1.0, (r["task"], r["ground_truth"], s, parsed)
    # zebra
    r = by_task["zebra_puzzle"][0]
    s, parsed = ev.score_livebench_example(r, r["ground_truth"])
    assert s == 1.0, (r["task"], r["ground_truth"], s, parsed)
    # web_of_lies
    r = by_task["web_of_lies_v2"][0]
    s, parsed = ev.score_livebench_example(r, r["ground_truth"])
    assert s == 1.0, (r["task"], r["ground_truth"], s, parsed)


def test_data_analysis_scorers():
    rows = load_rows("livebench_data_analysis.jsonl")
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    for task, sample in by_task.items():
        r = sample[0]
        s, parsed = ev.score_livebench_example(r, r["ground_truth"])
        assert s >= 0.99, (task, s, parsed)


def test_language_scorers():
    # connections
    row = {"ground_truth": "lather, stew, sweat, tizzy, cascade, current, rapid, wave"}
    resp = "<solution>lather, stew, sweat, tizzy, cascade, current, rapid, wave</solution>"
    assert ev.score_connections(row, resp)[0] == 1.0
    # plot unscrambling
    gt = "A cat sat. A dog ran. A bird flew."
    resp = "<PLOT_SUMMARY>A cat sat. A dog ran. A bird flew.</PLOT_SUMMARY>"
    assert ev.score_plot_unscrambling({"ground_truth": gt}, resp)[0] == 1.0
    # typos
    row = {"ground_truth": "hello"}
    resp = "The corrected text is <solution>hello world</solution>"
    assert ev.score_typos(row, resp)[0] == 1.0


def test_instruction_following():
    row = {
        "instruction_id_list": [
            "keywords:existence",
            "keywords:forbidden_words",
            "startend:end_checker",
            "startend:quotation",
            "detectable_format:title",
            "detectable_format:json_format",
            "detectable_format:number_bullet_lists",
            "detectable_format:multiple_sections",
            "detectable_format:constrained_response",
            "length_constraints:number_words",
            "length_constraints:number_sentences",
            "length_constraints:number_paragraphs",
            "length_constraints:nth_paragraph_first_word",
            "combination:two_responses",
            "combination:repeat_prompt",
            "detectable_content:postscript",
        ],
        "kwargs": [
            {"keywords": ["apple", "Banana"]},
            {"forbidden_words": ["zebra"]},
            {"end_phrase": "The end."},
            {},
            {},
            {},
            {"num_bullets": 2},
            {"section_spliter": "SECTION", "num_sections": 2},
            {},
            {"num_words": 100, "relation": "less than"},
            {"num_sentences": 10, "relation": "less than"},
            {"num_paragraphs": 2},
            {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "Hello"},
            {},
            {"prompt_to_repeat": "Repeat this. "},
            {"postscript_marker": "P.S."},
        ],
    }
    good = (
        '"Repeat this. <<Title>> SECTION 1\napple Banana\n* one\n* two\n'
        'SECTION 2\nHello world.\n\nSecond paragraph.\n******\nAnother answer.\n'
        'My answer is yes.\nP.S. done The end."'
    )
    # This intentionally satisfies each check individually only approximately;
    # verify specific instructions directly to isolate semantics.
    checks = {
        "keywords:existence": ({"keywords": ["apple", "Banana"]}, "apple and banana", True),
        "keywords:forbidden_words": ({"forbidden_words": ["zebra"]}, "no animal here", True),
        "startend:end_checker": ({"end_phrase": "The end."}, "blah The end.", True),
        "startend:quotation": ({}, '"quoted"', True),
        "detectable_format:title": ({}, "<<A Title>> body", True),
        "detectable_format:json_format": ({}, '{"a": 1}', True),
        "detectable_format:number_bullet_lists": ({"num_bullets": 2}, "* one\n* two", True),
        "detectable_format:multiple_sections": (
            {"section_spliter": "SECTION", "num_sections": 2},
            "SECTION 1\nfoo\nSECTION 2\nbar",
            True,
        ),
        "detectable_format:constrained_response": ({}, "My answer is yes.", True),
        "length_constraints:number_words": ({"num_words": 5, "relation": "less than"}, "one two three", True),
        "length_constraints:number_sentences": (
            {"num_sentences": 3, "relation": "less than"},
            "One. Two.",
            True,
        ),
        "length_constraints:number_paragraphs": ({"num_paragraphs": 2}, "a***b", True),
        "length_constraints:nth_paragraph_first_word": (
            {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "Hello"},
            "a\n\nHello there",
            True,
        ),
        "combination:two_responses": ({}, "one\n******\ntwo", True),
        "combination:repeat_prompt": ({"prompt_to_repeat": "Repeat this. "}, "Repeat this. answer", True),
        "detectable_content:postscript": ({"postscript_marker": "P.S."}, "body\nP.S. bye", True),
    }
    for iid, (kw, text, expected) in checks.items():
        got = ev.check_if_instruction(iid, kw, text)
        assert got is expected, (iid, got, expected)
    # Also test failure cases
    assert not ev.check_if_instruction("keywords:forbidden_words", {"forbidden_words": ["zebra"]}, "a zebra")
    assert not ev.check_if_instruction("keywords:existence", {"keywords": ["apple"]}, "pear")
    assert not ev.check_if_instruction("startend:quotation", {}, "no quotes")
    assert not ev.check_if_instruction("detectable_format:json_format", {}, "not json")
    assert not ev.check_if_instruction("combination:two_responses", {}, "only one")
    # End-to-end score on real rows, with synthetic passing/failing responses.
    rows = load_rows("livebench_instruction_following.jsonl")[:5]
    for r in rows:
        s, parsed = ev.score_instruction_following(r, "This is a short response.")
        assert 0.0 <= s <= 1.0 and parsed["method"] == "approximate_ifeval_rules"


def test_coding_sandbox():
    test_row = {
        "public_test_cases": json.dumps(
            [
                {"input": "[1, 2, 3]", "output": "6", "testtype": "functional"},
            ]
        )
    }
    code = "```python\nclass Solution:\n    def total(self, nums):\n        return sum(nums)\n```"
    s, parsed = ev.score_coding(test_row, code)
    assert s == 1.0, parsed
    bad = "```python\nclass Solution:\n    def total(self, nums):\n        return 0\n```"
    s, parsed = ev.score_coding(test_row, bad)
    assert s == 0.0, parsed
    # stdin test
    row2 = {
        "public_test_cases": json.dumps(
            [{"input": "3 4\n", "output": "7\n", "testtype": "stdin"}]
        )
    }
    code2 = "```python\na,b=map(int,input().split())\nprint(a+b)\n```"
    s, parsed = ev.score_coding(row2, code2)
    assert s == 1.0, parsed

    # coding_completion: fenced indented completion must preserve leading spaces and prepend partial_solution
    comp_row = {
        "task": "coding_completion",
        "partial_solution": "class Solution(object):\n    def isPossibleToSplit(self, nums):",
        "public_test_cases": json.dumps(
            [
                {"input": "[1, 1, 2, 2, 3, 4]", "output": "true", "testtype": "functional"},
                {"input": "[1, 1, 1, 1]", "output": "false", "testtype": "functional"},
            ]
        ),
    }
    fenced_completion = (
        "<think>Check frequencies <= 2.</think>\n"
        "```python\n"
        "        counts = Counter(nums)\n"
        "        return all(v <= 2 for v in counts.values())\n"
        "```"
    )
    s, parsed = ev.score_coding(comp_row, fenced_completion)
    assert s == 1.0 and parsed["parsed_answer"]["used_partial_solution"] is True, parsed

    # coding_completion: unfenced indented completion after </think>
    unfenced_completion = (
        "<think>reasoning</think>\n"
        "        counts = collections.Counter(nums)\n"
        "        return max(counts.values()) <= 2\n"
    )
    s, parsed = ev.score_coding(comp_row, unfenced_completion)
    assert s == 1.0 and parsed["parsed_answer"]["used_partial_solution"] is True, parsed

    # coding_completion: full solution repeated by model should not double-prepend partial_solution
    full_resp = (
        "```python\n"
        "class Solution(object):\n"
        "    def isPossibleToSplit(self, nums):\n"
        "        return max(Counter(nums).values()) <= 2\n"
        "```"
    )
    s, parsed = ev.score_coding(comp_row, full_resp)
    assert s == 1.0 and parsed["parsed_answer"]["used_partial_solution"] is False, parsed

    # coding_completion: wrong indentation must still fail
    bad_indent = "```python\nreturn True\n```"
    s, parsed = ev.score_coding(comp_row, bad_indent)
    assert s == 0.0, parsed

    # coding_completion: empty response must score 0.0
    s, parsed = ev.score_coding(comp_row, "<think>empty</think>")
    assert s == 0.0, parsed

    # functional LCB_generation using implicit typing.List without explicit import
    lcb_typing_row = {
        "task": "LCB_generation",
        "public_test_cases": json.dumps(
            [{"input": "[1, 2, 3]", "output": "6", "testtype": "functional"}]
        ),
    }
    lcb_typing_code = "```python\nclass Solution:\n    def total(self, nums: List[int]) -> int:\n        return sum(nums)\n```"
    s, parsed = ev.score_coding(lcb_typing_row, lcb_typing_code)
    assert s == 1.0, parsed


def test_cta_scorer():
    rows = [r for r in load_rows("livebench_100.jsonl") if r.get("task") == "cta"]
    assert len(rows) == 5
    r = rows[0]
    gt = r["ground_truth"]
    s_ok, p_ok = ev.score_livebench_example(r, f"<think>reasoning</think>\n{gt}")
    assert s_ok == 1.0 and p_ok["official_status"] is None, (s_ok, p_ok)
    s_bad, p_bad = ev.score_livebench_example(r, "<think>reasoning</think>\nwrong_column_name")
    assert s_bad == 0.0 and p_bad["official_status"] is None, (s_bad, p_bad)


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(f"[test] {t.__name__} ...", flush=True)
        t()
    print(f"All {len(tests)} test groups passed.")


if __name__ == "__main__":
    main()
