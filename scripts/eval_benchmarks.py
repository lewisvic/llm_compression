#!/usr/bin/env python
"""Evaluate a local Hugging Face model on local MMLU-Pro / LiveBench splits.

Scoring is deterministic. MMLU-Pro and LiveBench math_comp use robust answer-letter
extraction. LiveBench tasks reuse official LiveBench v1 scorer logic where practical
(math, reasoning, data_analysis, language), use best-effort public-test execution for
coding, and use documented approximate IFEval-style rule checks for
instruction_following (because optional NLTK/langdetect deps are not installed).

Examples:
  python scripts/eval_benchmarks.py --model models/Qwen3.5-4B \
      --benchmarks mmlu_pro,livebench --limit 2 --output results/smoke_eval_data.json
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import difflib
import itertools
import json
import math
import os
import random
import re
import resource
import shutil
import string
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_HF_HOME = PROJECT_ROOT / "models" / ".hf_home"

# ---------------------------------------------------------------------------
# Response normalization
# ---------------------------------------------------------------------------


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks; handle an unclosed leading think block."""
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # If the model emitted an unclosed think block, drop up to the last closing tag.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    # Some non-thinking templates leave an empty think prefix.
    text = re.sub(r"^\s*<think>\s*", "", text)
    return text.strip()


def _truncate(s: str, n: int = 4000) -> str:
    if s is None:
        return ""
    return s if len(s) <= n else s[: n // 2] + "\n...(truncated)...\n" + s[-n // 2 :]


# ---------------------------------------------------------------------------
# MMLU-Pro / answer letter extraction
# ---------------------------------------------------------------------------


def extract_choice_letter(response: str, valid: str = "ABCDEFGHIJ") -> Optional[str]:
    """Extract a multiple-choice letter robustly from a model response."""
    t = strip_think(response).strip()
    if not t:
        return None
    valid_set = set(valid)

    # 1) Explicit boxed answer.
    boxed = re.findall(r"\\boxed\s*\{\s*(?:\\text\s*\{\s*)?([A-Ja-j])\s*\}?\s*\}", t)
    if boxed:
        c = boxed[-1].upper()
        if c in valid_set:
            return c

    # 2) Explicit answer/option markers (take the last one).
    marker_patterns = [
        r"(?:final\s+answer|correct\s+(?:answer|option|choice)|answer|option|choice)\s*(?:is|:|=)?\s*[\*`\"'\(\[]*\s*([A-J])\b",
        r"\b([A-J])\s*(?:is\s+the\s+correct|is\s+correct)\b",
    ]
    best_pos = -1
    best_letter = None
    # Prefer markers as close to the end as possible (final answer wins).
    for pat in marker_patterns:
        for m in re.finditer(pat, t, flags=re.IGNORECASE):
            c = m.group(1).upper()
            if c in valid_set and m.start() >= best_pos:
                best_pos = m.start()
                best_letter = c
    if best_letter is not None:
        return best_letter

    # 3) Response begins with a letter (possibly wrapped in punctuation/bold).
    m = re.match(r"^[\s\*\"'\(\[\{-]*([A-J])(?:[\)\]\.\:\s\*,\"'-]|$)", t)
    if m:
        c = m.group(1).upper()
        if c in valid_set:
            return c

    # 4) Standalone letter in the last non-empty line.
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    candidates: list[tuple[int, str]] = []
    for ln in lines[-3:]:
        for m in re.finditer(r"(?<![A-Za-z0-9])([A-J])(?![A-Za-z0-9])", ln):
            c = m.group(1).upper()
            if c in valid_set:
                candidates.append((len(ln) - m.start(), c))
    if candidates:
        return candidates[0][1]
    return None


def score_mmlu_pro(row: dict[str, Any], response: str) -> tuple[float, dict[str, Any]]:
    answer = str(row.get("answer", "")).strip().upper()
    parsed = extract_choice_letter(response, valid="ABCDEFGHIJ")
    score = 1.0 if parsed is not None and parsed == answer else 0.0
    return score, {"parsed_answer": parsed, "ground_truth": answer}


# ---------------------------------------------------------------------------
# LiveBench math scorers (adapted from official LiveBench v1)
# ---------------------------------------------------------------------------


def last_boxed_only_string(string: str) -> Optional[str]:
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None
    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1
    if right_brace_idx is None:
        return None
    return string[idx : right_brace_idx + 1].replace("$", "").replace("fbox", "boxed")


def remove_boxed(s: str) -> str:
    if s is None:
        return ""
    if "\\boxed " in s:
        left = "\\boxed "
        if s.startswith(left):
            return s[len(left) :]
    left = "\\boxed{"
    if s.startswith(left) and s.endswith("}"):
        return s[len(left) : -1]
    # Be permissive if malformed.
    return re.sub(r"^\\boxed\s*\{?", "", s).rstrip("}")


def _normalize_final_answer(final_answer: str) -> str:
    final_answer = final_answer.split("=")[-1]
    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{\[])", "sqrt{\\2}", final_answer)
    final_answer = final_answer.replace("$", "")
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")
    return final_answer.strip()


def _latex_to_sympy(expr: str):
    """Best-effort LaTeX -> sympy conversion without lark/latex2sympy2."""
    try:
        import sympy
    except Exception:
        return None
    s = expr.strip()
    if not s:
        return None
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\!", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\pi", "pi").replace("\\infty", "oo")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # \frac{a}{b} -> (a)/(b)
    for _ in range(4):
        s2 = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", s)
        if s2 == s:
            break
        s = s2
    s = s.replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("\\", "")
    s = s.replace(" ", "")
    try:
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
            convert_xor,
        )

        return parse_expr(
            s,
            transformations=standard_transformations
            + (implicit_multiplication_application, convert_xor),
            evaluate=True,
        )
    except Exception:
        try:
            return sympy.sympify(s, evaluate=True)
        except Exception:
            return None


def _math_equiv(gt: str, ans: str) -> bool:
    gt_n = _normalize_final_answer(gt)
    ans_n = _normalize_final_answer(ans)
    if gt_n.lower().replace(" ", "") == ans_n.lower().replace(" ", ""):
        return True
    g = _latex_to_sympy(gt_n)
    a = _latex_to_sympy(ans_n)
    if g is not None and a is not None:
        try:
            import sympy

            diff = sympy.simplify(g - a)
            if diff == 0:
                return True
            try:
                if abs(complex(diff.evalf())) < 1e-3:
                    return True
            except Exception:
                pass
            # Also accept exact negative (official evaluator tolerates it).
            try:
                if sympy.simplify(g + a) == 0:
                    return True
            except Exception:
                pass
        except Exception:
            pass
    # Final numeric fallback.
    try:
        if abs(float(gt_n) - float(ans_n)) < 1e-3:
            return True
    except Exception:
        pass
    return False


def score_math_amps_hard(row: dict[str, Any], response: str) -> tuple[float, dict[str, Any]]:
    gt = row.get("ground_truth")
    if isinstance(gt, list):
        gt = gt[-1]
    gt = str(gt)
    llm = strip_think(response)
    for old, new in [
        ("+C", ""), ("+ C", ""), ("+ c", ""), ("+c", ""),
        ("\\\\fbox{", "\\\\boxed{"),
        ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"),
        ("\\left", ""), ("\\right", ""), ("\\bigl", ""), ("\\bigr", ""),
        ("\\Bigl", ""), ("\\Bigr", ""), ("\\,", ""), ("\\;", ""),
        ("\n", ""), ("\\cdot", "*"),
    ]:
        llm = llm.replace(old, new)
    gt_clean = gt.replace("\\left", "").replace("\\right", "").replace(" ^", "^").replace("\\ ", "*")
    parsed = None
    lb = last_boxed_only_string(llm)
    if lb:
        parsed = _normalize_final_answer(remove_boxed(lb))
    if parsed is None:
        last_line = llm.split("\n")[-1]
        if last_line.count("$") >= 2:
            close_pos = last_line.rfind("$")
            if last_line[close_pos - 1] == "$":
                close_pos -= 1
            open_pos = last_line.rfind("$", 0, close_pos)
            math_expr = last_line[open_pos + 1 : close_pos]
            if "=" in math_expr:
                math_expr = math_expr.split("=")[-1].strip()
            parsed = _normalize_final_answer(math_expr)
    score = 0.0
    if parsed is not None:
        if _math_equiv(gt_clean, parsed):
            score = 1.0
    if score == 0.0:
        # Official suffix fallback.
        ans_l = llm.rstrip()
        if ans_l.endswith("."):
            ans_l = ans_l[:-1]
        if len(ans_l) >= len(gt_clean) and ans_l[-len(gt_clean) :] == gt_clean:
            parsed = ans_l[-len(gt_clean) :]
            score = 1.0
    return score, {"parsed_answer": parsed, "ground_truth": gt}


def score_math_comp(row: dict[str, Any], response: str) -> tuple[float, dict[str, Any]]:
    gt = str(row.get("ground_truth", "")).strip().upper()
    t = strip_think(response)
    parsed = extract_choice_letter(t, valid="ABCDE")
    score = 1.0 if parsed == gt and gt else 0.0
    # Official checks: repeated answer letter and <solution> tag.
    if score == 0.0 and gt:
        sol = re.findall(r"<solution>(.*?)</solution>", t, flags=re.DOTALL)
        if sol:
            ss = sol[-1].strip()
            if len(set(ss)) == 1 and ss[0].upper() == gt:
                score = 1.0
                parsed = gt
        if gt * 4 in t:
            score = 1.0
            parsed = gt
    return score, {"parsed_answer": parsed, "ground_truth": gt}


def _extract_olympiad_numbers(generation: str) -> list[Any]:
    numbers = None
    if "answer:" in generation.lower():
        lines = generation.lower().strip().split("\n")
        answer_line = None
        answer_index = None
        for i, line in enumerate(lines):
            if "answer:" in line:
                answer_line = line
                answer_index = i
        if answer_line is not None:
            answer_str = (
                answer_line.split("answer:")[1]
                .replace("answer:", "")
                .replace("**", "")
                .replace(".", "")
                .strip()
            )
            if answer_str == "" and answer_index is not None and answer_index < len(lines) - 1:
                answer_str = (
                    lines[answer_index + 1].replace("answer:", "").replace("**", "").replace(".", "").strip()
                )
            numbers = []
            for n in answer_str.split(","):
                n = (
                    n.strip()
                    .split(" ")[-1]
                    .replace("$", "")
                    .replace("{", "")
                    .replace("}", "")
                    .replace("\\", "")
                    .replace("boxed", "")
                    .replace("<", "")
                    .replace(">", "")
                )
                try:
                    numbers.append(int(n))
                except Exception:
                    numbers.append("NO ANSWER")
            if len(numbers) == 0 or set(numbers) == {"NO ANSWER"}:
                numbers = None
    if numbers is None and "\\boxed" in generation:
        boxed = last_boxed_only_string(generation)
        string = remove_boxed(boxed) if boxed is not None else generation
        string = string.replace("\\text{", "").replace("}", "").replace("\\", "")
        numbers = []
        for n in string.strip().split(","):
            try:
                numbers.append(int(n.strip()))
            except Exception:
                numbers.append("NO ANSWER")
        if len(numbers) == 0 or set(numbers) == {"NO ANSWER"}:
            numbers = None
    if numbers is None:
        last_line = generation.strip().lower().split("\n")[-1]
        numbers = []
        for n in last_line.strip().split(","):
            n = re.sub(r"^[^0-9]+", "", n)
            n = re.sub(r"[^0-9]+$", "", n).strip()
            if len(n) == 0:
                continue
            try:
                numbers.append(int(n))
            except Exception:
                numbers.append("NO ANSWER")
        if len(numbers) == 0 or set(numbers) == {"NO ANSWER"}:
            numbers = None
    if numbers is None:
        split_string = "answer:"
        parts = [k.strip() for k in generation.lower().split(split_string)[-1].split(",")]
        new_numbers = []
        for i, n in enumerate(parts):
            n = re.sub(r"^[^0-9]+", "", n)
            n2 = re.sub(r"[^0-9]+$", "", n).strip()
            if n2 != "":
                try:
                    new_numbers.append(int(n2))
                except Exception:
                    pass
            if i > 0 and n != n2:
                break
        numbers = new_numbers
    return numbers or []


def score_math_olympiad(row: dict[str, Any], response: str) -> tuple[float, dict[str, Any]]:
    gt_raw = row.get("ground_truth", "")
    try:
        gt = [int(n) for n in str(gt_raw).split(",")]
    except Exception:
        return 0.0, {"parsed_answer": None, "ground_truth": gt_raw, "error": "bad_gt"}
    completions = _extract_olympiad_numbers(strip_think(response))
    match = [(completions[i] == gt[i]) if i < len(gt) else 0 for i in range(len(completions))]
    score = sum(match) / len(match) if match else 0.0
    return float(score), {"parsed_answer": completions, "ground_truth": gt}


# ---------------------------------------------------------------------------
# LiveBench reasoning scorers
# ---------------------------------------------------------------------------


def score_web_of_lies(row: dict[str, Any], response: str) -> tuple[float, dict[str, Any]]:
    """Adapted from official LiveBench v1 web_of_lies_v2 scorer."""
    gt = str(row.get("ground_truth", "")).lower()
    llm_answer = strip_think(response)
    score = 0.0
    parsed_answer = None
    solution_matches = re.findall(r"<solution>(.*?)</solution>", llm_answer)
    if len(solution_matches) == 0:
        solution_matches = re.findall(r"</solution>(.*?)</solution>", llm_answer)
    if solution_matches:
        parsed_answer = solution_matches[-1]
    bold_words = re.findall(r"\*\*(.*?)\*\*", llm_answer)
    if parsed_answer is None and bold_words:
        bw = [
            word.lower().strip().replace(",", "").replace(".", "")[0 : max(len(word), 3)]
            for match in bold_words
            for word in match.split()
        ]
        parsed_list = []
        i = len(bw) - 1
        while i >= 0 and len(parsed_list) < 3:
            if bw[i] in ["yes", "no", "unknown"]:
                parsed_list = [bw[i]] + parsed_list
            i -= 1
        parsed_answer = ", ".join(parsed_list) if parsed_list else None
    if (parsed_answer is None or parsed_answer.strip() == ""):
        la = llm_answer.replace("\\\\boxed{\\\\textbf{", "\\\\boxed{").replace("\\\\fbox{", "\\\\boxed{").replace("\\textbf{", "\\boxed{")
        last_boxed = last_boxed_only_string(la)
        if last_boxed:
            parsed_answer = remove_boxed(last_boxed)
    if parsed_answer is None:
        final_comb = None
        final_comb_index = -1
        for comb in itertools.product(["yes", "no", "unknown"], repeat=3):
            s = ", ".join(comb)
            index = llm_answer.lower().find(s)
            if index != -1 and index > final_comb_index:
                final_comb = comb
                final_comb_index = index
        if final_comb is not None:
            parsed_answer = ", ".join(final_comb)
    if parsed_answer and parsed_answer == gt:
        score = 1.0
    if parsed_answer and parsed_answer.count("yes") + parsed_answer.count("no") + parsed_answer.count("unknown") == 3 and gt in parsed_answer:
        score = 1.0
    return score, {"parsed_answer": parsed_answer, "ground_truth": gt}


_OFFICIAL_COMMON = None
_OFFICIAL_COMMON_TRIED = False


def _official_common():
    global _OFFICIAL_COMMON, _OFFICIAL_COMMON_TRIED
    if _OFFICIAL_COMMON_TRIED:
        return _OFFICIAL_COMMON
    _OFFICIAL_COMMON_TRIED = True
    try:
        p = str(PROJECT_ROOT / "third_party" / "livebench")
        if p not in sys.path:
            sys.path.insert(0, p)
        from livebench.judges.v1 import common as official_common  # type: ignore

        _OFFICIAL_COMMON = official_common
    except Exception:
        _OFFICIAL_COMMON = None
    return _OFFICIAL_COMMON


def score_with_official_common(row: dict[str, Any], response: str, task: str) -> tuple[float, dict[str, Any]]:
    common = _official_common()
    if common is not None:
        try:
            score, status = common.score_answer(task, row, strip_think(response))
            return float(score), {"official_status": status, "method": "livebench_v1_official"}
        except Exception as e:
            pass
    # Approximate fallback: normalized exact/set match.
    gt = str(row.get("ground_truth", "")).strip()
    ans = strip_think(response).strip()
    score = 1.0 if ans.lower() == gt.lower() else 0.0
    return score, {"parsed_answer": ans[:200], "ground_truth": gt, "method": "fallback_exact"}


# ---------------------------------------------------------------------------
# LiveBench language scorers (adapted from official LiveBench v1 writing)
# ---------------------------------------------------------------------------


def _group_words(words: list[str]) -> list[set[str]]:
    groups: list[set[str]] = [set()]
    words = [w.strip().lower() for w in words]
    for word in words:
        if len(groups[-1]) == 4:
            groups.append(set())
        groups[-1].add(word)
    return groups


def score_connections(row: dict[str, Any], response: str) -> tuple[float, dict[str, Any]]:
    gt = str(row.get("ground_truth", ""))
    llm_answer = strip_think(response)
    solution_matches = re.findall(r"<solution>(.*?)</solution>", llm_answer)
    if len(solution_matches) == 0:
        solution_matches = re.findall(r"<solution>(.*?)</solution>", llm_answer.replace("\n", ""))
    if len(solution_matches) == 0:
        solution_matches = re.findall(r"</solution>(.*?)</solution>", llm_answer)
    if len(solution_matches) == 0:
        solution_matches = re.findall(r"</solution>(.*?)</solution>", llm_answer.replace("\n", ""))
    ground_truth_words = gt.split(",")
    if len(solution_matches) == 0 and "\\boxed" in llm_answer:
        boxed = last_boxed_only_string(llm_answer)
        if boxed:
            solution_matches = [remove_boxed(boxed).replace("\\text{", "").replace("}", "").replace("\\", "")]
    solution_matches = [match.replace("\n", "") for match in solution_matches]
    if len(solution_matches) == 0:
        # Fallback: try markdown bold groups like old scorer.
        bold_words = re.findall(r"\*\*(.*?)\*\*", llm_answer.replace("\n", ""))
        if bold_words:
            bold_words = [words.split(",") for words in bold_words]
            gt_groups = _group_words(ground_truth_words)
            max_score = 0.0
            for out_group_words in bold_words:
                out_groups = _group_words(out_group_words)
                correct = 0
                for g in gt_groups:
                    for og in out_groups:
                        if all(word in og for word in g):
                            correct += 1
                            break
                max_score = max(max_score, correct / len(gt_groups))
            return max_score, {"parsed_answer": bold_words, "ground_truth": gt}
        return 0.0, {"parsed_answer": None, "ground_truth": gt}
    if len(solution_matches) > 1:
        all_words = []
        for match in solution_matches:
            all_words.extend(match.split(","))
        solution_words = all_words[-len(ground_truth_words) :]
    else:
        solution_words = solution_matches[-1].split(",")
    llm_groups = _group_words(solution_words)
    gt_groups = _group_words(ground_truth_words)
    correct_groups = sum(1 for g in llm_groups if g in gt_groups)
    score = correct_groups / len(gt_groups)
    return float(score), {"parsed_answer": solution_words, "ground_truth": gt}


def _extract_plot_summary(text: str) -> str:
    match = re.search(r"<PLOT_SUMMARY>(.*)</PLOT_SUMMARY>", text, re.DOTALL)
    if not match:
        match = re.search(r"<PLOT_SUMMARY>(.*)", text, re.DOTALL)
    return match.group(1) if match else text


def _levenshtein(a: list[Any], b: list[Any]) -> int:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(n + 1):
        dp[i][0] = i
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[n][m]


def score_plot_unscrambling(row: dict[str, Any], response: str) -> tuple[float, dict[str, Any]]:
    gt = str(row.get("ground_truth", ""))
    llm_answer = strip_think(response)
    llm_answer = _extract_plot_summary(llm_answer)
    gt_sentences = [s.strip() for s in gt.split(".")]
    ans_sentences = [
        s.strip()
        for s in llm_answer.split(".")
        if s.strip() not in ("", "</PLOT_SUMMARY>", "**End of Plot Summary**")
    ]
    gt_sentences = [s for s in gt_sentences if s]
    ans_sentences = [s for s in ans_sentences if s]
    ans_ordering = []
    for x in gt_sentences:
        best_match = difflib.get_close_matches(x, ans_sentences, n=1, cutoff=0.0)
        if best_match:
            ans_ordering.append(ans_sentences.index(best_match[0]))
    n_gt = len(gt_sentences)
    if n_gt == 0:
        return 0.0, {"parsed_answer": ans_ordering, "ground_truth": gt}
    raw_distance = _levenshtein(list(range(n_gt)), ans_ordering)
    score = max(0.0, 1.0 - (raw_distance / n_gt))
    return float(score), {"parsed_answer": ans_ordering, "ground_truth": gt, "n_sentences": n_gt}


def score_typos(row: dict[str, Any], response: str) -> tuple[float, dict[str, Any]]:
    gt = str(row.get("ground_truth", ""))
    llm_answer = strip_think(response)
    solution_matches = re.findall(r"<solution>(.*?)</solution>", llm_answer)
    if solution_matches:
        parsed_answer = solution_matches[-1]
    else:
        parsed_answer = llm_answer.replace("<solution>", "").replace("</solution>", "")
        m = re.search(r".* --- (.*?) --- .*", parsed_answer)
        if m:
            parsed_answer = m.group(1)
    parsed_answer = " ".join([p for p in parsed_answer.strip().split("\n") if p])
    score = 1.0 if gt in parsed_answer else 0.0
    return score, {"parsed_answer": parsed_answer[:500], "ground_truth": gt}


# ---------------------------------------------------------------------------
# LiveBench instruction_following: approximate IFEval-style checks
# ---------------------------------------------------------------------------

_CONSTRAINED_RESPONSE_OPTIONS = ("My answer is yes.", "My answer is no.", "My answer is maybe.")


def _count_sentences(text: str) -> int:
    # Approximate IFEval instruction_following_eval.util.count_sentences.
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return 0
    parts = re.split(r"(?<=[\.!?])\s+", text)
    return len([p for p in parts if p.strip()])


def _count_words(text: str) -> int:
    return len(text.split())


def _relation_check(value: int, threshold: int, relation: Optional[str]) -> bool:
    if relation == "less than":
        return value < threshold
    if relation == "at least":
        return value >= threshold
    if relation == "at most":
        return value <= threshold
    if relation == "exactly":
        return value == threshold
    # Default used by IFEval when relation absent is "less than"/"at least" chosen at build time.
    return value >= threshold


def check_if_instruction(iid: str, kw: Optional[dict[str, Any]], text: str) -> bool:
    kw = kw or {}
    try:
        if iid == "keywords:forbidden_words":
            for word in kw.get("forbidden_words") or []:
                if re.search(r"\b" + re.escape(str(word)) + r"\b", text, flags=re.IGNORECASE):
                    return False
            return True
        if iid == "keywords:existence":
            for keyword in kw.get("keywords") or []:
                if not re.search(str(keyword), text, flags=re.IGNORECASE):
                    return False
            return True
        if iid == "keywords:frequency":
            # Not present in current LiveBench IF split but kept for completeness.
            keyword = kw.get("keyword", "")
            count = len(re.findall(str(keyword), text, flags=re.IGNORECASE))
            return _relation_check(count, int(kw.get("frequency", 0)), kw.get("relation"))
        if iid == "startend:end_checker":
            value = text.strip().strip('"').lower()
            phrase = str(kw.get("end_phrase", "")).strip().lower()
            return bool(phrase) and value.endswith(phrase)
        if iid == "startend:quotation":
            value = text.strip()
            return len(value) > 1 and value[0] == '"' and value[-1] == '"'
        if iid == "startend:start_checker":
            value = text.strip().lower()
            phrase = str(kw.get("start_phrase", "")).strip().lower()
            return bool(phrase) and value.startswith(phrase)
        if iid == "detectable_content:postscript":
            marker = str(kw.get("postscript_marker") or "P.S.").lower()
            if marker == "p.p.s":
                pat = r"\s*p\.\s?p\.\s?s.*$"
            elif marker == "p.s.":
                pat = r"\s*p\.\s?s\..*$"
            else:
                pat = r"\s*" + re.escape(marker) + r".*$"
            return bool(re.findall(pat, text.lower(), flags=re.MULTILINE))
        if iid == "detectable_format:title":
            titles = re.findall(r"<<[^\n]+>>", text)
            return any(t.lstrip("<").rstrip(">").strip() for t in titles)
        if iid == "detectable_format:number_bullet_lists":
            bl1 = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE)
            bl2 = re.findall(r"^\s*-.*$", text, flags=re.MULTILINE)
            return len(bl1) + len(bl2) == int(kw.get("num_bullets", 0))
        if iid == "detectable_format:json_format":
            v = (
                text.strip()
                .removeprefix("```json")
                .removeprefix("```Json")
                .removeprefix("```JSON")
                .removeprefix("```")
                .removesuffix("```")
                .strip()
            )
            try:
                json.loads(v)
                return True
            except Exception:
                return False
        if iid == "detectable_format:multiple_sections":
            splitter = str(kw.get("section_spliter") or "Section")
            sections = re.split(r"\s?" + re.escape(splitter) + r"\s?\d+\s?", text)
            return len(sections) - 1 >= int(kw.get("num_sections", 1))
        if iid == "detectable_format:constrained_response":
            return any(opt in text.strip() for opt in _CONSTRAINED_RESPONSE_OPTIONS)
        if iid == "length_constraints:number_words":
            return _relation_check(_count_words(text), int(kw.get("num_words", 0)), kw.get("relation"))
        if iid == "length_constraints:number_sentences":
            return _relation_check(_count_sentences(text), int(kw.get("num_sentences", 0)), kw.get("relation"))
        if iid == "length_constraints:number_paragraphs":
            paragraphs = re.split(r"\s?\*\*\*\s?", text)
            n = len(paragraphs)
            for idx, para in enumerate(paragraphs):
                if not para.strip():
                    if idx == 0 or idx == n - 1:
                        n -= 1
                    else:
                        return False
            return n == int(kw.get("num_paragraphs", 0))
        if iid == "length_constraints:nth_paragraph_first_word":
            paragraphs = re.split(r"\n\n", text)
            n = len(paragraphs)
            for p in paragraphs:
                if not p.strip():
                    n -= 1
            nth = int(kw.get("nth_paragraph", 1))
            if nth > n or nth < 1:
                return False
            para = paragraphs[nth - 1].strip()
            if not para:
                return False
            word = para.split()[0].strip().lstrip("'\"").lower()
            first_word = ""
            for ch in word:
                if ch in ".,?!'\"":  # punctuation
                    break
                first_word += ch
            expected = str(kw.get("first_word", "")).lower()
            return n == int(kw.get("num_paragraphs", 0)) and first_word == expected
        if iid == "combination:two_responses":
            valid = []
            responses = text.split("******")
            for index, resp in enumerate(responses):
                if not resp.strip():
                    if index != 0 and index != len(responses) - 1:
                        return False
                else:
                    valid.append(resp)
            return len(valid) == 2 and valid[0].strip() != valid[1].strip()
        if iid == "combination:repeat_prompt":
            prompt = str(kw.get("prompt_to_repeat") or "")
            return bool(prompt) and text.strip().lower().startswith(prompt.strip().lower())
        if iid == "change_case:all_caps":
            return text.upper() == text and any(c.isalpha() for c in text)
        if iid == "change_case:all_lowercase":
            return text.lower() == text
        return False
    except Exception:
        return False


def score_instruction_following(row: dict[str, Any], response: str) -> tuple[float, dict[str, Any]]:
    """Approximate IFEval-style compliance score (label: approximate_ifeval_rules)."""
    text = strip_think(response)
    m = re.search(r"<solution>(.*?)</solution>", text, re.DOTALL)
    if m:
        text = m.group(1).strip()
    ids = list(row.get("instruction_id_list") or [])
    kwargs = list(row.get("kwargs") or [])
    results = []
    for i, iid in enumerate(ids):
        kw = kwargs[i] if i < len(kwargs) and isinstance(kwargs[i], dict) else {}
        results.append(bool(check_if_instruction(str(iid), kw, text)))
    if not results:
        return 0.0, {"instruction_results": {}, "method": "approximate_ifeval_rules"}
    all_followed = all(results)
    frac = sum(results) / len(results)
    score = ((1.0 if all_followed else 0.0) + frac) / 2.0
    return float(score), {
        "instruction_results": {str(i): bool(r) for i, r in zip(ids, results)},
        "all_followed": all_followed,
        "method": "approximate_ifeval_rules",
    }


# ---------------------------------------------------------------------------
# LiveBench coding: extract code and execute public tests best-effort
# ---------------------------------------------------------------------------


_LCB_FUNCTIONAL_IMPORTS = (
    "from string import *\n"
    "from re import *\n"
    "from datetime import *\n"
    "from collections import *\n"
    "from heapq import *\n"
    "from bisect import *\n"
    "from copy import *\n"
    "from math import *\n"
    "from random import *\n"
    "from statistics import *\n"
    "from itertools import *\n"
    "from functools import *\n"
    "from operator import *\n"
    "from io import *\n"
    "from sys import *\n"
    "from json import *\n"
    "from builtins import *\n"
    "from typing import *\n"
    "import string\n"
    "import re\n"
    "import datetime\n"
    "import collections\n"
    "import heapq\n"
    "import bisect\n"
    "import copy\n"
    "import math\n"
    "import random\n"
    "import statistics\n"
    "import itertools\n"
    "import functools\n"
    "import operator\n"
    "import io\n"
    "import sys\n"
    "import json\n"
    "sys.setrecursionlimit(50000)\n\n"
)


def _strip_think_preserve_indent(text: str) -> str:
    """Remove <think>...</think> blocks while preserving leading indentation of the first code line."""
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    text = re.sub(r"^\s*<think>\s*", "", text)
    return re.sub(r"^(?:[ \t]*\r?\n)+", "", text).rstrip()


def extract_code(response: str) -> str:
    text = _strip_think_preserve_indent(response)
    # Prefer last fenced python code block, then any fenced block.
    # Preserve leading indentation on the first line (required for coding_completion).
    blocks = re.findall(r"```(?:python3?|py|Python3?)?[ \t]*\r?\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        return re.sub(r"^(?:[ \t]*\r?\n)+", "", blocks[-1]).rstrip()
    # If only opening fence, take text after it.
    m = re.search(r"```(?:python3?|py|Python3?)?[ \t]*\r?\n(.*)$", text, flags=re.DOTALL)
    if m:
        return re.sub(r"^(?:[ \t]*\r?\n)+", "", m.group(1)).rstrip()
    # Single-backtick inline snippet fallback (matches official LiveBench extraction_utils).
    stripped = text.strip()
    if len(stripped) > 1 and stripped[0] == "`" and stripped[-1] == "`" and "```" not in stripped:
        return stripped[1:-1]
    return text


def _with_functional_imports(code: str) -> str:
    """Prepend LiveCodeBench's standard LeetCode imports while keeping __future__ imports first."""
    lines = code.splitlines(keepends=True)
    future_lines = []
    rest_lines = []
    for ln in lines:
        if re.match(r"^[ \t]*from\s+__future__\s+import\b", ln):
            future_lines.append(ln)
        else:
            rest_lines.append(ln)
    return "".join(future_lines) + _LCB_FUNCTIONAL_IMPORTS + "".join(rest_lines)


def _find_function_name(code: str) -> Optional[str]:
    try:
        tree = ast.parse(code)
    except Exception:
        m = re.search(r"def\s+(\w+)\s*\(\s*self", code)
        return m.group(1) if m else None
    # Prefer a method inside class Solution.
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Solution":
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name != "__init__":
                    return sub.name
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node.name
    return None


def _preexec_limits(time_limit: int = 6):
    def _limit():
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (time_limit, time_limit))
            resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
        except Exception:
            pass

    return _limit


def _minimal_env() -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/tmp",
        "PYTHONIOENCODING": "utf-8",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }


def _outputs_match(pred: str, expected: str) -> bool:
    pred_lines = [ln.strip() for ln in pred.strip().split("\n")] if pred.strip() else []
    exp_lines = [ln.strip() for ln in expected.strip().split("\n")] if expected.strip() else []
    if len(pred_lines) != len(exp_lines):
        return False
    for p, e in zip(pred_lines, exp_lines):
        if p == e:
            continue
        try:
            pf = [float(x) for x in p.split()]
            ef = [float(x) for x in e.split()]
            if len(pf) == len(ef) and all(abs(a - b) <= 1e-5 * max(1.0, abs(b)) for a, b in zip(pf, ef)):
                continue
        except Exception:
            pass
        return False
    return True


def run_public_test(code: str, test: dict[str, Any], fn_name: Optional[str], timeout: int = 6) -> tuple[bool, str]:
    testtype = test.get("testtype", "stdin")
    tmpdir = tempfile.mkdtemp(prefix="lbeval_")
    try:
        sol_path = Path(tmpdir) / "solution.py"
        sol_code = _with_functional_imports(code) if testtype == "functional" else code
        sol_path.write_text(sol_code, encoding="utf-8")
        if testtype == "functional":
            input_str = str(test.get("input", ""))
            arg_lines = [ln for ln in input_str.strip().split("\n") if ln.strip()]
            try:
                args = [json.loads(ln) for ln in arg_lines]
            except Exception:
                args = [input_str]
            runner = (
                "import json, sys, importlib.util\n"
                "spec = importlib.util.spec_from_file_location('solution', 'solution.py')\n"
                "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
                f"fn_name = {fn_name!r}\n"
                "if hasattr(mod, 'Solution'):\n"
                "    obj = mod.Solution(); fn = getattr(obj, fn_name)\n"
                "else:\n"
                "    fn = getattr(mod, fn_name)\n"
                f"args = json.loads({json.dumps(args)!r})\n"
                "res = fn(*args)\n"
                "if isinstance(res, tuple): res = list(res)\n"
                "print(json.dumps(res))\n"
            )
            Path(tmpdir, "runner.py").write_text(runner, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "runner.py"],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=_minimal_env(),
                preexec_fn=_preexec_limits(timeout),
            )
            if proc.returncode != 0:
                return False, (proc.stderr or proc.stdout or "runtime error")[-500:]
            pred_raw = proc.stdout.strip().split("\n")[-1] if proc.stdout.strip() else ""
            expected_raw = str(test.get("output", "")).strip()
            try:
                pred_obj = json.loads(pred_raw)
                exp_obj = json.loads(expected_raw)
                return pred_obj == exp_obj, f"pred={pred_raw[:200]} expected={expected_raw[:200]}"
            except Exception:
                return pred_raw.strip() == expected_raw.strip(), f"pred={pred_raw[:200]} expected={expected_raw[:200]}"
        else:
            proc = subprocess.run(
                [sys.executable, "solution.py"],
                cwd=tmpdir,
                input=str(test.get("input", "")),
                capture_output=True,
                text=True,
                timeout=timeout,
                env=_minimal_env(),
                preexec_fn=_preexec_limits(timeout),
            )
            if proc.returncode != 0:
                return False, (proc.stderr or "runtime error")[-500:]
            expected = str(test.get("output", ""))
            ok = _outputs_match(proc.stdout, expected)
            return ok, f"pred={proc.stdout[:200]!r} expected={expected[:200]!r}"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _assemble_coding_solution(row: dict[str, Any], extracted_code: str) -> tuple[str, bool]:
    """Prepend row['partial_solution'] for completion tasks (mirrors official LiveBench coding scorer)."""
    partial = row.get("partial_solution") or ""
    if not partial:
        return extracted_code, False
    if extracted_code.startswith(partial):
        return extracted_code, False
    ps_norm = "\n".join(ln.rstrip() for ln in partial.splitlines()).strip()
    code_norm = "\n".join(ln.rstrip() for ln in extracted_code.splitlines()).strip()
    if ps_norm and code_norm.startswith(ps_norm):
        return extracted_code, False
    # If the model ignored completion instructions and emitted a full standalone `class Solution`
    # implementing the same method, avoid prepending a broken partial prefix.
    ps_fn = _find_function_name(partial)
    code_fn = _find_function_name(extracted_code)
    if ps_fn and code_fn == ps_fn and re.search(r"^\s*class\s+Solution\b", extracted_code, flags=re.MULTILINE):
        return extracted_code, False
    return partial + "\n" + extracted_code, True


def score_coding(row: dict[str, Any], response: str) -> tuple[float, dict[str, Any]]:
    extracted = extract_code(response)
    try:
        tests = json.loads(row.get("public_test_cases") or "[]")
    except Exception:
        tests = []
    if not extracted.strip():
        return 0.0, {"parsed_answer": {"extracted_code": ""}, "n_tests": len(tests), "method": "public_tests"}
    if not tests:
        return 0.0, {"parsed_answer": {"extracted_code": extracted[:500]}, "n_tests": 0, "method": "public_tests", "error": "no_public_tests"}
    code, used_partial = _assemble_coding_solution(row, extracted)
    fn_name = _find_function_name(code)
    # Limit to first 5 public tests to keep runtime bounded.
    tests = tests[:5]
    passed = 0
    details = []
    for t in tests:
        ok, msg = run_public_test(code, t, fn_name, timeout=6)
        if ok:
            passed += 1
        details.append(msg[:200])
    score = passed / len(tests)
    return float(score), {
        "parsed_answer": {
            "extracted_code": extracted[:500],
            "passed": passed,
            "total": len(tests),
            "fn_name": fn_name,
            "used_partial_solution": used_partial,
        },
        "details": details,
        "method": "public_test_execution_best_effort",
    }


def score_livebench_example(row: dict[str, Any], response: str) -> tuple[float, dict[str, Any]]:
    category = str(row.get("category", ""))
    task = str(row.get("task", ""))
    subtask = str(row.get("subtask", "")) if row.get("subtask") else ""
    if category == "math":
        if task == "math_comp":
            return score_math_comp(row, response)
        if task == "olympiad":
            return score_math_olympiad(row, response)
        if task == "AMPS_Hard":
            return score_math_amps_hard(row, response)
        return 0.0, {"error": f"unknown math task {task}"}
    if category == "reasoning":
        if task == "web_of_lies_v2":
            return score_web_of_lies(row, response)
        return score_with_official_common(row, response, task)
    if category == "data_analysis":
        return score_with_official_common(row, response, task)
    if category == "language":
        if task == "connections":
            return score_connections(row, response)
        if task == "plot_unscrambling":
            return score_plot_unscrambling(row, response)
        if task == "typos":
            return score_typos(row, response)
        return 0.0, {"error": f"unknown language task {task}"}
    if category == "instruction_following":
        return score_instruction_following(row, response)
    if category == "coding":
        return score_coding(row, response)
    return 0.0, {"error": f"unknown category {category}"}


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def build_mmlu_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    options = row.get("options") or []
    letters = string.ascii_uppercase
    opt_lines = []
    for i, opt in enumerate(options):
        opt_lines.append(f"{letters[i]}. {opt}")
    prompt = (
        f"{row.get('question', '')}\n\n"
        + "Options:\n"
        + "\n".join(opt_lines)
        + "\n\nRespond with ONLY the single letter of the correct option (A-"
        + (letters[len(options) - 1] if options else "J")
        + "), with no explanation or extra text."
    )
    return [{"role": "user", "content": prompt}]


def build_livebench_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    prompt = row.get("prompt")
    if not prompt:
        turns = row.get("turns") or []
        prompt = "\n\n".join(str(t) for t in turns)
    return [{"role": "user", "content": str(prompt)}]


def build_messages(benchmark: str, row: dict[str, Any]) -> list[dict[str, str]]:
    if benchmark == "mmlu_pro":
        return build_mmlu_messages(row)
    return build_livebench_messages(row)


# ---------------------------------------------------------------------------
# Model loading and generation
# ---------------------------------------------------------------------------


def _resolve_device(device_arg: str):
    import torch

    if device_arg == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        return "cpu"
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        print("[eval] CUDA requested but unavailable; falling back to CPU", file=sys.stderr)
        return "cpu"
    return device_arg


def load_model_and_tokenizer(model_path: str, device_arg: str, dtype_arg: str):
    import torch
    from transformers import AutoTokenizer

    dtype_map = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_arg not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype_arg}")
    dtype = dtype_map[dtype_arg]
    if device_arg == "auto" and torch.cuda.is_available():
        # For multi-GPU, let accelerate shard; otherwise use cuda:0.
        device = "auto"
    else:
        device = _resolve_device(device_arg)

    common_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if dtype != "auto":
        common_kwargs["dtype"] = dtype
    if device == "auto":
        common_kwargs["device_map"] = "auto"

    processor = None
    tokenizer = None
    try:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        tokenizer = getattr(processor, "tokenizer", None)
    except Exception as e:
        print(f"[eval] AutoProcessor unavailable ({type(e).__name__}: {e}); using AutoTokenizer", file=sys.stderr)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Decoder-only batched generation requires left padding for correct alignment.
    tokenizer.padding_side = "left"

    model = None
    errors = []
    # Prefer the multimodal wrapper for Qwen3.5 (architecture Qwen3_5ForConditionalGeneration).
    try:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_path, **common_kwargs)
    except Exception as e:
        errors.append(f"AutoModelForImageTextToText: {type(e).__name__}: {e}")
    if model is None:
        try:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(model_path, **common_kwargs)
        except Exception as e:
            errors.append(f"AutoModelForCausalLM: {type(e).__name__}: {e}")
    if model is None:
        raise RuntimeError("Failed to load model:\n" + "\n".join(errors))

    model.eval()
    if device != "auto":
        model.to(device)
    if getattr(model, "generation_config", None) is not None:
        try:
            model.generation_config.pad_token_id = tokenizer.pad_token_id
            model.generation_config.eos_token_id = tokenizer.eos_token_id
        except Exception:
            pass
    return model, tokenizer, processor, device


def render_chat(tokenizer, messages: list[dict[str, str]], enable_thinking: bool = False) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_batch(model, tokenizer, device: str, prompts: list[str], max_new_tokens: int) -> tuple[list[str], int, float]:
    import torch

    target_device = next(model.parameters()).device if device == "auto" else torch.device(device)
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        add_special_tokens=False,
    )
    enc = {k: v.to(target_device) for k, v in enc.items()}
    input_len = enc["input_ids"].shape[1]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        pad_token_id=pad_id,
        use_cache=True,
    )
    if tokenizer.eos_token_id is not None:
        gen_kwargs["eos_token_id"] = tokenizer.eos_token_id
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**enc, **gen_kwargs)
    elapsed = time.perf_counter() - start
    new_tokens = out[:, input_len:]
    texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    # Include EOS tokens in count as generated work, approximate.
    total_gen_tokens = int(new_tokens.numel())
    return texts, total_gen_tokens, elapsed


# ---------------------------------------------------------------------------
# Evaluation driver
# ---------------------------------------------------------------------------


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_benchmark(
    benchmark: str,
    model,
    tokenizer,
    device: str,
    data_dir: Path,
    limit: Optional[int],
    batch_size: int,
    max_new_tokens: int,
    seed: int,
    enable_thinking: bool = False,
    data_file: Optional[str] = None,
) -> dict[str, Any]:
    if data_file is None:
        env_key = "EVAL_MMLU_FILE" if benchmark == "mmlu_pro" else "EVAL_LB_FILE"
        data_file = os.environ.get(env_key) or ("mmlu_pro_100.jsonl" if benchmark == "mmlu_pro" else "livebench_100.jsonl")
    p_file = Path(data_file)
    path = p_file if p_file.is_absolute() else (data_dir / p_file)
    rows = load_jsonl(path)
    if limit is not None:
        rows = rows[:limit]
    records: list[dict[str, Any]] = []
    total_gen_tokens = 0
    total_gen_time = 0.0
    start_all = time.perf_counter()

    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        prompts = []
        for r in batch_rows:
            msgs = build_messages(benchmark, r)
            prompts.append(render_chat(tokenizer, msgs, enable_thinking=enable_thinking))
        responses, n_tokens, elapsed = generate_batch(model, tokenizer, device, prompts, max_new_tokens)
        total_gen_tokens += n_tokens
        total_gen_time += elapsed
        for r, prompt, resp in zip(batch_rows, prompts, responses):
            if benchmark == "mmlu_pro":
                score, parsed = score_mmlu_pro(r, resp)
            else:
                score, parsed = score_livebench_example(r, resp)
            rec = {
                "benchmark": benchmark,
                "question_id": r.get("question_id"),
                "category": r.get("category"),
                "task": r.get("task"),
                "prompt": _truncate(prompt, 3000),
                "response": _truncate(resp, 4000),
                "score": float(score),
                "correct": bool(score >= 1.0 - 1e-9),
                "parsed": parsed,
            }
            records.append(rec)
        done = min(start + batch_size, len(rows))
        avg = sum(x["score"] for x in records) / max(1, len(records))
        print(
            f"[eval:{benchmark}] {done}/{len(rows)} avg={avg:.4f} "
            f"gen={elapsed:.2f}s ({n_tokens / max(elapsed, 1e-9):.1f} tok/s)",
            flush=True,
        )

    total_time = time.perf_counter() - start_all
    overall_acc = sum(r["score"] for r in records) / len(records) if records else 0.0
    by_cat: dict[str, list[float]] = defaultdict(list)
    by_task: dict[str, list[float]] = defaultdict(list)
    for r in records:
        if r.get("category") is not None:
            by_cat[str(r["category"])].append(r["score"])
        if benchmark == "livebench" and r.get("task"):
            by_task[f"{r['category']}/{r['task']}"].append(r["score"])
    out: dict[str, Any] = {
        "benchmark": benchmark,
        "data_file": str(path),
        "count": len(records),
        "accuracy": overall_acc,
        "by_category": {k: {"count": len(v), "accuracy": sum(v) / len(v)} for k, v in sorted(by_cat.items())},
        "records": records,
    }
    if benchmark == "livebench":
        out["by_task"] = {k: {"count": len(v), "accuracy": sum(v) / len(v)} for k, v in sorted(by_task.items())}
    out["timing"] = {
        "total_time_sec": total_time,
        "generation_time_sec": total_gen_time,
        "generated_tokens_estimate": total_gen_tokens,
        "tokens_per_sec": total_gen_tokens / total_gen_time if total_gen_time > 0 else 0.0,
    }
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Path to local HF model directory.")
    parser.add_argument(
        "--benchmarks",
        default="mmlu_pro,livebench",
        help="Comma-separated list: mmlu_pro, livebench (or 'all').",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit examples per benchmark (after deterministic order).")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "results" / "eval_results.json"))
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--mmlu-max-new-tokens", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0", help="cuda:0, cuda:1, cpu, or auto")
    parser.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--enable-thinking", action="store_true", help="Use Qwen thinking mode (default: False/greedy).")
    parser.add_argument("--mmlu-file", default=None, help="MMLU-Pro JSONL filename under --data-dir (default: mmlu_pro_100.jsonl).")
    parser.add_argument("--livebench-file", default=None, help="LiveBench JSONL filename under --data-dir (default: livebench_100.jsonl).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
    import torch

    # Determinism.
    random.seed(args.seed)
    try:
        import numpy as np

        np.random.seed(args.seed)
    except Exception:
        pass
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    if benchmarks == ["all"] or "all" in benchmarks:
        benchmarks = ["mmlu_pro", "livebench"]
    for b in benchmarks:
        if b not in ("mmlu_pro", "livebench"):
            raise SystemExit(f"Unknown benchmark: {b}")
    data_dir = Path(args.data_dir)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"[eval] Loading model from {args.model} ...", flush=True)
    load_start = time.perf_counter()
    model, tokenizer, processor, device = load_model_and_tokenizer(args.model, args.device, args.dtype)
    load_time = time.perf_counter() - load_start
    print(f"[eval] Loaded in {load_time:.1f}s on {device}", flush=True)

    results: dict[str, Any] = {}
    for b in benchmarks:
        print(f"[eval] Evaluating {b} ...", flush=True)
        results[b] = evaluate_benchmark(
            b,
            model,
            tokenizer,
            device,
            data_dir,
            args.limit,
            args.batch_size,
            args.mmlu_max_new_tokens if b == "mmlu_pro" else args.max_new_tokens,
            args.seed,
            enable_thinking=args.enable_thinking,
            data_file=args.mmlu_file if b == "mmlu_pro" else args.livebench_file,
        )

    peak_vram = None
    allocated = None
    if torch.cuda.is_available():
        try:
            peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
            allocated = torch.cuda.memory_allocated() / (1024**3)
        except Exception:
            pass

    total_tokens = sum(r.get("timing", {}).get("generated_tokens_estimate", 0) for r in results.values())
    total_gen_time = sum(r.get("timing", {}).get("generation_time_sec", 0.0) for r in results.values())
    output = {
        "metadata": {
            "model": args.model,
            "benchmarks": benchmarks,
            "limit": args.limit,
            "data_dir": str(data_dir),
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "device": device,
            "dtype": args.dtype,
            "enable_thinking": args.enable_thinking,
            "greedy_decoding": True,
            "model_load_time_sec": load_time,
            "generated_tokens_estimate": total_tokens,
            "generation_time_sec": total_gen_time,
            "tokens_per_sec": total_tokens / total_gen_time if total_gen_time > 0 else 0.0,
            "peak_vram_gb": peak_vram,
            "vram_allocated_gb": allocated,
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        },
        "results": results,
        "overall": {
            b: {
                "count": r["count"],
                "accuracy": r["accuracy"],
            }
            for b, r in results.items()
        },
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(f"[eval] Wrote {out_path}")
    print(json.dumps(output["overall"], indent=2))


if __name__ == "__main__":
    main()
