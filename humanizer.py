#!/usr/bin/env python3
"""Offline text humanizer CLI with optional local Ollama rewriting."""

from __future__ import annotations

import json
import math
import os
import random
import re
from collections import Counter
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from statistics import pstdev
from typing import Any, Iterable

import requests
import textstat
import typer
from rapidfuzz import fuzz

app = typer.Typer(add_completion=False, no_args_is_help=True)

EXIT_BAD_ARGS = 2
EXIT_REWRITE_FAILURE = 3
EXIT_UNRESOLVED_CHUNKS = 4
DEFAULT_OLLAMA_ENDPOINT = "http://ollama:11434"
DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
DEFAULT_ITERATIVE_OLLAMA_ENDPOINT = "http://127.0.0.1:11434"
DEFAULT_ITERATIVE_MODEL = "qwen3:1.7b"

FALLBACK_WARNING_FRAGMENT = "falling back"
DRIFT_WARNING_FRAGMENT = "drift risk"
STRICT_PROPER_NOUN_THRESHOLD = 0.90

SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+")
DOUBLE_QUOTE_PATTERN = re.compile(r'"[^"\n]*"')
NUMBER_PATTERN = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w.])")
WORD_PATTERN = re.compile(r"[A-Za-z0-9']+")

PHRASE_REPLACEMENTS = {
    "it is important to note that": "notably,",
    "in conclusion": "to wrap up,",
    "in summary": "in short,",
    "as previously mentioned": "as noted earlier,",
    "it can be said that": "",
    "it is clear that": "",
}

HEDGING_PATTERNS = [
    re.compile(r"\bas an ai language model,?\s*", re.IGNORECASE),
    re.compile(r"\bit should be noted that\s+", re.IGNORECASE),
    re.compile(r"\bit is worth mentioning that\s+", re.IGNORECASE),
    re.compile(r"\bin this context,?\s*", re.IGNORECASE),
]

TRANSITION_VARIANTS = {
    "furthermore": ["also", "on top of that", "besides that"],
    "moreover": ["also", "what's more", "on top of that"],
    "additionally": ["also", "plus", "on top of that"],
    "however": ["still", "that said", "even so"],
    "therefore": ["so", "as a result", "because of that"],
}

CONTRACTIONS = {
    "do not": "don't",
    "does not": "doesn't",
    "did not": "didn't",
    "cannot": "can't",
    "will not": "won't",
    "is not": "isn't",
    "are not": "aren't",
    "it is": "it's",
    "that is": "that's",
    "there is": "there's",
    "we are": "we're",
    "they are": "they're",
    "I am": "I'm",
}


class Engine(str, Enum):
    rules = "rules"
    hybrid = "hybrid"


class Mode(str, Enum):
    authentic = "authentic"
    light = "light"
    aggressive = "aggressive"


def require_path_option(value: Path | None, option_name: str) -> Path:
    if value is not None:
        return value
    typer.echo(f"Missing required option: {option_name}", err=True)
    raise typer.Exit(code=EXIT_BAD_ARGS)


def validate_common_paths(
    input_path: Path,
    output_path: Path,
    report_path: Path,
    *,
    max_chars: int,
    chunk_report_path: Path | None = None,
) -> None:
    if not input_path.exists() or not input_path.is_file():
        typer.echo(f"Input file does not exist: {input_path}", err=True)
        raise typer.Exit(code=EXIT_BAD_ARGS)

    if input_path.suffix.lower() != ".txt":
        typer.echo("Input file must have a .txt extension.", err=True)
        raise typer.Exit(code=EXIT_BAD_ARGS)

    if output_path.suffix.lower() != ".txt":
        typer.echo("Output file must have a .txt extension.", err=True)
        raise typer.Exit(code=EXIT_BAD_ARGS)

    if report_path.suffix.lower() != ".json":
        typer.echo("Report file must have a .json extension.", err=True)
        raise typer.Exit(code=EXIT_BAD_ARGS)

    if chunk_report_path is not None and chunk_report_path.suffix.lower() != ".json":
        typer.echo("Chunk report file must have a .json extension.", err=True)
        raise typer.Exit(code=EXIT_BAD_ARGS)

    if max_chars < 300:
        typer.echo("--max-chars must be at least 300.", err=True)
        raise typer.Exit(code=EXIT_BAD_ARGS)


def read_input_text(input_path: Path) -> str:
    try:
        return input_path.read_text(encoding="utf-8")
    except OSError as exc:
        typer.echo(f"Failed to read input file: {exc}", err=True)
        raise typer.Exit(code=EXIT_BAD_ARGS) from exc


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def dedupe_preserve_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def normalize_for_comparison(text: str) -> str:
    return " ".join(WORD_PATTERN.findall(text.lower()))


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    return [segment.strip() for segment in SENTENCE_BOUNDARY_PATTERN.split(text) if segment.strip()]


def split_paragraphs(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    return [part.strip() for part in re.split(r"\n\s*\n", stripped) if part.strip()]


def chunk_long_segment(segment: str, max_chars: int) -> list[str]:
    words = segment.split()
    if not words:
        return []

    chunks: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        additional = len(word) + (1 if current_words else 0)
        if current_len + additional <= max_chars:
            current_words.append(word)
            current_len += additional
            continue

        if current_words:
            chunks.append(" ".join(current_words))
        current_words = [word]
        current_len = len(word)

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def chunk_paragraph(paragraph: str, max_chars: int) -> list[str]:
    paragraph = paragraph.strip()
    if not paragraph:
        return []
    if len(paragraph) <= max_chars:
        return [paragraph]

    sentences = split_sentences(paragraph)
    if not sentences:
        return chunk_long_segment(paragraph, max_chars)

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(" ".join(current))
                current = []
                current_len = 0
            chunks.extend(chunk_long_segment(sentence, max_chars))
            continue

        additional = len(sentence) + (1 if current else 0)
        if current_len + additional <= max_chars:
            current.append(sentence)
            current_len += additional
            continue

        if current:
            chunks.append(" ".join(current))
        current = [sentence]
        current_len = len(sentence)

    if current:
        chunks.append(" ".join(current))

    return chunks


def split_text_into_paragraph_chunks(text: str, max_chars: int) -> list[list[str]]:
    paragraphs = split_paragraphs(text)
    return [chunk_paragraph(paragraph, max_chars) for paragraph in paragraphs]


def reassemble_paragraph_chunks(paragraph_chunks: list[list[str]]) -> str:
    paragraphs: list[str] = []
    for chunks in paragraph_chunks:
        paragraph = " ".join(chunk.strip() for chunk in chunks if chunk.strip()).strip()
        if paragraph:
            paragraphs.append(paragraph)
    return "\n\n".join(paragraphs)


def apply_case(source: str, replacement: str) -> str:
    if not source:
        return replacement
    if source.isupper():
        return replacement.upper()
    if source[0].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def replace_case_insensitive(text: str, source: str, replacement: str) -> str:
    pattern = re.compile(re.escape(source), re.IGNORECASE)

    def _replace(match: re.Match[str]) -> str:
        return apply_case(match.group(0), replacement)

    return pattern.sub(_replace, text)


def protect_double_quotes(text: str) -> tuple[str, dict[str, str]]:
    mapping: dict[str, str] = {}

    def _replace(match: re.Match[str]) -> str:
        key = f"__QUOTE_{len(mapping)}__"
        mapping[key] = match.group(0)
        return key

    protected = DOUBLE_QUOTE_PATTERN.sub(_replace, text)
    return protected, mapping


def restore_tokens(text: str, mapping: dict[str, str]) -> str:
    restored = text
    for key, value in mapping.items():
        restored = restored.replace(key, value)
    return restored


def apply_phrase_replacements(text: str) -> str:
    updated = text
    for source, replacement in PHRASE_REPLACEMENTS.items():
        updated = replace_case_insensitive(updated, source, replacement)
    return updated


def remove_hedging(text: str) -> str:
    updated = text
    for pattern in HEDGING_PATTERNS:
        updated = pattern.sub("", updated)
    return updated


def normalize_transition_openers(text: str, rng: random.Random) -> str:
    sentences = split_sentences(text)
    if not sentences:
        return text

    normalized: list[str] = []
    for sentence in sentences:
        revised = sentence
        for opener, variants in TRANSITION_VARIANTS.items():
            pattern = re.compile(rf"^\s*{re.escape(opener)}\s*,?\s*", re.IGNORECASE)
            match = pattern.search(revised)
            if not match:
                continue

            variant = rng.choice(variants)
            if sentence[0].isupper():
                variant = variant[:1].upper() + variant[1:]
            revised = pattern.sub(f"{variant} ", revised, count=1)
            break

        normalized.append(revised.strip())

    return " ".join(normalized)


def vary_sentence_rhythm(text: str, rng: random.Random) -> str:
    sentences = split_sentences(text)
    if not sentences:
        return text

    split_pass: list[str] = []
    for sentence in sentences:
        words = WORD_PATTERN.findall(sentence)
        if len(words) >= 26 and "," in sentence and rng.random() < 0.6:
            first, second = sentence.split(",", 1)
            first = first.strip()
            second = second.strip()
            if first and second:
                if first[-1] not in ".!?":
                    first = f"{first}."
                second = second[:1].upper() + second[1:]
                split_pass.extend([first, second])
                continue
        split_pass.append(sentence)

    merged: list[str] = []
    index = 0
    while index < len(split_pass):
        current = split_pass[index]
        current_words = WORD_PATTERN.findall(current)
        if index + 1 < len(split_pass):
            nxt = split_pass[index + 1]
            next_words = WORD_PATTERN.findall(nxt)
            if len(current_words) <= 5 and len(next_words) <= 6 and rng.random() < 0.5:
                current_base = current.rstrip(".!?")
                merged.append(f"{current_base}; {nxt.lstrip()}")
                index += 2
                continue
        merged.append(current)
        index += 1

    return " ".join(merged)


def apply_contractions(text: str, mode: Mode, rng: random.Random) -> str:
    probability = {
        Mode.light: 0.25,
        Mode.authentic: 0.5,
        Mode.aggressive: 0.85,
    }[mode]

    updated = text
    for source, replacement in CONTRACTIONS.items():
        pattern = re.compile(rf"\b{re.escape(source)}\b", re.IGNORECASE)

        def _replace(match: re.Match[str]) -> str:
            if rng.random() > probability:
                return match.group(0)
            return apply_case(match.group(0), replacement)

        updated = pattern.sub(_replace, updated)

    return updated


def cleanup_text(text: str) -> str:
    cleaned = text
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,.!?;:])(?!\s|$)", r"\1 ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def apply_rule_based_rewrite(text: str, mode: Mode, rng: random.Random) -> str:
    if not text.strip():
        return text

    protected, mapping = protect_double_quotes(text)
    updated = apply_phrase_replacements(protected)
    updated = remove_hedging(updated)
    updated = normalize_transition_openers(updated, rng)
    updated = vary_sentence_rhythm(updated, rng)
    updated = apply_contractions(updated, mode, rng)
    updated = cleanup_text(updated)
    return restore_tokens(updated, mapping)


def build_ollama_prompt(chunk: str, mode: Mode) -> str:
    style_instruction = {
        Mode.light: "Make only light edits and preserve most original phrasing.",
        Mode.authentic: "Improve flow and natural voice while preserving meaning.",
        Mode.aggressive: "Substantially rephrase while preserving meaning and facts.",
    }[mode]

    return (
        "Rewrite the text below to sound naturally human and readable.\n"
        "Hard requirements:\n"
        "1) Preserve all facts, numbers, names, dates, and quoted text.\n"
        "2) Keep the original language and paragraph intent.\n"
        "3) Avoid repetitive boilerplate and robotic transitions.\n"
        "4) Do not add new claims or remove key details.\n"
        f"5) {style_instruction}\n\n"
        "Return only the rewritten text with no commentary.\n\n"
        f"Text:\n{chunk}"
    )


def rewrite_with_ollama(
    chunk: str,
    model: str,
    endpoint: str,
    timeout_seconds: float,
    seed: int,
    mode: Mode,
) -> str:
    url = f"{endpoint.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": build_ollama_prompt(chunk, mode),
        "stream": False,
        "options": {"temperature": 0.4, "seed": seed},
    }

    response = requests.post(url, json=payload, timeout=timeout_seconds)
    response.raise_for_status()
    body = response.json()
    candidate = str(body.get("response", "")).strip()
    if not candidate:
        raise RuntimeError("Ollama returned an empty response")
    return candidate


def extract_numbers(text: str) -> list[str]:
    return NUMBER_PATTERN.findall(text)


def extract_proper_nouns(text: str) -> set[str]:
    nouns: set[str] = set()
    for sentence in split_sentences(text):
        words = re.findall(r"[A-Za-z][A-Za-z'-]*", sentence)
        for index, word in enumerate(words):
            if word.isupper() and len(word) > 1:
                nouns.add(word.lower())
                continue

            if index == 0:
                continue

            if word[0].isupper() and word[1:].islower():
                nouns.add(word.lower())

    return nouns


def compute_preservation_checks(original: str, rewritten: str) -> dict[str, Any]:
    original_numbers = Counter(extract_numbers(original))
    rewritten_numbers = Counter(extract_numbers(rewritten))
    numbers_preserved = original_numbers == rewritten_numbers

    original_nouns = extract_proper_nouns(original)
    rewritten_nouns = extract_proper_nouns(rewritten)
    if not original_nouns:
        noun_overlap = 1.0
    else:
        noun_overlap = len(original_nouns & rewritten_nouns) / len(original_nouns)

    return {
        "numbers_preserved": numbers_preserved,
        "proper_noun_overlap_ratio": round(noun_overlap, 4),
    }


def compute_repeated_trigram_rate(tokens: list[str]) -> float:
    if len(tokens) < 3:
        return 0.0

    trigrams = [tuple(tokens[index : index + 3]) for index in range(len(tokens) - 2)]
    counts = Counter(trigrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(trigrams)


def compute_text_stats(text: str) -> dict[str, Any]:
    word_tokens = WORD_PATTERN.findall(text.lower())
    sentences = split_sentences(text)
    sentence_word_counts = [len(WORD_PATTERN.findall(sentence)) for sentence in sentences]

    word_count = len(word_tokens)
    sentence_count = len(sentences)

    if sentence_word_counts:
        avg_sentence_len = sum(sentence_word_counts) / len(sentence_word_counts)
        sentence_len_std = pstdev(sentence_word_counts) if len(sentence_word_counts) > 1 else 0.0
    else:
        avg_sentence_len = 0.0
        sentence_len_std = 0.0

    unique_words = len(set(word_tokens))
    type_token_ratio = unique_words / word_count if word_count else 0.0
    repeated_trigram_rate = compute_repeated_trigram_rate(word_tokens)

    try:
        flesch = float(textstat.flesch_reading_ease(text)) if text.strip() else 0.0
        if math.isnan(flesch) or math.isinf(flesch):
            flesch = 0.0
    except Exception:
        flesch = 0.0

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_sentence_len": round(avg_sentence_len, 4),
        "sentence_len_std": round(sentence_len_std, 4),
        "type_token_ratio": round(type_token_ratio, 4),
        "repeated_trigram_rate": round(repeated_trigram_rate, 4),
        "flesch_reading_ease": round(flesch, 4),
    }


def evaluate_drift_warnings(original: str, rewritten: str) -> list[str]:
    warnings: list[str] = []
    if not original.strip() and not rewritten.strip():
        return warnings

    similarity = fuzz.token_set_ratio(original, rewritten)
    if similarity < 45:
        warnings.append(
            "Large content drift risk detected from low token overlap; review output before use."
        )
    return warnings


def humanize_text(
    text: str,
    engine: Engine,
    mode: Mode,
    max_chars: int,
    seed: int,
    ollama_model: str,
    ollama_endpoint: str,
    timeout_seconds: float,
) -> tuple[str, str, list[str]]:
    rng = random.Random(seed)
    warnings: list[str] = []

    paragraph_chunks = split_text_into_paragraph_chunks(text, max_chars=max_chars)
    rewritten_paragraphs: list[list[str]] = []

    hybrid_success = False
    for chunks in paragraph_chunks:
        rewritten_chunks: list[str] = []
        for chunk in chunks:
            revised = apply_rule_based_rewrite(chunk, mode=mode, rng=rng)

            if engine == Engine.hybrid:
                try:
                    revised = rewrite_with_ollama(
                        revised,
                        model=ollama_model,
                        endpoint=ollama_endpoint,
                        timeout_seconds=timeout_seconds,
                        seed=seed,
                        mode=mode,
                    )
                    revised = cleanup_text(revised)
                    hybrid_success = True
                except Exception:
                    warnings.append(
                        "Ollama rewrite unavailable; falling back to rule-based output for at least one chunk."
                    )

            rewritten_chunks.append(revised)

        rewritten_paragraphs.append(rewritten_chunks)

    rewritten_text = reassemble_paragraph_chunks(rewritten_paragraphs)
    warnings.extend(evaluate_drift_warnings(text, rewritten_text))

    if engine == Engine.hybrid and hybrid_success:
        engine_used = Engine.hybrid.value
    else:
        engine_used = Engine.rules.value

    return rewritten_text, engine_used, dedupe_preserve_order(warnings)


def build_report(
    input_path: Path,
    output_path: Path,
    engine_requested: Engine,
    engine_used: str,
    ollama_model: str | None,
    original_text: str,
    rewritten_text: str,
    warnings: list[str],
) -> dict[str, Any]:
    report_warnings = list(warnings)
    preservation_checks = compute_preservation_checks(original_text, rewritten_text)

    if not preservation_checks["numbers_preserved"]:
        report_warnings.append(
            "At least one numeric token changed between input and output; verify factual integrity."
        )
    if preservation_checks["proper_noun_overlap_ratio"] < 0.7:
        report_warnings.append(
            "Proper noun overlap is below 0.7; review names/entities for semantic drift."
        )

    report = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "engine_requested": engine_requested.value,
        "engine_used": engine_used,
        "ollama_model": ollama_model,
        "stats_before": compute_text_stats(original_text),
        "stats_after": compute_text_stats(rewritten_text),
        "preservation_checks": preservation_checks,
        "warnings": dedupe_preserve_order(report_warnings),
        "timestamp_iso": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    return report


def has_warning_fragment(warnings: list[str], fragment: str) -> bool:
    fragment_normalized = fragment.lower()
    return any(fragment_normalized in warning.lower() for warning in warnings)


def is_chunk_clear(warnings: list[str], preservation_checks: dict[str, Any]) -> bool:
    if has_warning_fragment(warnings, FALLBACK_WARNING_FRAGMENT):
        return False
    if has_warning_fragment(warnings, DRIFT_WARNING_FRAGMENT):
        return False
    if not bool(preservation_checks.get("numbers_preserved")):
        return False
    return float(preservation_checks.get("proper_noun_overlap_ratio", 0.0)) >= STRICT_PROPER_NOUN_THRESHOLD


def score_chunk_attempt(
    *,
    is_clear_result: bool,
    warnings: list[str],
    preservation_checks: dict[str, Any],
) -> float:
    score = 0.0
    if is_clear_result:
        score += 100.0
    if bool(preservation_checks.get("numbers_preserved")):
        score += 30.0
    if not warnings:
        score += 20.0
    if not has_warning_fragment(warnings, FALLBACK_WARNING_FRAGMENT):
        score += 10.0
    score += float(preservation_checks.get("proper_noun_overlap_ratio", 0.0)) * 20.0
    if has_warning_fragment(warnings, DRIFT_WARNING_FRAGMENT):
        score -= 15.0
    return round(score, 4)


def build_iterative_attempt_schedule(base_seed: int, max_attempts: int) -> list[dict[str, Any]]:
    schedule_template = [
        (Mode.authentic, 90.0),
        (Mode.authentic, 120.0),
        (Mode.light, 150.0),
        (Mode.light, 180.0),
    ]
    selected = schedule_template[:max_attempts]
    return [
        {
            "attempt_index": attempt_index + 1,
            "mode": mode,
            "timeout_seconds": timeout_seconds,
            "seed": base_seed + attempt_index,
        }
        for attempt_index, (mode, timeout_seconds) in enumerate(selected)
    ]


def iterative_humanize_text(
    text: str,
    *,
    engine: Engine,
    chunk_size: int,
    max_attempts: int,
    seed: int,
    ollama_model: str,
    ollama_endpoint: str,
) -> dict[str, Any]:
    paragraph_chunks = split_text_into_paragraph_chunks(text, max_chars=chunk_size)
    attempt_schedule = build_iterative_attempt_schedule(seed, max_attempts)

    chosen_paragraphs: list[list[str]] = []
    unresolved_chunk_ids: list[int] = []
    chunk_entries: list[dict[str, Any]] = []
    collected_warnings: list[str] = []

    any_hybrid_success = False
    chunk_id = 1

    for paragraph_index, chunks in enumerate(paragraph_chunks):
        chosen_chunks: list[str] = []
        for chunk_index_in_paragraph, chunk in enumerate(chunks):
            attempts: list[dict[str, Any]] = []
            best_attempt_output = chunk
            best_attempt_index = 1
            best_attempt_score = -float("inf")
            resolved = False
            chosen_attempt_index = 1
            chosen_chunk_output = chunk
            chosen_attempt_warnings: list[str] = []

            for schedule_item in attempt_schedule:
                rewritten_chunk, engine_used, warnings = humanize_text(
                    chunk,
                    engine=engine,
                    mode=schedule_item["mode"],
                    max_chars=chunk_size,
                    seed=schedule_item["seed"],
                    ollama_model=ollama_model,
                    ollama_endpoint=ollama_endpoint,
                    timeout_seconds=schedule_item["timeout_seconds"],
                )

                if engine_used == Engine.hybrid.value:
                    any_hybrid_success = True

                preservation_checks = compute_preservation_checks(chunk, rewritten_chunk)
                clear_result = is_chunk_clear(warnings, preservation_checks)
                score = score_chunk_attempt(
                    is_clear_result=clear_result,
                    warnings=warnings,
                    preservation_checks=preservation_checks,
                )

                attempts.append(
                    {
                        "attempt_index": schedule_item["attempt_index"],
                        "mode": schedule_item["mode"].value,
                        "timeout_seconds": schedule_item["timeout_seconds"],
                        "seed": schedule_item["seed"],
                        "engine_used": engine_used,
                        "warnings": warnings,
                        "numbers_preserved": preservation_checks["numbers_preserved"],
                        "proper_noun_overlap_ratio": preservation_checks["proper_noun_overlap_ratio"],
                        "score": score,
                    }
                )

                if score > best_attempt_score or (
                    score == best_attempt_score and schedule_item["attempt_index"] < best_attempt_index
                ):
                    best_attempt_score = score
                    best_attempt_output = rewritten_chunk
                    best_attempt_index = schedule_item["attempt_index"]

                if clear_result:
                    resolved = True
                    chosen_attempt_index = schedule_item["attempt_index"]
                    chosen_chunk_output = rewritten_chunk
                    chosen_attempt_warnings = warnings
                    break

            if not resolved:
                chosen_attempt_index = best_attempt_index
                chosen_chunk_output = best_attempt_output
                unresolved_chunk_ids.append(chunk_id)
                for attempt in attempts:
                    if attempt["attempt_index"] == chosen_attempt_index:
                        chosen_attempt_warnings = list(attempt["warnings"])
                        break

            chosen_chunks.append(chosen_chunk_output)
            collected_warnings.extend(chosen_attempt_warnings)
            chunk_entries.append(
                {
                    "chunk_id": chunk_id,
                    "paragraph_index": paragraph_index,
                    "chunk_index_in_paragraph": chunk_index_in_paragraph,
                    "attempt_count": len(attempts),
                    "resolved": resolved,
                    "chosen_attempt_index": chosen_attempt_index,
                    "attempts": attempts,
                }
            )
            chunk_id += 1

        chosen_paragraphs.append(chosen_chunks)

    rewritten_text = reassemble_paragraph_chunks(chosen_paragraphs)
    collected_warnings.extend(evaluate_drift_warnings(text, rewritten_text))
    if unresolved_chunk_ids:
        unresolved_text = ", ".join(str(value) for value in unresolved_chunk_ids)
        collected_warnings.append(
            f"Unresolved chunks after max attempts: {unresolved_text}. Manual review required."
        )

    engine_used = Engine.hybrid.value if any_hybrid_success else Engine.rules.value

    chunk_report = {
        "total_chunks": len(chunk_entries),
        "resolved_chunks": len(chunk_entries) - len(unresolved_chunk_ids),
        "unresolved_chunks": len(unresolved_chunk_ids),
        "timestamp_iso": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "model": ollama_model,
        "endpoint": ollama_endpoint,
        "clear_thresholds": {
            "numbers_preserved": True,
            "proper_noun_overlap_min": STRICT_PROPER_NOUN_THRESHOLD,
            "disallowed_warning_fragments": [FALLBACK_WARNING_FRAGMENT, DRIFT_WARNING_FRAGMENT],
        },
        "chunks": chunk_entries,
    }

    return {
        "rewritten_text": rewritten_text,
        "engine_used": engine_used,
        "warnings": dedupe_preserve_order(collected_warnings),
        "chunk_report": chunk_report,
        "unresolved_chunk_ids": unresolved_chunk_ids,
    }


@app.callback(invoke_without_command=True)
def rewrite(
    ctx: typer.Context,
    input: Path | None = typer.Option(None, "--input", help="Path to the input .txt file."),
    output: Path | None = typer.Option(None, "--output", help="Path to the rewritten output .txt file."),
    report: Path | None = typer.Option(None, "--report", help="Path to the output report .json file."),
    engine: Engine = typer.Option(Engine.hybrid, "--engine", help="Rewrite engine: rules or hybrid."),
    mode: Mode = typer.Option(Mode.authentic, "--mode", help="Rewrite intensity mode."),
    ollama_model: str = typer.Option(
        DEFAULT_OLLAMA_MODEL,
        "--ollama-model",
        help="Ollama model tag to use when engine=hybrid.",
    ),
    ollama_endpoint: str = typer.Option(
        os.getenv("OLLAMA_ENDPOINT", DEFAULT_OLLAMA_ENDPOINT),
        "--ollama-endpoint",
        help="Local Ollama API endpoint.",
    ),
    max_chars: int = typer.Option(2500, "--max-chars", help="Max characters per rewrite chunk."),
    seed: int = typer.Option(42, "--seed", help="Random seed for deterministic behavior."),
    timeout_seconds: float = typer.Option(45.0, "--timeout-seconds", help="Ollama request timeout."),
) -> None:
    """Backward-compatible rewrite mode when called without a subcommand."""
    if ctx.invoked_subcommand is not None:
        return

    input_path = require_path_option(input, "--input")
    output_path = require_path_option(output, "--output")
    report_path = require_path_option(report, "--report")
    validate_common_paths(input_path, output_path, report_path, max_chars=max_chars)
    original_text = read_input_text(input_path)

    try:
        rewritten_text, engine_used, warnings = humanize_text(
            original_text,
            engine=engine,
            mode=mode,
            max_chars=max_chars,
            seed=seed,
            ollama_model=ollama_model,
            ollama_endpoint=ollama_endpoint,
            timeout_seconds=timeout_seconds,
        )
    except Exception as exc:
        typer.echo(f"Rewrite failed: {exc}", err=True)
        raise typer.Exit(code=EXIT_REWRITE_FAILURE) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    payload = build_report(
        input_path=input_path,
        output_path=output_path,
        engine_requested=engine,
        engine_used=engine_used,
        ollama_model=ollama_model if engine == Engine.hybrid else None,
        original_text=original_text,
        rewritten_text=rewritten_text,
        warnings=warnings,
    )

    try:
        output_path.write_text(rewritten_text, encoding="utf-8")
        write_json(report_path, payload)
    except OSError as exc:
        typer.echo(f"Failed to write output files: {exc}", err=True)
        raise typer.Exit(code=EXIT_REWRITE_FAILURE) from exc

    typer.echo(f"Engine used: {engine_used}")
    typer.echo(f"Warnings: {len(payload['warnings'])}")
    typer.echo(f"Output: {output_path}")
    typer.echo(f"Report: {report_path}")


@app.command("iterative")
def iterative(
    input: Path = typer.Option(..., "--input", help="Path to the input .txt file."),
    output: Path = typer.Option(..., "--output", help="Path to the rewritten output .txt file."),
    report: Path = typer.Option(..., "--report", help="Path to the output report .json file."),
    chunk_report: Path = typer.Option(
        ..., "--chunk-report", help="Path to chunk-by-chunk metadata report (.json)."
    ),
    engine: Engine = typer.Option(Engine.hybrid, "--engine", help="Iterative mode currently requires hybrid."),
    ollama_model: str = typer.Option(
        DEFAULT_ITERATIVE_MODEL,
        "--ollama-model",
        help="Ollama model tag for iterative chunk rewriting.",
    ),
    ollama_endpoint: str = typer.Option(
        os.getenv("OLLAMA_ENDPOINT", DEFAULT_ITERATIVE_OLLAMA_ENDPOINT),
        "--ollama-endpoint",
        help="Local Ollama API endpoint.",
    ),
    chunk_size: int = typer.Option(1200, "--chunk-size", help="Chunk size used for iterative processing."),
    max_attempts: int = typer.Option(4, "--max-attempts", help="Hard cap on attempts per chunk (max 4)."),
    seed: int = typer.Option(42, "--seed", help="Base random seed."),
) -> None:
    """Iterative chunk-by-chunk rewrite with strict clear criteria."""
    if engine != Engine.hybrid:
        typer.echo("Iterative mode requires --engine hybrid.", err=True)
        raise typer.Exit(code=EXIT_BAD_ARGS)

    if max_attempts < 1 or max_attempts > 4:
        typer.echo("--max-attempts must be between 1 and 4.", err=True)
        raise typer.Exit(code=EXIT_BAD_ARGS)

    validate_common_paths(
        input,
        output,
        report,
        max_chars=chunk_size,
        chunk_report_path=chunk_report,
    )
    original_text = read_input_text(input)

    try:
        result = iterative_humanize_text(
            original_text,
            engine=engine,
            chunk_size=chunk_size,
            max_attempts=max_attempts,
            seed=seed,
            ollama_model=ollama_model,
            ollama_endpoint=ollama_endpoint,
        )
    except Exception as exc:
        typer.echo(f"Iterative rewrite failed: {exc}", err=True)
        raise typer.Exit(code=EXIT_REWRITE_FAILURE) from exc

    payload = build_report(
        input_path=input,
        output_path=output,
        engine_requested=engine,
        engine_used=result["engine_used"],
        ollama_model=ollama_model,
        original_text=original_text,
        rewritten_text=result["rewritten_text"],
        warnings=result["warnings"],
    )

    try:
        write_json(report, payload)
        write_json(chunk_report, result["chunk_report"])
        if not result["unresolved_chunk_ids"]:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(result["rewritten_text"], encoding="utf-8")
    except OSError as exc:
        typer.echo(f"Failed to write iterative outputs: {exc}", err=True)
        raise typer.Exit(code=EXIT_REWRITE_FAILURE) from exc

    typer.echo(f"Engine used: {result['engine_used']}")
    typer.echo(f"Warnings: {len(payload['warnings'])}")
    typer.echo(f"Report: {report}")
    typer.echo(f"Chunk report: {chunk_report}")

    if result["unresolved_chunk_ids"]:
        typer.echo(
            "Unresolved chunks remained after max attempts. Output file was not written.", err=True
        )
        raise typer.Exit(code=EXIT_UNRESOLVED_CHUNKS)

    typer.echo(f"Output: {output}")


if __name__ == "__main__":
    app()
