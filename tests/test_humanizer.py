import json
import re

import pytest
from typer.testing import CliRunner

import humanizer

runner = CliRunner()


def test_chunking_and_reassembly_keeps_token_order() -> None:
    text = (
        "This is paragraph one. It is intentionally long so that chunking has work to do. "
        "It includes details about Alice and Bob in 2025.\\n\\n"
        "Paragraph two keeps momentum. It includes another sentence for stability checks."
    )

    chunked = humanizer.split_text_into_paragraph_chunks(text, max_chars=80)
    rebuilt = humanizer.reassemble_paragraph_chunks(chunked)

    original_tokens = re.findall(r"\\S+", text)
    rebuilt_tokens = re.findall(r"\\S+", rebuilt)
    assert rebuilt_tokens == original_tokens


def test_compute_text_stats_shape() -> None:
    stats = humanizer.compute_text_stats("Hello world. This is a test sentence.")
    assert set(stats.keys()) == {
        "word_count",
        "sentence_count",
        "avg_sentence_len",
        "sentence_len_std",
        "type_token_ratio",
        "repeated_trigram_rate",
        "flesch_reading_ease",
    }
    assert stats["word_count"] == 7
    assert stats["sentence_count"] == 2


def test_preservation_checks_numbers_and_names() -> None:
    original = "John met NASA in New York in 2024 with 3 teammates."
    rewritten = "John met NASA in New York in 2025 with 3 teammates."
    checks = humanizer.compute_preservation_checks(original, rewritten)

    assert checks["numbers_preserved"] is False
    assert 0.0 <= checks["proper_noun_overlap_ratio"] <= 1.0


class _MockResponse:
    def __init__(self, payload: dict[str, str], status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError("HTTP failure")

    def json(self) -> dict[str, str]:
        return self._payload


def test_hybrid_success_with_mocked_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, json: dict, timeout: float) -> _MockResponse:  # noqa: A002
        assert url.endswith("/api/generate")
        assert "model" in json
        return _MockResponse({"response": "John visited New York in 2024 with 3 teammates."})

    monkeypatch.setattr(humanizer.requests, "post", fake_post)

    rewritten, engine_used, warnings = humanizer.humanize_text(
        "John visited New York in 2024 with 3 teammates.",
        engine=humanizer.Engine.hybrid,
        mode=humanizer.Mode.authentic,
        max_chars=2500,
        seed=42,
        ollama_model="llama3.1:8b",
        ollama_endpoint="http://localhost:11434",
        timeout_seconds=5,
    )

    assert rewritten
    assert engine_used == "hybrid"
    assert not warnings


def test_hybrid_fallback_when_ollama_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, json: dict, timeout: float) -> _MockResponse:  # noqa: A002
        raise humanizer.requests.ConnectionError("offline")

    monkeypatch.setattr(humanizer.requests, "post", fake_post)

    rewritten, engine_used, warnings = humanizer.humanize_text(
        "John visited New York in 2024 with 3 teammates.",
        engine=humanizer.Engine.hybrid,
        mode=humanizer.Mode.authentic,
        max_chars=2500,
        seed=42,
        ollama_model="llama3.1:8b",
        ollama_endpoint="http://localhost:11434",
        timeout_seconds=5,
    )

    assert rewritten
    assert engine_used == "rules"
    assert any("falling back" in warning.lower() for warning in warnings)


def test_cli_missing_input_uses_exit_code_2(tmp_path) -> None:
    output = tmp_path / "out.txt"
    report = tmp_path / "report.json"

    result = runner.invoke(
        humanizer.app,
        [
            "--input",
            str(tmp_path / "missing.txt"),
            "--output",
            str(output),
            "--report",
            str(report),
        ],
    )

    assert result.exit_code == humanizer.EXIT_BAD_ARGS


def test_cli_e2e_rules_writes_output_and_report(tmp_path) -> None:
    input_path = tmp_path / "sample_ai.txt"
    output_path = tmp_path / "sample_humanized.txt"
    report_path = tmp_path / "sample_report.json"

    input_path.write_text(
        "In conclusion, it is important to note that Maria completed 3 drafts in 2024. "
        "Furthermore, the team reviewed every section.",
        encoding="utf-8",
    )

    result = runner.invoke(
        humanizer.app,
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--report",
            str(report_path),
            "--engine",
            "rules",
            "--seed",
            "42",
        ],
    )

    assert result.exit_code == 0
    assert output_path.exists()
    assert report_path.exists()

    rewritten = output_path.read_text(encoding="utf-8")
    payload = json.loads(report_path.read_text(encoding="utf-8"))

    assert rewritten.strip()
    assert payload["engine_requested"] == "rules"
    assert payload["engine_used"] == "rules"
    assert "stats_before" in payload
    assert "stats_after" in payload


def test_cli_hybrid_fallback_sets_warning(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    def fake_post(url: str, json: dict, timeout: float) -> _MockResponse:  # noqa: A002
        raise humanizer.requests.ConnectionError("offline")

    monkeypatch.setattr(humanizer.requests, "post", fake_post)

    input_path = tmp_path / "sample_ai.txt"
    output_path = tmp_path / "sample_humanized.txt"
    report_path = tmp_path / "sample_report.json"

    input_path.write_text("Alice wrote 2 reports in 2024.", encoding="utf-8")

    result = runner.invoke(
        humanizer.app,
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--report",
            str(report_path),
            "--engine",
            "hybrid",
            "--seed",
            "42",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["engine_used"] == "rules"
    assert any("falling back" in warning.lower() for warning in payload["warnings"])


def test_build_iterative_attempt_schedule_matches_plan() -> None:
    schedule = humanizer.build_iterative_attempt_schedule(base_seed=42, max_attempts=4)
    assert schedule == [
        {"attempt_index": 1, "mode": humanizer.Mode.authentic, "timeout_seconds": 90.0, "seed": 42},
        {"attempt_index": 2, "mode": humanizer.Mode.authentic, "timeout_seconds": 120.0, "seed": 43},
        {"attempt_index": 3, "mode": humanizer.Mode.light, "timeout_seconds": 150.0, "seed": 44},
        {"attempt_index": 4, "mode": humanizer.Mode.light, "timeout_seconds": 180.0, "seed": 45},
    ]


def test_is_chunk_clear_enforces_strict_criteria() -> None:
    good = {"numbers_preserved": True, "proper_noun_overlap_ratio": 0.9}
    assert humanizer.is_chunk_clear([], good)
    assert not humanizer.is_chunk_clear(
        ["Ollama rewrite unavailable; falling back to rule-based output for at least one chunk."], good
    )
    assert not humanizer.is_chunk_clear(
        ["Large content drift risk detected from low token overlap; review output before use."], good
    )
    assert not humanizer.is_chunk_clear([], {"numbers_preserved": False, "proper_noun_overlap_ratio": 1.0})
    assert not humanizer.is_chunk_clear([], {"numbers_preserved": True, "proper_noun_overlap_ratio": 0.89})


def test_iterative_humanize_retries_until_chunk_is_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    call_count = {"value": 0}

    def fake_humanize_text(
        text: str,
        *,
        engine: humanizer.Engine,
        mode: humanizer.Mode,
        max_chars: int,
        seed: int,
        ollama_model: str,
        ollama_endpoint: str,
        timeout_seconds: float,
    ) -> tuple[str, str, list[str]]:
        call_count["value"] += 1
        if call_count["value"] == 1:
            return (
                text,
                "rules",
                ["Ollama rewrite unavailable; falling back to rule-based output for at least one chunk."],
            )
        return text, "hybrid", []

    monkeypatch.setattr(humanizer, "humanize_text", fake_humanize_text)

    result = humanizer.iterative_humanize_text(
        "Alice completed 2 drafts in 2024.",
        engine=humanizer.Engine.hybrid,
        chunk_size=1200,
        max_attempts=4,
        seed=42,
        ollama_model="qwen3:1.7b",
        ollama_endpoint="http://127.0.0.1:11434",
    )

    assert result["unresolved_chunk_ids"] == []
    assert result["engine_used"] == "hybrid"
    chunk_entry = result["chunk_report"]["chunks"][0]
    assert chunk_entry["resolved"] is True
    assert chunk_entry["attempt_count"] == 2
    assert chunk_entry["chosen_attempt_index"] == 2


def test_iterative_cli_unresolved_exits_4_and_writes_reports(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    def fake_humanize_text(
        text: str,
        *,
        engine: humanizer.Engine,
        mode: humanizer.Mode,
        max_chars: int,
        seed: int,
        ollama_model: str,
        ollama_endpoint: str,
        timeout_seconds: float,
    ) -> tuple[str, str, list[str]]:
        rewritten = text.replace("2024", "2025")
        warnings = ["Ollama rewrite unavailable; falling back to rule-based output for at least one chunk."]
        return rewritten, "rules", warnings

    monkeypatch.setattr(humanizer, "humanize_text", fake_humanize_text)

    input_path = tmp_path / "sample_ai.txt"
    output_path = tmp_path / "iterative_output.txt"
    report_path = tmp_path / "iterative_report.json"
    chunk_report_path = tmp_path / "iterative_chunk_report.json"
    input_path.write_text("Alice completed 2 drafts in 2024.", encoding="utf-8")

    result = runner.invoke(
        humanizer.app,
        [
            "iterative",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--report",
            str(report_path),
            "--chunk-report",
            str(chunk_report_path),
            "--engine",
            "hybrid",
            "--ollama-model",
            "qwen3:1.7b",
            "--ollama-endpoint",
            "http://127.0.0.1:11434",
        ],
    )

    assert result.exit_code == humanizer.EXIT_UNRESOLVED_CHUNKS
    assert not output_path.exists()
    assert report_path.exists()
    assert chunk_report_path.exists()
    report_payload = json.loads(report_path.read_text(encoding="utf-8"))
    chunk_payload = json.loads(chunk_report_path.read_text(encoding="utf-8"))
    assert chunk_payload["unresolved_chunks"] >= 1
    assert any("unresolved chunks" in warning.lower() for warning in report_payload["warnings"])


def test_iterative_cli_success_writes_output_and_chunk_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    def fake_humanize_text(
        text: str,
        *,
        engine: humanizer.Engine,
        mode: humanizer.Mode,
        max_chars: int,
        seed: int,
        ollama_model: str,
        ollama_endpoint: str,
        timeout_seconds: float,
    ) -> tuple[str, str, list[str]]:
        return text, "hybrid", []

    monkeypatch.setattr(humanizer, "humanize_text", fake_humanize_text)

    input_path = tmp_path / "sample_ai.txt"
    output_path = tmp_path / "iterative_output.txt"
    report_path = tmp_path / "iterative_report.json"
    chunk_report_path = tmp_path / "iterative_chunk_report.json"
    input_path.write_text("Alice completed 2 drafts in 2024.", encoding="utf-8")

    result = runner.invoke(
        humanizer.app,
        [
            "iterative",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--report",
            str(report_path),
            "--chunk-report",
            str(chunk_report_path),
            "--engine",
            "hybrid",
        ],
    )

    assert result.exit_code == 0
    assert output_path.exists()
    assert report_path.exists()
    assert chunk_report_path.exists()
    chunk_payload = json.loads(chunk_report_path.read_text(encoding="utf-8"))
    assert chunk_payload["total_chunks"] == chunk_payload["resolved_chunks"]
    assert chunk_payload["unresolved_chunks"] == 0
