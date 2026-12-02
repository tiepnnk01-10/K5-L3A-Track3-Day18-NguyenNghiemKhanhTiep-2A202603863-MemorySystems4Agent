from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens

# Công thức quality (0–5), heuristic offline — KHÔNG phải đánh giá ngữ nghĩa của model thật:
#   coverage   = số chuỗi kỳ vọng xuất hiện / số chuỗi kỳ vọng          -> tối đa 3 điểm
#   concise    = 1 nếu 0 < tokens(answer) <= 120; 0.5 nếu <= 250; 0      -> tối đa 1 điểm
#   confident  = 1 nếu answer không rỗng và không chứa cụm "chưa có/không biết" -> tối đa 1 điểm
QUALITY_COVERAGE_POINTS = 3.0
QUALITY_CONCISE_TOKENS = 120
QUALITY_ACCEPTABLE_TOKENS = 250
UNCERTAINTY_MARKERS = ("chưa có", "không biết", "không rõ", "không nhớ")

COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON và kiểm tra cấu trúc tối thiểu (id, user_id, turns, recall_questions)."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of conversations")
    for conversation in data:
        missing = {"id", "user_id", "turns", "recall_questions"} - set(conversation)
        if missing:
            raise ValueError(f"{path}: conversation missing fields {sorted(missing)}")
    return data


def _hits(answer: str, expected: list[str]) -> int:
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) in normalized)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu đủ mọi chuỗi kỳ vọng, 0.5 nếu một phần, 0 nếu không có hoặc expected rỗng (NFC + casefold)."""

    if not expected:
        return 0.0
    hits = _hits(answer, expected)
    if hits == len(expected):
        return 1.0
    return 0.5 if hits else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm 0–5 = coverage (3) + concise (1) + confident (1); xem công thức ở đầu module."""

    if not (answer or "").strip():
        return 0.0
    coverage = _hits(answer, expected) / len(expected) if expected else 0.0
    tokens = estimate_tokens(answer)
    if tokens <= QUALITY_CONCISE_TOKENS:
        concise = 1.0
    elif tokens <= QUALITY_ACCEPTABLE_TOKENS:
        concise = 0.5
    else:
        concise = 0.0
    confident = 0.0 if any(marker in _norm(answer) for marker in UNCERTAINTY_MARKERS) else 1.0
    return round(min(5.0, QUALITY_COVERAGE_POINTS * coverage + concise + confident), 3)


def _unique_thread(base: str, used: set[str]) -> str:
    thread_id, suffix = base, 1
    while thread_id in used:
        suffix += 1
        thread_id = f"{base}-{suffix}"
    used.add(thread_id)
    return thread_id


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent trên một suite theo giao thức thống nhất.

    - Mỗi conversation: nạp `turns` vào một training thread riêng, rồi ngay sau đó hỏi từng câu
      recall trong một thread mới riêng (chưa có message).
    - Chỉ đưa `question` vào agent; `expected_contains` chỉ dùng cho hàm chấm.
    - Token/prompt/compact cộng trên mọi thread (training + recall); memory growth = tổng
      kích thước profile của mọi user trong suite sau trừ trước.
    `config` được giữ theo chữ ký scaffold; state của agent do nơi gọi cô lập.
    """

    users = sorted({conversation["user_id"] for conversation in conversations})
    size_before = {user: agent.memory_file_size(user) for user in users}
    used_threads: set[str] = set()
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for index, conversation in enumerate(conversations, start=1):
        user_id = conversation["user_id"]
        prefix = f"{index:02d}-{conversation['id']}"
        train_thread = _unique_thread(f"{prefix}-train", used_threads)
        for turn in conversation["turns"]:
            agent.reply(user_id, train_thread, turn)
        for q_index, item in enumerate(conversation["recall_questions"], start=1):
            recall_thread = _unique_thread(f"{prefix}-recall-{q_index}", used_threads)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    threads = sorted(used_threads)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread) for thread in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread) for thread in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 3) if quality_scores else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(user) - size_before[user] for user in users),
        compactions=sum(agent.compaction_count(thread) for thread in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    header = "| " + " | ".join(COLUMNS) + " |"
    divider = "|" + "|".join(["---"] + ["---:"] * (len(COLUMNS) - 1)) + "|"
    lines = [header, divider]
    for row in rows:
        cells = (
            row.agent_name,
            f"{row.agent_tokens_only:,}",
            f"{row.prompt_tokens_processed:,}",
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f} / 5",
            f"{row.memory_growth_bytes:,}",
            f"{row.compactions:,}",
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_suite(name: str, dataset: Path, base_config) -> tuple[str, list[BenchmarkRow]]:
    """Mỗi agent của mỗi suite nhận một thư mục state tạm mới; thư mục tự xoá khi xong."""

    conversations = load_conversations(dataset)
    rows: list[BenchmarkRow] = []
    for agent_name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix=f"day18-{name.lower().replace(' ', '-')}-") as tmp:
            suite_config = replace(base_config, state_dir=Path(tmp) / "state")
            agent = agent_cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(agent_name, agent, conversations, suite_config))
    turns = sum(len(conversation["turns"]) for conversation in conversations)
    questions = sum(len(conversation["recall_questions"]) for conversation in conversations)
    title = (
        f"## {name} benchmark — {dataset.name}: {len(conversations)} conversations, "
        f"{turns} turns, {questions} recall questions"
    )
    return title, rows


def main() -> None:
    """Chạy hai suite (Standard, Long-Context Stress) cho Baseline và Advanced, in hai bảng."""

    config = load_config(Path(__file__).resolve().parents[2])
    data_dir = config.base_dir / "lab" / "raw-data"
    print(
        f"Offline benchmark · compact_threshold_tokens={config.compact_threshold_tokens} · "
        f"compact_keep_messages={config.compact_keep_messages} · estimator=ceil(chars/4)"
    )
    for name, filename in (("Standard", "conversations.json"), ("Long-Context Stress", "advanced_long_context.json")):
        title, rows = run_suite(name, data_dir / filename, config)
        print()
        print(title)
        print()
        print(format_rows(rows))


if __name__ == "__main__":
    main()
