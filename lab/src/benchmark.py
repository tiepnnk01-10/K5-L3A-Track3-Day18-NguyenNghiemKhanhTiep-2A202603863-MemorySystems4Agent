from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import SECONDS_PER_DAY, MemoryDecayPolicy, estimate_tokens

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


# ---------------------------------------------------------------------------
# Bonus: thí nghiệm đối chứng B1 (confidence threshold) và B2 (memory decay)
# Dữ liệu tự viết, ngoài dataset; `expected`/`forbidden` chỉ dùng để chấm.
# ---------------------------------------------------------------------------

CONFIDENCE_CASES: list[dict[str, Any]] = [
    {
        "user_id": "vy",
        "turns": [
            "Mình tên là Thảo Vy. Mình đang sống ở Huế và làm data analyst.",
            "Có lẽ năm sau mình sẽ chuyển ra Hà Nội.",
            "Hình như mình sẽ chuyển sang làm product manager.",
        ],
        "question": "Hiện tại mình ở đâu và làm nghề gì?",
        "expected": ["Huế", "data analyst"],
        "forbidden": ["Hà Nội", "product manager"],
    },
    {
        "user_id": "nam",
        "turns": ["Mình tên là Hải Nam. Mình ở Vinh.", "Mình làm QA engineer.", "Mình đã chuyển sang sống ở Đà Lạt."],
        "question": "Mình tên gì, ở đâu và làm nghề gì?",
        "expected": ["Hải Nam", "Đà Lạt", "QA engineer"],
        "forbidden": ["Vinh"],
    },
    {
        "user_id": "linh",
        "turns": [
            "Mình tên là Khánh Linh. Mình nuôi một con mèo tên Mun.",
            "Nghe nói Đà Nẵng đáng sống, có thể mình sẽ chuyển tới đó.",
            "Biết đâu sau này mình nuôi thêm chó.",
        ],
        "question": "Mình nuôi con gì và đang ở đâu?",
        "expected": ["mèo"],
        "forbidden": ["Đà Nẵng", "chó"],
    },
]
CONFIDENCE_THRESHOLDS = (0.0, 0.7, 0.9)

DECAY_USER = "binhan"
DECAY_TIMELINE: list[tuple[int, str]] = [
    (0, "Mình tên là Bình An. Mình đang sống ở Cần Thơ. Mình thích Rust, Go và Python."),
    (30, "Dạo này mình vẫn thích Python."),
    (60, "Dạo này mình vẫn thích Python."),
    (90, "Dạo này mình vẫn thích Python."),
]
DECAY_QUESTION_DAY = 120
DECAY_QUESTION = "Mình tên gì, ở đâu và quan tâm gì?"
DECAY_STILL_TRUE = ["Python"]
DECAY_STALE = ["Rust", "Go"]
DECAY_PROTECTED = ["Bình An", "Cần Thơ"]
DECAY_POLICIES: tuple[tuple[str, Any], ...] = (
    ("Không decay", None),
    ("Decay half-life 30 ngày", MemoryDecayPolicy(half_life_days=30.0, min_score=0.3)),
    ("Decay half-life 7 ngày (quá gắt)", MemoryDecayPolicy(half_life_days=7.0, min_score=0.3)),
)
DECAY_EPOCH = 1_767_225_600.0  # 2026-01-01T00:00:00Z, cố định để kết quả lặp lại


def _contains_any(answer: str, needles: list[str]) -> bool:
    return any(_norm(needle) in _norm(answer) for needle in needles)


def run_confidence_experiment(base_config) -> str:
    lines = [
        "| Confidence threshold | Recall | Answers with wrong/unconfirmed fact | Facts written to User.md |",
        "|---:|---:|---:|---:|",
    ]
    for threshold in CONFIDENCE_THRESHOLDS:
        with tempfile.TemporaryDirectory(prefix="day18-bonus-b1-") as tmp:
            config = replace(base_config, state_dir=Path(tmp) / "state", confidence_threshold=threshold)
            agent = AdvancedAgent(config, force_offline=True)
            recalls, contaminated, facts = [], 0, 0
            for case in CONFIDENCE_CASES:
                for turn in case["turns"]:
                    agent.reply(case["user_id"], f"{case['user_id']}-learn", turn)
                answer = agent.reply(case["user_id"], f"{case['user_id']}-ask", case["question"])["response"]
                recalls.append(recall_points(answer, case["expected"]))
                contaminated += _contains_any(answer, case["forbidden"])
                facts += len(agent.profile_store.facts(case["user_id"]))
            lines.append(
                f"| {threshold:.1f} | {sum(recalls) / len(recalls):.3f} | {contaminated}/{len(CONFIDENCE_CASES)} | {facts} |"
            )
    return "\n".join(lines)


def run_decay_experiment(base_config) -> str:
    lines = [
        "| Policy | Mối quan tâm còn trong User.md (ngày 120) | Stale bị quên | Fact còn đúng giữ | "
        "Tên + nơi ở giữ | User.md (bytes) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, policy in DECAY_POLICIES:
        with tempfile.TemporaryDirectory(prefix="day18-bonus-b2-") as tmp:
            agent = AdvancedAgent(replace(base_config, state_dir=Path(tmp) / "state"), force_offline=True)
            agent.decay_policy = policy
            for day, message in DECAY_TIMELINE:
                agent.clock = lambda day=day: DECAY_EPOCH + day * SECONDS_PER_DAY
                agent.reply(DECAY_USER, f"day-{day}", message)
            agent.clock = lambda: DECAY_EPOCH + DECAY_QUESTION_DAY * SECONDS_PER_DAY
            answer = agent.reply(DECAY_USER, "day-120", DECAY_QUESTION)["response"]
            interests = agent.profile_store.facts(DECAY_USER).get("interests", "(trống)")
            stale_gone = sum(not _contains_any(answer, [item]) for item in DECAY_STALE)
            lines.append(
                f"| {label} | {interests} | {stale_gone}/{len(DECAY_STALE)} | "
                f"{'có' if _contains_any(answer, DECAY_STILL_TRUE) else 'KHÔNG'} | "
                f"{'có' if all(_contains_any(answer, [x]) for x in DECAY_PROTECTED) else 'KHÔNG'} | "
                f"{agent.memory_file_size(DECAY_USER)} |"
            )
    return "\n".join(lines)


def run_bonus(base_config) -> None:
    print("Bonus experiments (offline, deterministic)")
    print()
    print("## B1 — Confidence threshold (3 hội thoại ngoài dataset, có câu rào đón/tin đồn)")
    print()
    print(run_confidence_experiment(base_config))
    print()
    print(f"## B2 — Memory decay (đồng hồ giả, hỏi ở ngày {DECAY_QUESTION_DAY})")
    print()
    print(run_decay_experiment(base_config))


def main() -> None:
    """Chạy hai suite (Standard, Long-Context Stress) cho Baseline và Advanced, in hai bảng.

    `--bonus`: chạy thí nghiệm đối chứng B1/B2 thay cho benchmark chính.
    """

    config = load_config(Path(__file__).resolve().parents[2])
    if "--bonus" in sys.argv[1:]:
        run_bonus(config)
        return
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
