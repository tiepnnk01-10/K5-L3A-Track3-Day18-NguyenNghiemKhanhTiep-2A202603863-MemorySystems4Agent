"""Test cho bonus B1 (confidence threshold) và B2 (memory decay) — dữ liệu ngoài dataset."""
from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import (
    CONFIDENCE_HEDGED,
    SECONDS_PER_DAY,
    MemoryDecayPolicy,
    UserProfileStore,
    extract_profile_candidates,
    extract_profile_updates,
)

EPOCH = 1_767_225_600.0


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_agent(tmp_path: Path, threshold: float = 0.7) -> AdvancedAgent:
    config = replace(load_config(tmp_path), state_dir=tmp_path / "state", confidence_threshold=threshold)
    return AdvancedAgent(config, force_offline=True)


def at_day(agent: AdvancedAgent, day: float) -> None:
    agent.clock = lambda: EPOCH + day * SECONDS_PER_DAY


# ---------------------------------------------------------------------------
# B1 — confidence threshold
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message,field",
    [
        ("Có lẽ năm sau mình sẽ chuyển ra Hà Nội.", "location"),
        ("Hình như mình sẽ chuyển sang làm product manager.", "profession"),
        ("Nghe nói Đà Nẵng đáng sống, có thể mình sẽ chuyển tới đó.", "location"),
        ("Biết đâu sau này mình nuôi thêm chó.", "pet"),
    ],
)
def test_hedged_statements_are_low_confidence(message: str, field: str) -> None:
    candidates = [c for c in extract_profile_candidates(message) if c.field == field]
    assert candidates and all(c.confidence == CONFIDENCE_HEDGED for c in candidates)
    assert field not in extract_profile_updates(message, 0.7)  # sau ngưỡng: bị chặn
    assert field in extract_profile_updates(message, 0.0)  # trước ngưỡng: lọt vào hồ sơ


def test_threshold_changes_what_advanced_remembers(tmp_path: Path) -> None:
    turns = [
        "Mình tên là Thảo Vy. Mình đang sống ở Huế và làm data analyst.",
        "Có lẽ năm sau mình sẽ chuyển ra Hà Nội.",
        "Mình đã chuyển sang sống ở Đà Lạt.",  # correction chắc chắn: phải được ghi
    ]
    strict, loose = make_agent(tmp_path / "strict", 0.7), make_agent(tmp_path / "loose", 0.0)
    for turn in turns[:2]:
        strict.reply("vy", "learn", turn)
        loose.reply("vy", "learn", turn)
    assert strict.profile_store.facts("vy")["location"] == "Huế"
    assert loose.profile_store.facts("vy")["location"] == "Hà Nội"  # dự định bị ghi như sự thật

    strict.reply("vy", "learn", turns[2])
    answer = norm(strict.reply("vy", "fresh", "Hiện tại mình ở đâu?")["response"])
    assert "đà lạt" in answer and "hà nội" not in answer and "huế" not in answer


def test_over_strict_threshold_loses_true_facts(tmp_path: Path) -> None:
    agent = make_agent(tmp_path, 0.9)
    agent.reply("nam", "learn", "Mình ở Vinh. Mình làm QA engineer.")
    assert agent.profile_store.facts("nam") == {}  # 0.75 / 0.85 < 0.9: fact đúng cũng bị bỏ


# ---------------------------------------------------------------------------
# B2 — memory decay
# ---------------------------------------------------------------------------


def _run_timeline(agent: AdvancedAgent, policy: MemoryDecayPolicy | None) -> str:
    agent.decay_policy = policy
    at_day(agent, 0)
    agent.reply("an", "d0", "Mình tên là Bình An. Mình đang sống ở Cần Thơ. Mình thích Rust, Go và Python.")
    for day in (30, 60, 90):
        at_day(agent, day)
        agent.reply("an", f"d{day}", "Dạo này mình vẫn thích Python.")
    at_day(agent, 120)
    return norm(agent.reply("an", "d120", "Mình tên gì, ở đâu và quan tâm gì?")["response"])


def test_decay_forgets_stale_preferences_but_keeps_core_facts(tmp_path: Path) -> None:
    answer = _run_timeline(make_agent(tmp_path), MemoryDecayPolicy(half_life_days=30, min_score=0.3))
    assert "python" in answer
    assert "rust" not in answer and "go;" not in answer and "; go" not in answer
    assert "bình an" in answer and "cần thơ" in answer  # field cốt lõi không decay


def test_no_decay_keeps_everything(tmp_path: Path) -> None:
    answer = _run_timeline(make_agent(tmp_path), None)
    assert "rust" in answer and "python" in answer
    assert not list((tmp_path / "state").rglob("User.meta.json"))  # tắt decay: không tạo metadata


def test_aggressive_decay_can_forget_still_true_fact(tmp_path: Path) -> None:
    # Rủi ro: half-life quá ngắn quên cả Python dù user vẫn thích.
    answer = _run_timeline(make_agent(tmp_path), MemoryDecayPolicy(half_life_days=7, min_score=0.3))
    assert "python" not in answer
    assert "bình an" in answer and "cần thơ" in answer


def test_decay_score_and_handwritten_items(tmp_path: Path) -> None:
    policy = MemoryDecayPolicy(half_life_days=10, min_score=0.3)
    assert policy.score(1, 0) == 1 and policy.score(1, 10) == 0.5 and policy.score(4, 20) == 1
    store = UserProfileStore(tmp_path / "profiles")
    store.write_text("u", "# User.md\n\n- Mối quan tâm kỹ thuật: Haskell\n")
    assert store.apply_decay("u", policy, EPOCH + 1000 * SECONDS_PER_DAY) == []  # không metadata: giữ
    assert store.meta_path_for("u").parent == store.path_for("u").parent
