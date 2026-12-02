from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

import benchmark
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates

TEST_THRESHOLD_TOKENS = 80
TEST_KEEP_MESSAGES = 2


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập: state trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    return replace(
        load_config(tmp_path),
        state_dir=tmp_path / "state",
        compact_threshold_tokens=TEST_THRESHOLD_TOKENS,
        compact_keep_messages=TEST_KEEP_MESSAGES,
        live_mode=False,
    )


def ask(agent, user_id: str, thread_id: str, message: str) -> str:
    result = agent.reply(user_id, thread_id, message)
    assert isinstance(result, dict) and isinstance(result["response"], str)
    return norm(result["response"])


# ---------------------------------------------------------------------------
# 4 test cốt lõi (CP5)
# ---------------------------------------------------------------------------


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("minh") == "" and store.file_size("minh") == 0

    path = store.write_text("minh", "# User.md\n\n- Nơi ở hiện tại: Cần Thơ\n")
    assert path == store.path_for("minh") and path.name == "User.md"
    assert path.resolve().is_relative_to((tmp_path / "profiles").resolve())

    assert store.edit_text("minh", "Cần Thơ", "Đà Lạt") is True
    assert store.edit_text("minh", "Vũng Tàu", "x") is False
    assert store.edit_text("minh", "", "x") is False
    assert store.facts("minh") == {"location": "Đà Lạt"}

    # upsert_fact sửa đúng dòng (correction) và thêm dòng mới mà không xoá nội dung cũ
    assert store.upsert_fact("minh", "location", "Hải Phòng") is True
    assert store.upsert_fact("minh", "profession", "data scientist") is True
    assert store.upsert_fact("minh", "profession", "data scientist") is False
    content = store.read_text("minh")
    assert "Đà Lạt" not in content and "- Nơi ở hiện tại: Hải Phòng" in content
    assert content.count("- Nghề nghiệp hiện tại:") == 1
    assert store.file_size("minh") == len(content.encode("utf-8"))

    # tách user, đọc lại từ instance mới, chặn path traversal, phân biệt hoa/thường
    store.write_text("other", "riêng")
    assert UserProfileStore(tmp_path / "profiles").read_text("minh") == content
    root = (tmp_path / "profiles").resolve()
    odd_ids = ["Minh", "minh", "../escape", "..", "a/b", "C:\\x", "a@x.com", "Ánh Dương", "con"]
    paths = [store.path_for(user) for user in odd_ids]
    assert all(p.resolve().is_relative_to(root) and p.parent.parent == root for p in paths)
    assert len(set(paths)) == len(odd_ids)  # không hai ID khác nhau nào dùng chung file
    hashed = store.path_for("A").parent.name  # ID dạng hash không trùng được với ID đơn giản
    assert store.path_for(hashed.replace("~", "-")) != store.path_for("A")
    with pytest.raises(ValueError):
        store.path_for("")


def test_compact_trigger(tmp_path: Path) -> None:
    first = "Mình tên là Bảo Châu. Mình làm data scientist."
    manager = CompactMemoryManager(threshold_tokens=TEST_THRESHOLD_TOKENS, keep_messages=TEST_KEEP_MESSAGES)
    manager.append("t", "user", first)
    assert manager.compaction_count("t") == 0  # dưới ngưỡng: chưa nén

    long_messages = [f"Nhật ký vận hành pipeline số {i}. " + "Chi tiết dài về hệ thống. " * 15 for i in range(8)]
    for text in long_messages:
        manager.append("t", "user", text)
    replaced_tokens = estimate_tokens(first) + sum(estimate_tokens(text) for text in long_messages[:-2])

    ctx = manager.context("t")
    assert ctx["compactions"] == manager.compaction_count("t") >= 2
    assert ctx["messages"] == [{"role": "user", "content": text} for text in long_messages[-2:]]
    summary = norm(ctx["summary"])
    assert "bảo châu" in summary and "data scientist" in summary  # fact cũ sống sót qua nhiều lần nén
    assert estimate_tokens(ctx["summary"]) < replaced_tokens  # summary thật sự ngắn hơn phần bị thay
    assert manager.context("other") == {"messages": [], "summary": "", "compactions": 0}

    # context() trả bản sao: sửa kết quả không làm hỏng state
    ctx["messages"].clear()
    assert len(manager.context("t")["messages"]) == TEST_KEEP_MESSAGES


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    lessons = [
        "Mình tên là Hoàng Mai. Mình đang sống ở Cần Thơ và làm data scientist.",
        "Mình không còn ở Cần Thơ nữa, giờ mình chuyển sang sống ở Đà Lạt.",
        "Singapore chỉ là nơi đi công tác, mình không sống ở đó.",
        "Product manager chỉ là câu đùa, nghề của mình vẫn là data scientist.",
        "Mình có còn ở Cần Thơ không?",
    ]
    for text in lessons:
        advanced.reply("mai", "learn", text)
        baseline.reply("mai", "learn", text)

    restarted = AdvancedAgent(config, force_offline=True)
    question = "Mình tên gì, đang sống ở đâu và làm nghề gì?"
    answer = ask(restarted, "mai", "fresh", question)
    assert "hoàng mai" in answer and "đà lạt" in answer and "data scientist" in answer
    for stale in ("cần thơ", "singapore", "product manager"):
        assert stale not in answer

    # Baseline: nhớ trong thread cũ, quên ở thread mới, không có memory file
    assert "hoàng mai" in ask(baseline, "mai", "learn", "Mình tên gì?")
    assert "hoàng mai" not in ask(baseline, "mai", "fresh", question)
    assert baseline.memory_file_size("mai") == 0

    # user khác không thấy hồ sơ của "mai"
    other = ask(restarted, "khoa", "fresh", question)
    assert "hoàng mai" not in other and "đà lạt" not in other


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("reader", "long", "Mình tên là Thu Hà.")
    baseline.reply("reader", "long", "Mình tên là Thu Hà.")
    for idx in range(30):
        text = f"Bản tin hạ tầng số {idx}: " + "độ trễ, chi phí và độ tin cậy của cụm GPU. " * 12
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 3
    assert advanced.token_usage("long") > 0 and baseline.token_usage("long") > 0
    # Nén không làm mất fact: hỏi ngay trong thread dài vẫn trả đúng
    assert "thu hà" in ask(advanced, "reader", "long", "Mình tên gì?")


# ---------------------------------------------------------------------------
# Ca bổ sung ngoài dataset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "Nhắc lại style trả lời mình thích và đồ uống yêu thích của mình.",
        "Tóm tắt ngắn về mình: tên và nghề nghiệp.",
        "Mình đang ở Vũng Tàu à?",
        "Bạn có nhớ mình làm nghề gì không",
    ],
)
def test_recall_requests_are_not_stored_as_facts(message: str) -> None:
    # Lỗi đã tìm được: yêu cầu recall dạng mệnh lệnh (không có '?') từng bị ghi vào style.
    assert extract_profile_updates(message) == {}


@pytest.mark.parametrize(
    "message",
    [
        "Mình ăn tối ở Sài Gòn.",
        "Mình từng sống ở Huế.",
        "Mình gặp bạn ở Tokyo.",
        "Hội An chỉ là nơi mình đi nghỉ dưỡng, mình không ở đó.",
    ],
)
def test_location_noise_does_not_override_residence(message: str) -> None:
    assert "location" not in extract_profile_updates(message)


@pytest.mark.parametrize(
    "message,field,value",
    [
        ("Mình đang học thêm về AI.", "interests", "AI"),  # "AI" ở cuối câu không phải từ hỏi "ai"
        ("Mình là giáo viên.", "profession", "giáo viên"),
        ("Mình làm kỹ sư phần mềm ở Hà Nội.", "profession", "kỹ sư phần mềm"),
        ("Mình thích cà phê hơn trà, thích Rust.", "interests", "cà phê; Rust"),
    ],
)
def test_rephrased_facts_outside_dataset(message: str, field: str, value: str) -> None:
    assert extract_profile_updates(message)[field] == value


def test_user_restating_facts_is_still_stored() -> None:
    facts = extract_profile_updates(
        "Nhắc lại lần cuối cho chắc: tên Quốc Bảo, nghề QA engineer, nơi ở hiện tại là Hạ Long."
    )
    assert facts["name"] == "Quốc Bảo" and facts["profession"] == "QA engineer" and facts["location"] == "Hạ Long"


def test_benchmark_scoring_and_state_isolation(tmp_path: Path) -> None:
    assert benchmark.recall_points("Đà Lạt, data scientist", ["đà lạt", "Data Scientist"]) == 1
    assert benchmark.recall_points("Đà Lạt", ["đà lạt", "data scientist"]) == 0.5
    assert benchmark.heuristic_quality("", ["x"]) == 0
    assert benchmark.heuristic_quality("- Nơi ở: Đà Lạt", ["Đà Lạt"]) == 5
    assert benchmark.heuristic_quality("chưa có thông tin", ["Đà Lạt"]) == 1

    conversations = [
        {
            "id": "c1",
            "user_id": "u1",
            "turns": ["Mình tên là Lan Chi. Mình ở Vinh."],
            "recall_questions": [{"question": "Mình tên gì và ở đâu?", "expected_contains": ["Lan Chi", "Vinh"]}],
        },
    ]
    rows = []
    for run in range(2):  # hai lần chạy với state sạch phải cho cùng kết quả
        config = replace(make_config(tmp_path), state_dir=tmp_path / f"run{run}")
        agent = AdvancedAgent(config, force_offline=True)
        rows.append(benchmark.run_agent_benchmark("Advanced", agent, conversations, config))
    assert rows[0] == rows[1]
    assert rows[0].recall_score == 1 and rows[0].memory_growth_bytes > 0
