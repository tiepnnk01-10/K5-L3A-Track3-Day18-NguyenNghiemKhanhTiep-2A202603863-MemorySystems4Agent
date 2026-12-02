from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    MemoryDecayPolicy,
    UserProfileStore,
    compose_answer,
    estimate_tokens,
    extract_profile_updates,
    requested_fields,
)
from model_provider import build_chat_model

ADVANCED_ACK = "Mình đã ghi nhận."
ADVANCED_SOURCE = "Theo hồ sơ User.md của bạn"
ADVANCED_UNKNOWN = "chưa có trong hồ sơ"


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


def _memory_key(user_id: str, thread_id: str) -> str:
    return f"{user_id}\x1f{thread_id}"


class AdvancedAgent:
    """Agent B: ba lớp memory.

    1. within-session: recent messages của thread (trong `CompactMemoryManager`)
    2. persistent `User.md`: fact ổn định, ghi đĩa, đọc lại được sau khi tạo instance mới
    3. compact memory: nén lịch sử cũ thành summary có giới hạn khi thread dài
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # thread_id công khai -> các khoá memory nội bộ (user + thread) để không trộn lịch sử user.
        self._thread_keys: dict[str, list[str]] = {}
        # Bonus B2: decay tắt mặc định (benchmark core không đổi); bật bằng cách gán policy.
        # `clock` trả epoch seconds, có thể thay bằng đồng hồ giả để thí nghiệm xác định.
        self.decay_policy: MemoryDecayPolicy | None = None
        self.clock: Callable[[], float] = time.time

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả `{"response", "prompt_tokens", "mode"}`. Live mode không triển khai nên luôn offline."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, []))

    def _key(self, user_id: str, thread_id: str) -> str:
        key = _memory_key(user_id, thread_id)
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return key

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """extract -> ghi User.md -> append user -> đo prompt -> trả lời -> append assistant -> counter."""

        updates = extract_profile_updates(message, self.config.confidence_threshold)
        changed = self.profile_store.apply_updates(user_id, updates)
        if self.decay_policy is not None:
            now = self.clock()
            self.profile_store.record_mentions(user_id, updates, now, self.decay_policy.decayable_fields)
            self.profile_store.apply_decay(user_id, self.decay_policy, now)
        key = self._key(user_id, thread_id)
        self.compact_memory.append(key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message, changed)
        self.compact_memory.append(key, "assistant", response)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline-advanced"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Context của một lượt = User.md + summary + recent messages (đã gồm message hiện tại)."""

        context = self.compact_memory.context(_memory_key(user_id, thread_id))
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(context["summary"])
            + sum(estimate_tokens(item["content"]) for item in context["messages"])
        )

    def _offline_response(
        self, user_id: str, thread_id: str, message: str, changed: list[str] | None = None
    ) -> str:
        """Trả lời recall chỉ từ User.md (giá trị hiện hành, không liệt kê fact cũ)."""

        fields = requested_fields(message)
        if fields:
            facts = self.profile_store.facts(user_id)
            return compose_answer(facts, fields, ADVANCED_SOURCE, ADVANCED_UNKNOWN, message)
        if changed:
            labels = ", ".join(PROFILE_FIELDS[key] for key in changed)
            return f"{ADVANCED_ACK} Đã cập nhật hồ sơ: {labels}."
        return ADVANCED_ACK

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không triển khai trong bài nộp này (chỉ làm core offline).

        Thiết kế dự kiến: `build_chat_model(self.config.model)`, `InMemorySaver`, tool đọc/ghi
        User.md và summarization middleware cho thread dài.
        """

        raise NotImplementedError("Live mode (bonus B3) is not implemented; core runs offline.")
