from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import compose_answer, estimate_tokens, extract_profile_updates, merge_updates, requested_fields
from model_provider import build_chat_model

BASELINE_ACK = "Mình đã ghi nhận trong cuộc trò chuyện này."
BASELINE_SOURCE = "Trong thread hiện tại"
BASELINE_UNKNOWN = "chưa có thông tin trong thread này"


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _session_key(user_id: str, thread_id: str) -> str:
    return f"{user_id}\x1f{thread_id}"


class BaselineAgent:
    """Agent A: chỉ có within-session memory (lịch sử đầy đủ của từng thread trên RAM).

    - Không có `User.md`, không có compact: mỗi lượt xử lý lại toàn bộ lịch sử của thread.
    - Lịch sử tách theo (user_id, thread_id); thread mới bắt đầu trống nên quên fact cũ.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._thread_sessions: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả `{"response", "prompt_tokens", "mode"}`. Live mode không triển khai nên luôn offline."""

        session = self._session(user_id, thread_id)
        return self._reply_offline(session, message)

    def token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[key].token_usage for key in self._thread_sessions.get(thread_id, []))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[key].prompt_tokens_processed for key in self._thread_sessions.get(thread_id, []))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _session(self, user_id: str, thread_id: str) -> str:
        key = _session_key(user_id, thread_id)
        if key not in self.sessions:
            self.sessions[key] = SessionState()
            self._thread_sessions.setdefault(thread_id, []).append(key)
        return key

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """`thread_id` ở đây là khoá session nội bộ (user + thread).

        Thêm message vào session, đo prompt = toàn bộ lịch sử + message hiện tại (mỗi thứ một
        lần), trả lời từ fact trích được trong chính thread này, rồi cộng token user + assistant.
        """

        session = self.sessions.setdefault(thread_id, SessionState())
        history = [*session.messages, {"role": "user", "content": message}]
        prompt_tokens = sum(estimate_tokens(item["content"]) for item in history)
        response = self._offline_response(history, message)
        session.messages = [*history, {"role": "assistant", "content": response}]
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline-baseline"}

    @staticmethod
    def _offline_response(history: list[dict[str, str]], message: str) -> str:
        fields = requested_fields(message)
        if not fields:
            return BASELINE_ACK
        facts: dict[str, str] = {}
        for item in history:
            if item["role"] == "user":
                facts = merge_updates(facts, extract_profile_updates(item["content"]))
        return compose_answer(facts, fields, BASELINE_SOURCE, BASELINE_UNKNOWN, message)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không triển khai trong bài nộp này (chỉ làm core offline).

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError("Live mode (bonus B3) is not implemented; core runs offline.")
