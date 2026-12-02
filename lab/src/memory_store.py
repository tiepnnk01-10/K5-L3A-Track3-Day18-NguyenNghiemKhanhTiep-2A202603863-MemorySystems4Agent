from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# ---------------------------------------------------------------------------
# Hằng số dùng chung
# ---------------------------------------------------------------------------

CHARS_PER_TOKEN = 4
PROFILE_FILENAME = "User.md"
PROFILE_HEADER = "# User.md"
# Field nhiều giá trị: gộp (không thay thế) và chỉ giữ N giá trị nhắc gần nhất.
MULTI_VALUE_FIELDS = frozenset({"interests", "response_style"})
MAX_MULTI_VALUES = 6
LIST_SEPARATOR = "; "
MAX_LIST_ITEM_WORDS = {"interests": 4, "response_style": 8}

# Bonus B1: độ tin cậy heuristic của fact trích được.
CONFIDENCE_EXPLICIT = 0.95  # "mình tên là X"
CONFIDENCE_STRONG = 0.9  # "mình đang sống ở X", "đồ uống yêu thích là X"
CONFIDENCE_PATTERN = 0.85  # chức danh nghề nghiệp
CONFIDENCE_PREFERENCE = 0.8  # sở thích, style
CONFIDENCE_WEAK_CUE = 0.75  # "mình ở X" / "làm việc ở X" (không có động từ cư trú rõ)
CONFIDENCE_HEDGED = 0.4  # "có lẽ / sẽ / nghe nói / hình như ..."
DEFAULT_MIN_CONFIDENCE = 0.7  # khớp DEFAULT_CONFIDENCE_THRESHOLD trong config.py

SUMMARY_ROLE = "summary"
SUMMARY_FACT_PREFIX = "[fact] "
SUMMARY_NOTE_PREFIX = "[note] "
SUMMARY_SNIPPET_CHARS = 90

_LABEL_TO_FIELD = {label: key for key, label in PROFILE_FIELDS.items()}
_FACT_LINE = re.compile(r"^- (?P<label>[^:\n]+): (?P<value>.+?)\s*$")
_SAFE_USER_ID = re.compile(r"^[a-z0-9](?:[a-z0-9_.-]{0,62}[a-z0-9_-])?$")
_WINDOWS_RESERVED = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def _fold(text: str) -> str:
    return _nfc(text).casefold()


def estimate_tokens(text: str) -> int:
    """Ước lượng token xác định: ceil(số ký tự NFC sau khi strip / 4); chuỗi rỗng = 0.

    Dùng chung cho cả hai agent, compact memory và benchmark để mọi cột cùng một thước đo.
    Đây không phải tokenizer thật của provider nào.
    """

    stripped = _nfc(text).strip()
    if not stripped:
        return 0
    return math.ceil(len(stripped) / CHARS_PER_TOKEN)


# ---------------------------------------------------------------------------
# Persistent profile: User.md
# ---------------------------------------------------------------------------


def parse_profile_facts(content: str) -> dict[str, str]:
    """Đọc các dòng `- <Nhãn>: <giá trị>` có nhãn thuộc PROFILE_FIELDS; dòng khác bỏ qua."""

    facts: dict[str, str] = {}
    for line in _nfc(content).splitlines():
        match = _FACT_LINE.match(line)
        if not match:
            continue
        key = _LABEL_TO_FIELD.get(match.group("label").strip())
        if key:
            facts[key] = match.group("value").strip()
    return facts


def split_list_value(value: str | None) -> list[str]:
    return [item.strip() for item in (value or "").split(";") if item.strip()]


def merge_fact_value(field_name: str, old: str | None, new: str) -> str:
    """Field đơn: giá trị mới thay giá trị cũ (correction). Field nhiều giá trị: gộp, bỏ trùng,
    giá trị được nhắc lại chuyển xuống cuối, chỉ giữ MAX_MULTI_VALUES giá trị gần nhất."""

    if field_name not in MULTI_VALUE_FIELDS:
        return new.strip()
    items = split_list_value(old) + split_list_value(new)
    seen: set[str] = set()
    newest_first: list[str] = []
    for item in reversed(items):
        key = _fold(item)
        if key not in seen:
            seen.add(key)
            newest_first.append(item)
    kept = list(reversed(newest_first))[-MAX_MULTI_VALUES:]
    return LIST_SEPARATOR.join(kept)


SECONDS_PER_DAY = 86_400
META_FILENAME = "User.meta.json"


@dataclass(frozen=True)
class MemoryDecayPolicy:
    """Bonus B2: quên dần các mục preference không còn được nhắc lại.

    score(mục) = mentions × 0.5 ** (tuổi_ngày / half_life_days), tuổi tính từ lần nhắc cuối.
    Mục có score < min_score bị xoá khỏi User.md. Chỉ áp dụng cho `decayable_fields`
    (mặc định interests, response_style); tên/nơi ở/nghề... không bao giờ decay vì chúng chỉ
    nên đổi bằng correction tường minh, không phải vì người dùng im lặng.
    """

    half_life_days: float = 30.0
    min_score: float = 0.3
    decayable_fields: frozenset[str] = MULTI_VALUE_FIELDS

    def score(self, mentions: int, age_days: float) -> float:
        return mentions * 0.5 ** (max(0.0, age_days) / self.half_life_days)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: mỗi user một file `<root>/<user>/User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Ánh xạ user ID -> `<root>/<folder>/User.md`, luôn nằm trong root.

        - ID "đơn giản" (chữ thường/số/`_.-`, không `..`, không tên thiết bị Windows) dùng nguyên.
        - ID khác (chữ hoa, Unicode, `/`, `\\`, `:`, `..`, khoảng trắng...) được chuẩn hóa thành
          slug + `~` + hash SHA-256 của ID gốc. `~` không có trong ID đơn giản nên hai nhóm không
          thể trùng folder; hash giữ `User` khác `user` trên hệ thống file không phân biệt hoa/thường.
        - ID rỗng hoặc không phải chuỗi -> ValueError.
        """

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError(f"Invalid user id: {user_id!r}")
        if _SAFE_USER_ID.fullmatch(user_id) and ".." not in user_id and user_id not in _WINDOWS_RESERVED:
            folder = user_id
        else:
            slug = re.sub(r"[^a-z0-9_-]+", "_", unicodedata.normalize("NFKD", user_id).lower()).strip("_")[:40]
            digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]
            folder = f"{slug or 'user'}~{digest}"
        root = Path(self.root_dir).resolve()
        path = (root / folder / PROFILE_FILENAME).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"User path escapes profile root: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Ghi nguyên byte UTF-8 (không đổi xuống dòng) qua file tạm rồi thay thế nguyên tử."""

        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(content.encode("utf-8"))
        os.replace(tmp, path)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # ---- helper có cấu trúc -------------------------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile_facts(self.read_text(user_id))

    def upsert_fact(self, user_id: str, field_name: str, value: str) -> bool:
        """Cập nhật một dòng fact bằng `edit_text`; chưa có thì thêm dòng mới.

        Giữ nguyên mọi nội dung khác trong User.md (ghi chú tay, header...). Trả True nếu đổi.
        """

        if field_name not in PROFILE_FIELDS or not value.strip():
            return False
        label = PROFILE_FIELDS[field_name]
        content = self.read_text(user_id)
        current = parse_profile_facts(content).get(field_name)
        new_value = merge_fact_value(field_name, current, value)
        if current == new_value:
            return False
        if current is not None:
            return self.edit_text(user_id, f"- {label}: {current}", f"- {label}: {new_value}")
        base = content if content.strip() else f"{PROFILE_HEADER}\n\n"
        if not base.endswith("\n"):
            base += "\n"
        self.write_text(user_id, f"{base}- {label}: {new_value}\n")
        return True

    def apply_updates(self, user_id: str, updates: dict[str, str]) -> list[str]:
        """Ghi một lô fact; trả về danh sách field thực sự thay đổi (theo thứ tự PROFILE_FIELDS)."""

        return [key for key in PROFILE_FIELDS if key in updates and self.upsert_fact(user_id, key, updates[key])]

    def set_fact(self, user_id: str, field_name: str, value: str | None) -> bool:
        """Đặt đúng giá trị (không gộp); `None`/rỗng thì xoá dòng fact. Trả True nếu đổi."""

        content = self.read_text(user_id)
        current = parse_profile_facts(content).get(field_name)
        if current is None:
            return self.upsert_fact(user_id, field_name, value) if value else False
        old_line = f"- {PROFILE_FIELDS[field_name]}: {current}"
        if not value:
            target = old_line + "\n" if old_line + "\n" in content else old_line
            return self.edit_text(user_id, target, "")
        if value == current:
            return False
        return self.edit_text(user_id, old_line, f"- {PROFILE_FIELDS[field_name]}: {value}")

    # ---- metadata cho decay (bonus B2) ---------------------------------------

    def meta_path_for(self, user_id: str) -> Path:
        return self.path_for(user_id).with_name(META_FILENAME)

    def read_meta(self, user_id: str) -> dict[str, dict[str, dict[str, object]]]:
        path = self.meta_path_for(user_id)
        if not path.exists():
            return {}
        data = json.loads(path.read_bytes().decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def _write_meta(self, user_id: str, meta: dict[str, dict[str, dict[str, object]]]) -> None:
        path = self.meta_path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=1).encode("utf-8"))
        os.replace(tmp, path)

    def record_mentions(self, user_id: str, updates: dict[str, str], now: float, fields: frozenset[str]) -> None:
        """Ghi số lần nhắc và thời điểm nhắc cuối cho từng mục của field có thể decay."""

        relevant = {key: value for key, value in updates.items() if key in fields}
        if not relevant:
            return
        meta = {key: dict(items) for key, items in self.read_meta(user_id).items()}
        for key, value in relevant.items():
            items = meta.setdefault(key, {})
            for item in split_list_value(value):
                previous = items.get(_fold(item), {})
                items[_fold(item)] = {"mentions": int(previous.get("mentions", 0)) + 1, "last_seen": now}
        self._write_meta(user_id, meta)

    def apply_decay(self, user_id: str, policy: MemoryDecayPolicy, now: float) -> list[str]:
        """Xoá các mục có score < min_score; mục không có metadata (ghi tay) được giữ. Trả mục bị xoá."""

        meta = self.read_meta(user_id)
        facts = self.facts(user_id)
        forgotten: list[str] = []
        for key in sorted(policy.decayable_fields & facts.keys()):
            kept: list[str] = []
            for item in split_list_value(facts[key]):
                info = meta.get(key, {}).get(_fold(item))
                if info is None:
                    kept.append(item)
                    continue
                age_days = (now - float(info["last_seen"])) / SECONDS_PER_DAY
                if policy.score(int(info["mentions"]), age_days) >= policy.min_score:
                    kept.append(item)
                else:
                    forgotten.append(item)
                    meta[key] = {k: v for k, v in meta[key].items() if k != _fold(item)}
            self.set_fact(user_id, key, LIST_SEPARATOR.join(kept) or None)
        if forgotten:
            self._write_meta(user_id, meta)
        return forgotten


# ---------------------------------------------------------------------------
# Extraction: câu tiếng Việt -> fact ổn định
# ---------------------------------------------------------------------------

_I = re.IGNORECASE
# "ai" (who) chỉ khớp chữ thường để câu kết thúc bằng "AI" (trí tuệ nhân tạo) không bị coi là câu hỏi.
_QUESTION_TAIL = re.compile(r"(?:\bgì|\bđâu|\bnào|\bkhông|\bchưa|\b(?-i:ai)|\bsao|bao nhiêu)\s*[.!…]*$", _I)
_CLAUSE_SPLIT = re.compile(r"\s*[,;:]\s*|\s+(?:nhưng|chứ|mặc dù|dù|tuy)\s+", _I)
# Mệnh đề phủ định / nhiễu: không dùng để cập nhật nơi ở hay nghề.
_NEGATED = re.compile(r"\b(?:không còn|không phải|không sống|không ở|không làm|chẳng còn|đừng)\b", _I)
_NOISE = re.compile(
    r"\b(?:đùa|chỉ là|đi họp|bay ra|công tác|du lịch|trước đó|lúc đầu|trước đây|ví dụ|nếu|giả sử|hay là"
    r"|từng|hồi trước|ngày xưa|ăn|uống|gặp|thăm|ghé|đi chơi|nghỉ dưỡng|quá cảnh)\b",
    _I,
)
_VI_JOB_HEADS = (
    "giáo viên", "giảng viên", "kỹ sư", "bác sĩ", "y tá", "dược sĩ", "luật sư", "kế toán", "kiến trúc sư",
    "lập trình viên", "nhà thiết kế", "nhà nghiên cứu", "nhân viên", "chuyên viên", "quản lý", "sinh viên",
    "nghiên cứu sinh", "nhà báo", "phóng viên", "đầu bếp", "tài xế", "thợ", "nông dân", "doanh nhân",
)
_JOB_VI_TITLE = re.compile(
    r"\b(?:mình|tôi|em)\s+(?:đang\s+|hiện\s+|vẫn\s+)?(?:là|làm)\s+"
    r"(?P<v>(?:" + "|".join(_VI_JOB_HEADS) + r")(?:\s+[^\s,.;!?]+){0,3})",
    _I,
)
_JOB_VI_CUT = re.compile(r"\s+(?:ở|tại|cho|từ|được|nữa|rồi)\b.*$", _I)
_RESIDENCE_CUE = re.compile(r"\b(?:ở|sống|chuyển|dọn|tại)\b", _I)
_STRONG_RESIDENCE = re.compile(
    r"\b(?:sống|đang ở|giờ ở|hiện ở|vẫn ở|chuyển sang|chuyển ra|chuyển vào|chuyển về|chuyển đến|dọn)\b", _I
)
# Rào đón / dự định / tin đồn: fact chưa chắc chắn (bonus B1).
_HEDGE = re.compile(
    r"\b(?:có lẽ|có thể|hình như|chắc là|không chắc|biết đâu|cân nhắc|dự định|định chuyển|tính chuyển"
    r"|sẽ|sắp|nghe nói|maybe)\b",
    _I,
)
_NAME = re.compile(
    r"(?:\b(?:mình|tôi|em)\s+tên\s+(?:là\s+)?"
    r"|\btên\s+(?:của\s+)?(?:mình|tôi|em)\s+(?:vẫn\s+)?là\s+"
    r"|^tên\s+(?:là\s+)?"
    r"|\bgọi\s+(?:mình|tôi|em)\s+là\s+)"
    r"(?P<v>[^\s,.;!?]+(?:\s+[^\s,.;!?]+){0,3})",
    _I,
)
_JOB_TITLE = re.compile(
    r"\b(?P<v>(?:[A-Za-z][A-Za-z0-9+#/-]*\s+){0,2}"
    r"(?:engineer|developer|manager|scientist|analyst|designer|researcher|architect|consultant|tester|intern))\b",
    _I,
)
_JOB_VI = re.compile(r"\b(?:làm nghề|nghề (?:của (?:mình|tôi) )?(?:hiện tại )?(?:vẫn )?là)\s+(?P<v>[^,.;!?]+)", _I)
_JOB_STOPWORDS = {"a", "an", "the", "as", "is", "am", "im", "la", "lam", "sang"}
_OWNER = r"(?: của (?:mình|tôi|em))?(?: hiện tại)?(?: vẫn)?"
_DRINK = re.compile(rf"đồ uống (?:yêu thích|ưa thích|ruột|quen thuộc){_OWNER} là (?P<v>[^,.;!?]+)", _I)
_FOOD = re.compile(rf"món (?:ăn )?(?:yêu thích|ưa thích|ruột|khoái khẩu){_OWNER} là (?P<v>[^,.;!?]+)", _I)
_PET = re.compile(
    r"\b(?:mình|tôi|em)\s+(?:đang\s+)?nuôi\s+(?:một\s+|hai\s+|\d+\s+)?(?:bé\s+|con\s+|chú\s+|em\s+)?(?P<v>[^,.;!?]+)",
    _I,
)
_INTEREST = re.compile(
    r"(?<!không )(?<!yêu )(?<!ưa )(?<!giải )\b(?:thích(?! hơn)|quan tâm(?: nhiều)? (?:đến|tới)|đam mê|đang học(?: thêm)?(?: về)?)\s+"
    r"(?P<v>[^.;!?]+)",
    _I,
)
_STYLE_TOPIC = re.compile(r"(?<!dễ )(?<!khó )\b(?:trả lời|giải thích|style|văn phong|phong cách)\b", _I)
_STYLE_PREF = re.compile(r"(?<!giải )(?<!yêu )(?<!ưa )\b(?:muốn|thích|hãy|ưu tiên|giữ|nên)\b", _I)
_LEADING_CONJUNCTION = re.compile(r"^(?:(?:và|hoặc|với|cũng|còn|thích)\s+)+", _I)
_ITEM_SPLIT = re.compile(r"\s*[,;:]\s*|\s+(?:và|hoặc)\s+", _I)
_ITEM_CUT = re.compile(r"\s+(?:hơn là|hơn|như|vì|để|khi|nhưng|cho)(?:\s+.*)?$", _I)
_STYLE_FILLERS = re.compile(r"^(?:(?:thành|theo|hãy|bằng|dạng|kiểu|là|cũng|vẫn|còn|giữ nguyên|giữ)\b\s*)+", _I)
_PRONOUN_START = re.compile(r"^(?:mình|bạn|tôi|em|nó|đó|cách)\b", _I)
_DEMONSTRATIVE = re.compile(r"\b(?:này|đó|kia|ấy)\b", _I)
_EXPLAIN_WORDS = re.compile(r"\b(?:trả lời|giải thích)\b", _I)
_DISCOURSE_ITEMS = {"", "và", "hoặc", "nhé", "nha"}
_PROFILE_NOUNS = re.compile(r"\b(?:đồ uống|món ăn|nơi ở|nghề|tên|thú cưng)\b", _I)
_REQUEST_PREFIX = r"^(?:bạn\s+)?(?:hãy\s+)?(?:thử\s+)?"
_ALWAYS_REQUEST = re.compile(_REQUEST_PREFIX + r"(?:tóm tắt|kể lại|cho mình biết)\b", _I)
_RECALL_VERB = re.compile(_REQUEST_PREFIX + r"(?:nhắc lại|nhắc)\b", _I)
_TRAILING_PARTICLES = re.compile(r"(?:\s+(?:nhé|nha|nữa|ạ|đó|nhá|luôn))+$", _I)


def _is_recall_request(sentence: str) -> bool:
    """Câu mệnh lệnh yêu cầu agent nhắc lại ("Nhắc lại giúp mình: tên...", "Tóm tắt về mình").

    "Nhắc lại" chỉ tính là yêu cầu khi có "giúp" hoặc nhắc tên field trước dấu ':' — để câu
    user tự khẳng định lại fact ("Nhắc lại lần cuối cho chắc: tên X, ...") vẫn được lưu.
    """

    for clause in _CLAUSE_SPLIT.split(sentence):
        clause = (clause or "").strip()
        if _ALWAYS_REQUEST.match(clause):
            return True
        match = _RECALL_VERB.match(clause)
        if match:
            head = clause[match.end() :]
            if re.match(r"\s*giúp\b", head, _I) or any(p.search(head) for p in _FIELD_TRIGGERS.values()):
                return True
    return False


def is_question(sentence: str) -> bool:
    text = normalize_text(sentence)
    return text.endswith("?") or bool(_QUESTION_TAIL.search(text)) or _is_recall_request(text)


def _clean_value(value: str) -> str:
    value = normalize_text(value).strip(" .,:;!-")
    return _TRAILING_PARTICLES.sub("", value).strip(" .,:;!-")


def _clauses(sentence: str) -> list[str]:
    return [part.strip() for part in _CLAUSE_SPLIT.split(sentence) if part and part.strip()]


def _is_reliable_clause(clause: str) -> bool:
    return not _NEGATED.search(clause) and not _NOISE.search(clause)


def _extract_name(clause: str) -> str | None:
    match = _NAME.search(clause)
    if not match:
        return None
    tokens: list[str] = []
    for token in match.group("v").split():
        if not token[:1].isupper():
            break
        tokens.append(token)
    return " ".join(tokens) or None


def _extract_location(clause: str) -> str | None:
    if not _RESIDENCE_CUE.search(clause) or not _is_reliable_clause(clause):
        return None
    found = find_known_locations(clause)
    return found[-1][0] if found else None


def _extract_profession(clause: str) -> str | None:
    if not _is_reliable_clause(clause):
        return None
    titles = list(_JOB_TITLE.finditer(clause))
    if titles:
        words = titles[-1].group("v").split()
        while words and words[0].casefold() in _JOB_STOPWORDS:
            words.pop(0)
        return " ".join(words) or None
    match = _JOB_VI_TITLE.search(clause)
    if match:
        return _clean_value(_JOB_VI_CUT.sub("", match.group("v"))) or None
    match = _JOB_VI.search(clause)
    return _clean_value(match.group("v")) if match else None


def _is_valid_list_item(item: str, field_name: str) -> bool:
    return not (
        item.casefold() in _DISCOURSE_ITEMS
        or _PRONOUN_START.match(item)
        or _DEMONSTRATIVE.search(item)
        or _EXPLAIN_WORDS.search(item)
        or _PROFILE_NOUNS.search(item)
        or len(item.split()) > MAX_LIST_ITEM_WORDS[field_name]
    )


def _list_items(raw: str, field_name: str) -> list[str]:
    items: list[str] = []
    for part in _ITEM_SPLIT.split(raw):
        item = _ITEM_CUT.sub("", _LEADING_CONJUNCTION.sub("", part.strip()))
        if field_name == "response_style":
            item = _STYLE_FILLERS.sub("", item)
        item = _clean_value(item)
        if _is_valid_list_item(item, field_name):
            items.append(item)
    return items


def _extract_style(sentence: str) -> list[str]:
    topics = list(_STYLE_TOPIC.finditer(sentence))
    if not topics or not _STYLE_PREF.search(sentence):
        return []
    return _list_items(sentence[topics[-1].end() :], "response_style")


def _extract_interests(sentence: str) -> list[str]:
    items: list[str] = []
    for match in _INTEREST.finditer(sentence):
        items.extend(_list_items(match.group("v"), "interests"))
    return items


_CLAUSE_EXTRACTORS = (
    ("name", _extract_name),
    ("location", _extract_location),
    ("profession", _extract_profession),
)
_SENTENCE_PATTERNS = (("favorite_drink", _DRINK), ("favorite_food", _FOOD), ("pet", _PET))


@dataclass(frozen=True)
class FactCandidate:
    """Một fact trích được kèm độ tin cậy heuristic trong [0, 1] (bonus B1)."""

    field: str
    value: str
    confidence: float


def _clause_confidence(field_name: str, clause: str) -> float:
    if _HEDGE.search(clause):
        return CONFIDENCE_HEDGED
    if field_name == "name":
        return CONFIDENCE_EXPLICIT
    if field_name == "location":
        return CONFIDENCE_STRONG if _STRONG_RESIDENCE.search(clause) else CONFIDENCE_WEAK_CUE
    return CONFIDENCE_PATTERN


def _sentence_candidates(sentence: str) -> list[FactCandidate]:
    candidates: list[FactCandidate] = []
    for clause in _clauses(sentence):
        for key, extractor in _CLAUSE_EXTRACTORS:
            value = extractor(clause)
            if value:
                candidates.append(FactCandidate(key, value, _clause_confidence(key, clause)))
    hedged = bool(_HEDGE.search(sentence))
    for key, pattern in _SENTENCE_PATTERNS:
        match = pattern.search(sentence)
        value = _clean_value(match.group("v")) if match else ""
        if value:
            candidates.append(FactCandidate(key, value, CONFIDENCE_HEDGED if hedged else CONFIDENCE_STRONG))
    style = _extract_style(sentence)
    if style:
        # Không hạ điểm style vì hedge: "trả lời ngắn gọn khi có thể" vẫn là preference chắc chắn.
        candidates.append(FactCandidate("response_style", LIST_SEPARATOR.join(style), CONFIDENCE_PREFERENCE))
    interests = _extract_interests(sentence)
    if interests:
        confidence = CONFIDENCE_HEDGED if hedged else CONFIDENCE_PREFERENCE
        candidates.append(FactCandidate("interests", LIST_SEPARATOR.join(interests), confidence))
    return candidates


def extract_profile_candidates(message: str) -> list[FactCandidate]:
    """Mọi fact ứng viên (kể cả độ tin cậy thấp) theo thứ tự xuất hiện; câu hỏi bị bỏ."""

    return [
        candidate
        for sentence in split_sentences(message)
        if not is_question(sentence)
        for candidate in _sentence_candidates(sentence)
    ]


def extract_profile_updates(message: str, min_confidence: float = DEFAULT_MIN_CONFIDENCE) -> dict[str, str]:
    """Trích fact ổn định từ một message của user, trả dict field -> giá trị (chuỗi).

    - Bỏ câu hỏi (dấu `?` hoặc kết thúc bằng từ nghi vấn).
    - Nơi ở/nghề chỉ lấy từ mệnh đề khẳng định: bỏ mệnh đề phủ định ("không còn...") và nhiễu
      ("chỉ là câu đùa", "nơi đi họp", "lúc đầu", "nếu..."); mệnh đề sau cùng thắng (correction).
    - Field nhiều giá trị (interests, response_style) trả về các mục nối bằng "; ".
    - Bonus B1: chỉ giữ fact có confidence >= `min_confidence` (mặc định 0.7, khớp
      `DEFAULT_CONFIDENCE_THRESHOLD` của config); câu rào đón ("có lẽ", "sẽ", "nghe nói"...) = 0.4.
    """

    updates: dict[str, str] = {}
    for candidate in extract_profile_candidates(message):
        if candidate.confidence >= min_confidence:
            updates = merge_updates(updates, {candidate.field: candidate.value})
    return updates


def merge_updates(facts: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Trả về bản sao facts đã áp dụng updates (không sửa dict gốc)."""

    merged = dict(facts)
    for key, value in updates.items():
        merged[key] = merge_fact_value(key, merged.get(key), value)
    return merged


# ---------------------------------------------------------------------------
# Trả lời từ fact (dùng chung cho hai agent, mỗi agent tự quyết định nguồn fact)
# ---------------------------------------------------------------------------

_FIELD_TRIGGERS: dict[str, re.Pattern[str]] = {
    "name": re.compile(r"\btên\b", _I),
    "location": re.compile(r"\bở\b|\bsống\b|nơi ở", _I),
    "profession": re.compile(r"\bnghề\b|công việc|\blàm gì\b", _I),
    "response_style": re.compile(r"\bstyle\b|trả lời|phong cách|văn phong", _I),
    "interests": re.compile(r"quan tâm|sở thích|\bthích gì\b", _I),
    "favorite_drink": re.compile(r"\buống\b", _I),
    "favorite_food": re.compile(r"\bmón\b|\băn\b", _I),
    "pet": re.compile(r"\bnuôi\b|thú cưng|\bcon gì\b", _I),
}
_OVERVIEW_TRIGGER = re.compile(r"tóm tắt|\blà ai\b|về mình", _I)
_OVERVIEW_FIELDS = ("name", "profession", "interests")
_RECALL_CUE = re.compile(r"\?|nhắc lại|tóm tắt|\blà gì\b|\bgì\b|\bđâu\b|\bnào\b|\blà ai\b|cho mình biết|kể lại", _I)


def _explicit_fields(text: str) -> set[str]:
    return {key for key, pattern in _FIELD_TRIGGERS.items() if pattern.search(text)}


def requested_fields(message: str) -> list[str]:
    """Các field mà message đang hỏi lại (gồm field suy ra từ câu hỏi tổng quan như "tóm tắt
    về mình"); rỗng nếu message không phải yêu cầu recall."""

    text = normalize_text(message)
    if not _RECALL_CUE.search(text):
        return []
    wanted = _explicit_fields(text)
    if _OVERVIEW_TRIGGER.search(text):
        wanted.update(_OVERVIEW_FIELDS)
    return [key for key in PROFILE_FIELDS if key in wanted]


def compose_answer(
    facts: dict[str, str], fields: list[str], source: str, unknown: str, message: str = ""
) -> str:
    """Trả lời dạng bullet ngắn, chỉ dùng giá trị hiện hành của từng field (không nêu fact cũ).

    Field được hỏi trực tiếp mà chưa biết thì nói rõ là chưa có; field chỉ suy ra từ câu hỏi
    tổng quan thì bỏ qua khi chưa biết.
    """

    explicit = _explicit_fields(normalize_text(message)) if message else set(fields)
    lines = [f"{source}:"]
    for key in fields:
        value = facts.get(key)
        if value:
            lines.append(f"- {PROFILE_FIELDS[key]}: {value}")
        elif key in explicit:
            lines.append(f"- {PROFILE_FIELDS[key]}: {unknown}")
    if len(lines) == 1:
        lines.append(f"- {unknown}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------


def _snippet(content: str) -> str:
    sentences = split_sentences(content)
    first = sentences[0] if sentences else normalize_text(content)
    if len(first) <= SUMMARY_SNIPPET_CHARS:
        return first
    return first[: SUMMARY_SNIPPET_CHARS - 1].rstrip() + "…"


def _parse_summary(summary: str) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for line in _nfc(summary).splitlines():
        if line.startswith(SUMMARY_FACT_PREFIX):
            label, _, value = line[len(SUMMARY_FACT_PREFIX) :].partition(": ")
            key = _LABEL_TO_FIELD.get(label.strip())
            if key and value.strip():
                facts[key] = value.strip()
        elif line.startswith(SUMMARY_NOTE_PREFIX):
            notes.append(line[len(SUMMARY_NOTE_PREFIX) :])
    return facts, notes


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic, có giới hạn kích thước:

    - `[fact]`: fact ổn định trích từ message user (correction mới thay fact cũ), kế thừa từ
      summary trước nếu message đầu có role `summary`.
    - `[note]`: câu đầu (cắt ngắn) của tối đa `max_items` message user gần nhất bị nén.
    """

    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        role = message.get("role", "")
        content = message.get("content", "")
        if role == SUMMARY_ROLE:
            prior_facts, prior_notes = _parse_summary(content)
            facts = merge_updates(facts, prior_facts)
            notes.extend(prior_notes)
            continue
        if role != "user":
            continue
        facts = merge_updates(facts, extract_profile_updates(content))
        snippet = _snippet(content)
        if snippet:
            notes.append(snippet)
    lines = [f"{SUMMARY_FACT_PREFIX}{PROFILE_FIELDS[key]}: {facts[key]}" for key in PROFILE_FIELDS if key in facts]
    if max_items > 0:
        lines += [f"{SUMMARY_NOTE_PREFIX}{note}" for note in notes[-max_items:]]
    return "\n".join(lines)


def _empty_thread() -> dict[str, object]:
    return {"messages": [], "summary": "", "compactions": 0}


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài: giữ nguyên `keep_messages` message gần nhất, nén phần cũ
    vào summary khi (summary + messages) vượt `threshold_tokens`; đếm số lần nén theo thread."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self.state.get(thread_id, _empty_thread())
        messages = [*thread["messages"], {"role": role, "content": content}]
        self.state[thread_id] = self._maybe_compact({**thread, "messages": messages})

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id, _empty_thread())
        return {
            "messages": [dict(message) for message in thread["messages"]],
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        return int(self.state.get(thread_id, _empty_thread())["compactions"])

    def context_tokens(self, thread_id: str) -> int:
        return self._thread_tokens(self.state.get(thread_id, _empty_thread()))

    @staticmethod
    def _thread_tokens(thread: dict[str, object]) -> int:
        return estimate_tokens(str(thread["summary"])) + sum(
            estimate_tokens(message["content"]) for message in thread["messages"]
        )

    def _maybe_compact(self, thread: dict[str, object]) -> dict[str, object]:
        messages = thread["messages"]
        keep = max(0, self.keep_messages)
        if self._thread_tokens(thread) <= self.threshold_tokens or len(messages) <= keep:
            return thread
        split_at = len(messages) - keep
        old, recent = messages[:split_at], messages[split_at:]
        prior = [{"role": SUMMARY_ROLE, "content": thread["summary"]}] if thread["summary"] else []
        return {
            "messages": recent,
            "summary": summarize_messages(prior + old),
            "compactions": int(thread["compactions"]) + 1,
        }
