# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Nghiêm Khánh Tiệp
- MSSV: 2A202603863
- Link repo và commit code đã chạy: https://github.com/tiepnnk01-10/K5-L3A-Track3-Day18-NguyenNghiemKhanhTiep-2A202603863-MemorySystems4Agent. Code commit `f42874c` (core + bonus); các log trong `lab/results/` được sinh từ đúng code của commit này.
- Môi trường: Windows 10 Pro 10.0.19044, Python 3.14.8. `.venv` cài `lab/config/requirements.txt` gồm pytest 8.4.2, python-dotenv 1.0.1, tabulate 0.9.0. Chạy offline, không có API key.
- Lệnh chạy từ root repo:

```bash
python -m venv .venv && .venv/Scripts/python.exe -m pip install -r lab/config/requirements.txt
set -o pipefail
.venv/Scripts/python.exe lab/tools/check_frozen.py                     # FROZEN OK: 39/39
.venv/Scripts/python.exe lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt     # 27 passed
.venv/Scripts/python.exe lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt     # 28 passed
.venv/Scripts/python.exe lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
.venv/Scripts/python.exe lab/src/benchmark.py --bonus 2>&1 | tee lab/results/bonus.txt                          # bonus B1/B2
.venv/Scripts/python.exe lab/tools/test_lab.py -q                       # 75 passed
```

Cả bốn lệnh lưu log đều trả mã thoát 0.

## Thiết kế CP1–CP3

**Ba lớp memory tách biệt** (`lab/src/memory_store.py`, `lab/src/agent_advanced.py`):

| Lớp | Nơi lưu | Vòng đời | Dùng để |
|---|---|---|---|
| Short-term (recent messages) | `CompactMemoryManager.state[<user>␟<thread>]["messages"]`, trên RAM | trong một thread | giữ nguyên văn các lượt gần nhất để xử lý follow-up |
| Compact summary | `...["summary"]`, trên RAM | trong một thread | thay phần lịch sử cũ bằng một bản tóm tắt có giới hạn kích thước |
| Persistent profile | `<state_dir>/profiles/<user>/User.md`, trên đĩa | qua nhiều thread và qua instance mới | lưu fact ổn định: tên, nơi ở, nghề, style, sở thích, đồ uống, món ăn, thú cưng |

- **Estimator** `estimate_tokens`: chuẩn hóa NFC rồi `strip()`. Chuỗi rỗng trả 0, còn lại trả `ceil(len/4)`. Cả Baseline, Advanced, compact và benchmark dùng chung hàm này, nên mọi cột trong bảng cùng một thước đo. Đây không phải tokenizer thật của provider nào.
- **`UserProfileStore.path_for`**: mỗi user một file `<root>/<folder>/User.md`.
  - ID đơn giản (chữ thường, số, `_.-`, không chứa `..`, không trùng tên thiết bị Windows như `con`) được dùng nguyên làm tên folder.
  - Mọi ID khác (chữ hoa, Unicode, `/`, `\`, `:`, `..`, `@`, khoảng trắng) được chuẩn hóa thành `slug~sha256[:16]`. Ký tự `~` không bao giờ có trong ID đơn giản, nên hai nhóm không thể trùng folder.
  - Hash giữ `User` và `user` tách nhau, kể cả trên hệ thống file Windows không phân biệt hoa/thường.
  - Sau khi `resolve()`, hàm kiểm tra thêm `is_relative_to(root)`. ID rỗng thì ném `ValueError`.
- **Đọc, ghi, sửa `User.md`**:
  - `write_text` ghi byte UTF-8 qua file tạm rồi `os.replace`. Ký tự `\n` không bị đổi thành `\r\n`, nên `file_size` đúng bằng số byte UTF-8.
  - `edit_text` thay đúng một lần xuất hiện. Chuỗi tìm rỗng hoặc không có trong file thì trả `False`.
- **Định dạng `User.md`**: một header `# User.md`, sau đó mỗi fact một dòng `- <Nhãn>: <giá trị>` theo `PROFILE_FIELDS`.
  - `upsert_fact` sửa dòng có sẵn bằng `edit_text` hoặc nối thêm dòng mới, và giữ nguyên mọi nội dung khác trong file.
  - Field đơn (tên, nơi ở, nghề…): giá trị mới **thay** giá trị cũ.
  - Field nhiều giá trị (`interests`, `response_style`): gộp và bỏ trùng; mục được nhắc lại chuyển xuống cuối; chỉ giữ tối đa 6 mục gần nhất.
- **Trích fact** `extract_profile_updates`:
  - **Bỏ câu hỏi**: câu có dấu `?`, câu kết thúc bằng từ nghi vấn (*gì/đâu/nào/không/chưa/ai*), và câu mệnh lệnh yêu cầu nhắc lại (*“Nhắc lại giúp mình…”, “Tóm tắt về mình…”*).
  - Mỗi câu được tách thành mệnh đề theo `, ; :` và *nhưng/chứ/dù*.
  - Nơi ở và nghề chỉ lấy từ mệnh đề khẳng định. Bỏ mệnh đề phủ định (*không còn, không phải, đừng*) và mệnh đề nhiễu (*chỉ là, đùa, đi họp, công tác, lúc đầu, trước đó, từng, ăn, gặp, thăm, nếu, ví dụ*).
  - Nơi ở cần đồng thời có từ chỉ cư trú (*ở/sống/chuyển/tại*) và một địa danh do `find_known_locations` tìm ra. Trong một mệnh đề, lấy địa danh cuối: *“từ Huế sang Đà Nẵng”* → Đà Nẵng.
  - Nghề lấy từ chức danh tiếng Anh (`… engineer/manager/scientist…`), chức danh tiếng Việt (*“mình là/làm giáo viên, kỹ sư…”*), hoặc mẫu *“nghề của mình là X”*.
  - Mệnh đề sau ghi đè mệnh đề trước, nên câu đính chính luôn thắng.
  - Ví dụ:
    - *“Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế.”* → `{location: Huế}`
    - *“Hà Nội chỉ là nơi đi họp, mình không sống ở đó.”* → `{}`
    - *“Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer.”* → `{profession: backend engineer}`
    - *“Mình có sống ở Đà Nẵng không?”* → `{}`
- **Compact** `CompactMemoryManager.append`:
  - Sau mỗi lần thêm message, nếu `tokens(summary) + Σ tokens(messages) > threshold_tokens` **và** số message lớn hơn `keep_messages`, thì phần cũ được nén.
  - Đúng `keep_messages` message gần nhất được giữ nguyên văn và giữ thứ tự, rồi `compactions += 1`. Counter chỉ tăng khi thật sự có message bị nén.
  - `summarize_messages` nhận summary cũ như một message có role `summary`, nhờ vậy summary mới **kế thừa** fact cũ:
    - Dòng `[fact]`: fact ổn định trích từ message của user; correction mới thay fact cũ.
    - Dòng `[note]`: câu đầu (tối đa 90 ký tự) của 6 message gần nhất bị nén.
  - Kích thước summary vì thế có trần, không phụ thuộc độ dài thread. Ở stress test, 2.322 token hội thoại gốc được nén còn summary 191 token mà vẫn giữ tên, Đà Nẵng, MLOps engineer và 3 bullet.
  - Ngưỡng là điều kiện kích hoạt, không phải trần cứng.
- **Baseline** (`agent_baseline.py`):
  - Lịch sử đầy đủ theo khoá `(user, thread)`; không compact; không có `User.md`.
  - Mỗi lượt: append user → prompt = tổng token của toàn bộ lịch sử, đã gồm message hiện tại đúng một lần → trả lời từ fact trích được trong **chính thread đó** → append assistant → `token_usage += tokens(user) + tokens(response)`.
- **Advanced**:
  - Mỗi lượt: trích fact → `apply_updates` ghi xuống đĩa → append user vào compact → prompt = `tokens(User.md) + tokens(summary) + Σ tokens(recent)` → trả lời → append assistant → cộng counter.
  - Câu recall được trả lời **chỉ từ `User.md`**, và chỉ in giá trị hiện hành của từng field được hỏi, nên không nêu lại fact đã hết hiệu lực.
  - Khoá memory nội bộ là `user␟thread`, nên hai user dùng trùng tên thread không lẫn lịch sử.
- Mô phỏng offline không có system prompt, nên cả hai agent đều không cộng phần đó vào prompt.

## Hai bảng benchmark CP4

Số liệu lấy từ log gốc [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt), với cấu hình mặc định `compact_threshold_tokens=600`, `compact_keep_messages=4`.

**Standard** (`conversations.json`: 10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3,367 | 13,680 | 0.000 | 1.00 / 5 | 0 | 0 |
| Advanced | 3,000 | 22,553 | 1.000 | 5.00 / 5 | 481 | 0 |

**Long-Context Stress** (`advanced_long_context.json`: 1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2,867 | 22,914 | 0.000 | 1.00 / 5 | 0 | 0 |
| Advanced | 2,843 | 8,806 | 1.000 | 5.00 / 5 | 349 | 12 |

**Công thức và phạm vi đo** (`lab/src/benchmark.py`):

- **Recall** (`recall_points`):
  - Chuẩn hóa NFC và `casefold()` cho cả câu trả lời lẫn chuỗi kỳ vọng.
  - Có đủ mọi chuỗi kỳ vọng = 1; có một phần = 0.5; không có, hoặc `expected` rỗng = 0.
  - Cột recall là trung bình trên các câu recall của suite.
- **Quality 0–5** (`heuristic_quality`) = `3 × coverage + concise + confident`:
  - coverage = tỉ lệ chuỗi kỳ vọng xuất hiện trong câu trả lời.
  - concise = 1 nếu câu trả lời ≤ 120 token, 0.5 nếu ≤ 250, còn lại 0.
  - confident = 1 nếu câu trả lời không rỗng và không chứa *“chưa có / không biết / không rõ / không nhớ”*.
  - Câu trả lời rỗng = 0.
  - Đây là heuristic offline, **không** phải đánh giá ngữ nghĩa của model thật. Nó không phạt fact cũ sai; phần đó do test correction kiểm tra.
- **Agent tokens only**: tổng `tokens(user) + tokens(assistant)` của mọi lượt, gồm cả lượt recall, không cộng lặp lịch sử.
- **Prompt tokens processed**: tổng context thực sự dùng ở mỗi lượt.
- **Compactions**: tổng trên mọi training thread và recall thread.
- **Memory growth**: tổng (kích thước `User.md` sau − trước) của mọi user trong suite.
- **Giao thức**:
  - Mỗi cặp (suite, agent) dùng một `TemporaryDirectory` riêng qua `dataclasses.replace(config, state_dir=...)`, tự xóa khi xong.
  - Hai agent nhận cùng conversations theo cùng thứ tự.
  - Sau mỗi training thread, mỗi câu recall dùng một thread mới riêng (`NN-<id>-recall-k`; tên được kiểm tra không trùng).
  - Hồ sơ được giữ giữa các conversation của cùng một suite.
  - Agent chỉ nhận `question`; `expected_contains` chỉ đi vào hàm chấm.
- **Tính lặp lại**: chạy benchmark lần hai rồi `diff` với `lab/results/benchmark.txt` cho kết quả giống hệt nhau. Test `test_benchmark_scoring_and_state_isolation` cũng xác nhận hai lần chạy với state sạch cho cùng `BenchmarkRow`.

## Phân tích và test CP5

- **Recall qua instance mới**: Advanced ghi fact xuống `User.md` ngay trong lượt dạy. Instance mới đọc lại file từ cùng `state_dir`, nên không phụ thuộc dict trên RAM. Baseline có recall 0 vì mỗi câu recall nằm ở một thread mới, đúng với vai trò đối chứng.
- **Advanced tốn prompt hơn ở hội thoại ngắn** (Standard: +64,9%, tức 22.553 so với 13.680):
  - Mỗi conversation chỉ khoảng 10 câu ngắn, nên Baseline chưa bao giờ phải mang lịch sử lớn.
  - Advanced luôn nạp thêm `User.md` (khoảng 70–120 token khi hồ sơ đầy) ở **mọi** lượt.
  - Lịch sử không vượt 600 token, nên compact không kích hoạt lần nào.
  - Đổi lại, recall tăng từ 0 lên 1.0. Đây là chi phí cố định của persistent memory.
- **Compact ở thread dài** (Stress: −61,5%, tức 8.806 so với 22.914):
  - Baseline cộng lại toàn bộ lịch sử ở mỗi lượt, nên chi phí tăng gần bậc hai theo số lượt.
  - Advanced nén 12 lần. Prompt mỗi lượt gần như bị chặn trên, gồm summary khoảng 190 token, 4–5 message recent và profile khoảng 73 token.
- **Token hội thoại và token prompt**: "Agent tokens only" của hai agent gần nhau, vì cả hai nhận cùng input và trả lời ngắn. Chi phí thật nằm ở prompt, là phần bị xử lý lặp lại ở mỗi lượt.
- **Memory growth**: 481 B ở Standard và 349 B ở Stress. File có giới hạn: field đơn được ghi đè, field danh sách giữ tối đa 6 mục. Nếu không giới hạn, `User.md` sẽ phình theo số phiên và chi phí prompt cố định nói trên cũng tăng theo.
- **Rủi ro và giới hạn**:
  1. Extraction dựa trên quy tắc nên có thể bỏ sót cách nói lạ, ví dụ địa danh không có trong `vi_text`, hoặc nghề không có trong danh sách. Một fact sai đã vào `User.md` sẽ lan sang mọi phiên sau.
  2. Summary chỉ giữ fact có cấu trúc và câu đầu của 6 message, nên các chi tiết số liệu trong stress test (Artemis, X-59, WMO) bị mất sau khi nén.
  3. Style là danh sách gộp: khi người dùng đổi ngược preference, mục cũ vẫn còn cho đến khi bị đẩy ra.
  4. Recall so khớp chuỗi: một câu trả lời liệt kê cả giá trị cũ lẫn mới vẫn được điểm. Vì vậy test correction kiểm cả các chuỗi **không** được xuất hiện.
- **Test cá nhân** (`lab/tests/student/test_agents.py`; log [`pytest-student.txt`](../../lab/results/pytest-student.txt): 28 passed, trong đó 18 test phần bắt buộc và 10 test bonus ở `test_bonus.py`):
  1. `test_user_markdown_read_write_edit`:
     - Đọc user chưa có file trả `""`.
     - Ghi; edit có thấy, không thấy và với chuỗi rỗng.
     - `upsert_fact` thay đúng dòng khi có correction.
     - `file_size` bằng số byte UTF-8; đọc lại được qua instance mới.
     - 9 ID lạ (`../escape`, `..`, `a/b`, `C:\x`, `a@x.com`, `Ánh Dương`, `con`, `Minh`/`minh`) đều nằm trong root và không trùng file nhau.
  2. `test_compact_trigger`:
     - Dưới ngưỡng thì không nén; trên ngưỡng nén ít nhất 2 lần.
     - 2 message recent giữ nguyên văn và đúng thứ tự.
     - Summary vẫn chứa tên và nghề từ message đầu, và ngắn hơn phần lịch sử bị thay.
     - Thread khác độc lập; `context()` trả về bản sao.
  3. `test_cross_session_recall`, **ca ngoài dataset**: Hoàng Mai, chuyển từ Cần Thơ sang Đà Lạt, nghề data scientist, có nhiễu Singapore/product manager.
     - Instance mới ở thread mới trả lời đúng và không nhắc lại fact cũ hay nhiễu.
     - Baseline nhớ trong thread cũ nhưng quên ở thread mới.
     - User khác không thấy hồ sơ của Hoàng Mai.
  4. `test_compact_reduces_prompt_load_on_long_thread`: prompt của Advanced nhỏ hơn 1/3 prompt của Baseline, và sau compact vẫn nhớ tên.
  - Test bổ sung: câu yêu cầu recall không bị lưu thành fact; nhiễu địa điểm (*ăn tối ở, từng sống ở, gặp bạn ở, đi nghỉ dưỡng*) không ghi đè nơi ở; các cách diễn đạt khác dataset (*“…về AI.”, “Mình là giáo viên.”, “Mình làm kỹ sư phần mềm ở Hà Nội.”*); và tính lặp lại của benchmark.
- **Các lỗi đã tìm thấy và cách sửa**:
  1. **Câu recall bị lưu thành fact.** Khi in câu trả lời recall của Standard, style trong `User.md` có mục *“đồ uống yêu thích của mình”*. Nguyên nhân là câu *“Nhắc lại style trả lời mình thích và đồ uống yêu thích của mình.”* không có dấu `?` nên bị coi là câu khẳng định.
     - Sửa: thêm `_is_recall_request`. Câu user tự khẳng định lại (*“Nhắc lại lần cuối cho chắc: tên X, nghề Y…”*) vẫn được lưu.
     - Có test hồi quy cho cả hai trường hợp.
  2. **Ba lỗi tìm được khi review lại code:**
     - Từ hỏi `ai` khớp không phân biệt hoa/thường, nên câu kết thúc bằng “AI” bị bỏ như câu hỏi. Lỗi này khiến câu *“…backend engineer cho startup AI.”* trong conv-01 từng không được lưu.
     - Câu nhắc địa điểm kiểu *“ăn tối ở Sài Gòn”* ghi đè nơi ở thật.
     - Không nhận được nghề tiếng Việt.
     - Đã sửa cả ba và thêm test tương ứng. Bảng benchmark trên là số liệu sau khi sửa: Advanced Standard đổi từ 2.954/21.494 thành 3.000/22.553 vì giờ lưu thêm các fact của conv-01.
  3. **Lỗi nhỏ:** chữ *“thích”* trong *“giải thích”* từng bị bắt thành sở thích; đã sửa bằng lookbehind.

## Bonus và tự đánh giá

Log bonus: [`lab/results/bonus.txt`](../../lab/results/bonus.txt), tạo bằng `python lab/src/benchmark.py --bonus`. Đây là thí nghiệm offline, xác định: chạy hai lần rồi `diff` cho kết quả giống hệt nhau. Bonus không làm thay đổi benchmark chính: decay tắt mặc định, ngưỡng mặc định 0.7 không chặn fact nào của hai dataset, và `benchmark.txt` giữ nguyên từng byte sau khi thêm bonus. Test nằm ở `lab/tests/student/test_bonus.py` (10 test).

### B1 — Confidence threshold có tác dụng

- **Cách làm** (`memory_store.extract_profile_candidates`, `FactCandidate`):
  - Mỗi fact trích ra kèm một độ tin cậy heuristic:
    - 0.95: tên (*“mình tên là”*).
    - 0.9: nơi ở có động từ cư trú rõ (*sống, đang ở, chuyển sang*), và đồ uống / món ăn / thú cưng.
    - 0.85: nghề.
    - 0.8: sở thích và style.
    - 0.75: nơi ở chỉ có *“ở/tại”*.
    - 0.4: mọi mệnh đề có dấu hiệu rào đón, dự định hoặc tin đồn (*có lẽ, có thể, hình như, sẽ, sắp, nghe nói, biết đâu, dự định*).
  - `extract_profile_updates(message, min_confidence)` chỉ giữ fact có confidence ≥ ngưỡng.
  - Advanced truyền vào `config.confidence_threshold`, mặc định 0.7, đọc từ `PROFILE_CONFIDENCE_THRESHOLD`.
  - Style không bị hạ điểm vì hedge, vì *“trả lời ngắn gọn khi có thể”* vẫn là một preference chắc chắn.
- **Đối chứng**: 3 hội thoại ngoài dataset, có câu rào đón như *“Có lẽ năm sau mình sẽ chuyển ra Hà Nội”*, *“Nghe nói Đà Nẵng đáng sống…”*, *“Biết đâu sau này mình nuôi thêm chó”*:

| Ngưỡng | Recall | Câu trả lời chứa fact sai/chưa xác nhận | Fact ghi vào User.md |
|---:|---:|---:|---:|
| 0.0 (trước, không lọc) | 0.333 | 2/3 | 9 |
| 0.7 (mặc định) | 1.000 | 0/3 | 8 |
| 0.9 (quá chặt) | 0.667 | 0/3 | 6 |

- **Đọc kết quả**:
  - Không lọc thì dự định bị ghi như sự thật: nơi ở thành Hà Nội, thú cưng thành *“thêm chó”*.
  - Ngưỡng 0.7 chặn đúng các câu rào đón, nhưng correction chắc chắn (*“Mình đã chuyển sang sống ở Đà Lạt”*) vẫn được ghi (test `test_threshold_changes_what_advanced_remembers`).
  - Ngưỡng 0.9 bỏ cả fact đúng như *“Mình ở Vinh”* (0.75) và *“Mình làm QA engineer”* (0.85), nên recall giảm.
- **Rủi ro**: confidence là luật từ khóa chứ không phải xác suất đã hiệu chỉnh. Câu khẳng định có chữ *“sẽ”* (*“mình sẽ luôn sống ở Huế”*) bị coi là không chắc, và ngược lại một câu bịa nhưng viết chắc nịch vẫn được ghi.

### B2 — Memory decay có kiểm soát

- **Cách làm** (`MemoryDecayPolicy`, `UserProfileStore.record_mentions/apply_decay`):
  - Với field preference (`interests`, `response_style`), mỗi mục có số lần nhắc và thời điểm nhắc cuối, lưu trong `User.meta.json` cạnh `User.md`.
  - `score = mentions × 0.5^(tuổi_ngày / half_life)`. Mục có score < `min_score` bị xóa khỏi `User.md`. Mục ghi tay (không có metadata) được giữ.
  - Tên, nơi ở và nghề **không bao giờ decay**: các fact này chỉ đổi bằng correction tường minh, không phải vì người dùng không nhắc lại.
  - Thời gian được inject qua `agent.clock`, nên thí nghiệm hoàn toàn xác định.
  - Decay tắt mặc định (`decay_policy = None`) và khi tắt thì không tạo file metadata.
- **Đối chứng**:
  - Ngày 0, user *“Bình An”* nói đang sống ở Cần Thơ và thích Rust, Go, Python.
  - Ngày 30, 60, 90: chỉ nhắc lại Python.
  - Ngày 120: hỏi tên, nơi ở và mối quan tâm.

| Policy | Mối quan tâm còn lại | Mục cũ bị quên | Fact còn đúng được giữ | Tên + nơi ở | User.md (bytes) |
|---|---|---:|---:|---:|---:|
| Không decay | Rust; Go; Python | 0/2 | có | có | 113 |
| Half-life 30 ngày | Python | 2/2 | có | có | 103 |
| Half-life 7 ngày (quá gắt) | (trống) | 2/2 | **không** | có | 64 |

- **Tác động lên recall**:
  - Half-life 30 ngày bỏ được Rust và Go: score = 1 × 0.5⁴ ≈ 0.06 < 0.3.
  - Python vẫn được giữ: score = 4 × 0.5¹ = 2.
  - Hồ sơ gọn hơn, nên giảm chi phí prompt cố định mà Advanced phải trả ở mọi lượt.
- **Nguy cơ quên fact còn đúng**:
  - Half-life 7 ngày quên cả Python, dù người dùng vẫn thích, chỉ vì 30 ngày chưa nhắc lại (test `test_aggressive_decay_can_forget_still_true_fact`).
  - Vì vậy decay chỉ áp dụng cho preference, half-life cần đủ dài, và mỗi lần nhắc lại sẽ tăng `mentions`.
  - Còn một hạn chế: người dùng ít nói nhưng có sở thích ổn định vẫn có thể bị quên.

### B3 — Live mode: không thực hiện

Repo không có API key nên không có log live thật để so với offline. Tôi không viết code live mà không chạy được, và không tạo log giả. `_maybe_build_langchain_agent` ném `NotImplementedError` kèm thông báo rõ ràng; phần core luôn chạy offline.

### Tự chấm (điểm cuối cùng do TA quyết định)

| Mã | Tiêu chí | Tự chấm |
|---|---|---:|
| C1 | Estimator | 5/5 |
| C2 | CRUD, đường dẫn, tách user | 10/10 |
| C3 | Compact | 15/15 |
| C4 | Baseline và counter | 10/10 |
| C5 | Persistent recall | 15/15 |
| C6 | Correction, nhiễu, tách user | 9/10 (dựa trên quy tắc, có thể sót cách diễn đạt lạ) |
| C7 | Định nghĩa chỉ số | 10/10 |
| C8 | Giao thức benchmark | 10/10 |
| C9 | Test cá nhân | 5/5 |
| C10 | Báo cáo và bằng chứng | 10/10 |
| | **Bắt buộc** | **99/100** |
| B1 | Confidence threshold, có đối chứng trước/sau | +3 |
| B2 | Memory decay, có test thời gian xác định | +3 |
| B3 | Live mode | 0 (không làm) |
| | **Bonus** | **6/10** |

- Phần còn thiếu:
  - Extraction phụ thuộc danh sách địa danh và danh sách chức danh.
  - Style chưa có cơ chế thay thế khi người dùng đảo ngược preference.
  - Summary bỏ các chi tiết số liệu.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code (Anthropic), dùng để đọc đề, gợi ý cấu trúc code, viết regex trích fact, thiết kế và viết phần bonus B1/B2, viết test, review code và soạn báo cáo. Các commit có dòng `Co-Authored-By` ghi nhận phần hỗ trợ này.
  - Cách tự kiểm chứng: chạy lại toàn bộ test và benchmark trên máy; in từng câu trả lời recall và đối chiếu thủ công với `User.md` và summary; đọc từng finding của bước review và thử lại bằng input cụ thể trước khi sửa.
  - Mọi số liệu trong báo cáo đều lấy từ log chạy thật.
- **Tài liệu**: `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/student_guide.md`, `docs/RUBRIC.md`; helper `vi_text.py` của đề; tài liệu Python cho `re`, `unicodedata`, `pathlib`, `tempfile`.
- **Khó khăn và quyết định**:
  - Phân biệt câu khẳng định với yêu cầu recall khi người dùng không dùng dấu `?`.
  - Tách mệnh đề để một câu vừa có fact mới vừa phủ định fact cũ (*“ở Huế chứ không còn ở Đà Nẵng”*) không làm hỏng hồ sơ.
  - Giữ summary có trần kích thước mà không mất fact khi nén nhiều lần: tách dòng `[fact]` (được kế thừa và có correction) khỏi dòng `[note]` (chỉ giữ 6 mục gần nhất).
  - Giữ nguyên chi phí `User.md` trong bảng, dù Advanced tốn prompt hơn ở hội thoại ngắn, vì đó là trade-off thật cần được thể hiện.
