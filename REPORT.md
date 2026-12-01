# Báo cáo Lab Day 17 — Agent Knowledge Base

> Tối đa 4 trang. Mỗi nhận định nên dẫn về một con số hoặc một câu hỏi cụ thể (`q11`, `q14`…).

**Họ tên:** Lương Thị Hồng Hạnh · **MSSV:** 2A202603748 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gpt-4o`, `MODEL_FAST=gpt-4o-mini`

## 0. Đọc repo (mục 0.1)

**1. Vì sao benchmark công bằng?** Cả 6 hệ thống chạy trên cùng 25 câu hỏi trong `data/questions.json` và dùng **cùng một LLM generator** — chỉ khác cách đưa ngữ cảnh vào, nên chênh lệch điểm phản ánh chất lượng retrieval chứ không phải model. Mọi câu trả lời được chấm bởi cùng một judge (`JUDGE_SYSTEM`, thang 0 / 0.5 / 1). Trong `run_one()`, `llm.reset_usage()` được gọi trước/sau hệ thống và một lần nữa sau judge, nên token/cost của judge không lẫn vào số liệu của hệ thống; hệ thống lỗi bị bắt exception và ghi `score = 0` thay vì làm sập run.

**Token thread song song:** `kb/llm.py` giữ counter usage theo **thread-local** (`threading.local()`), mỗi worker xử lý một cặp (hệ thống, câu hỏi). `llm.imap` cho mỗi worker reset counter của mình trước khi chạy, rồi trong `finally` merge tổng của worker vào counter thread cha dưới `threading.Lock` — vậy token của mọi thread song song được cộng dồn về một chỗ, không mất mát do race.

**2. Metadata một trang `data/raw/`:** front-matter YAML gồm `url`, `title`, `section` (mục lớn của site), `prev` / `next` (trang liền trước/sau theo thứ tự tài liệu), `links` (các trang mà trang này trỏ tới) và `symbols` (các API symbol trang đó tài liệu hóa, ví dụ `Chart.serialize`, `ChartEvents.hover`). Chúng vạch sẵn **lớp deterministic của knowledge graph (Part 5)**: `prev/next` → cạnh `NEXT`, `links` → cạnh `LINKS_TO`, `symbols` → node API + cạnh `MEMBER_OF`, `section` → node section + cạnh `IN_SECTION`. `title`/`section` còn dùng làm breadcrumb khi chunking (Part 2), và `symbols` giúp agentic retrieval (Part 3) biết mở trang nào khi cần định nghĩa API.

**3. Các loại câu hỏi (25 câu):** `single_hop` ×13, `multi_hop` ×4, `cross_component` ×3, `aggregation` ×2, `unanswerable` ×2, `conflict` ×1. Mỗi câu có `expected` cho judge và `gold_pages` để tính recall (`unanswerable` có `gold_pages` rỗng → `page_recall` phải trả `None`).

*Dự đoán flat RAG sẽ thua (đối chiếu mục 7):* `multi_hop` và `cross_component` (top-k một lần khó gom đủ ngữ cảnh nằm ở nhiều trang), `aggregation` (cần phủ rộng corpus chứ không phải k chunk giống nhất), và `unanswerable` + `conflict` (flat không có judge "đủ ngữ cảnh chưa" nên xu hướng bịa đáp án thay vì từ chối / chỉ ra mâu thuẫn). `single_hop` (13/25 câu) là sân nhà của flat. Dự đoán thêm: flat có thể không thua recall (chunk vàng vẫn lọt top-k) nhưng vẫn thua điểm judge vì ngữ cảnh thiếu.

## 1. Khám phá corpus

| Section | Số trang |
|---|---|
| timeline-js | 24 |
| timeline-react | 21 |
| examples | 13 |
| features | 12 |
| installing | 10 |
| basics | 8 |
| best-practices | 7 |
| integrations | 6 |
| about | 5 |
| graph-nexus | 3 |
| site | 1 |
| **Tổng** | **110** |

Trang dài nhất: `graph-nexus-timeline-js-api` (~6.400 từ) / ngắn nhất: `examples-teammessages` (~20 từ) · Số cặp gần trùng: **16 cặp** (Jaccard trên 5-shingle > 0,5) — tất cả đều là cặp `timeline-js` ↔ `timeline-react` cùng tên trang, cặp giống nhất `handling-time` (0,98) · Top symbol: `Chart.load` (xuất hiện ở 12 trang), tiếp theo `Chart.layout` (10), `Chart.foreground` (8)

**Nhận xét.** 
Gần một nửa corpus (45/110 trang) là hai bản song song của cùng bộ tài liệu Timeline cho JS và React, gần như trùng nhau về nội dung (ví dụ hai trang handling-time chỉ khác tên API) — chunk-level retrieval dễ trả về phiên bản sai framework hoặc trộn lẫn cả hai, và hai bản có thể lệch nhau tạo thành nguồn "mâu thuẫn" giả. 

Các trang dài nhất là tài liệu API tham chiếu (hơn 6000 từ), lớn hơn nhiều so với kích thước một chunk, nên một chunk đơn lẻ hiếm khi chứa đủ ngữ cảnh cho câu hỏi về API. 

Cùng một symbol (`Chart.load` ở 12 trang) được nhắc rải rác trên nhiều trang, nên thông tin cho một câu hỏi thường nằm tản ra nhiều chunk.

## 2. Chunking, BM25, flat RAG

Số liệu chunking (`python -m kb.chunking`, corpus 110 trang): `fixed` → **499 chunks** (median 1200, max 1200 ký tự); `heading` → **813 chunks** (median 389, max 1999 ký tự).

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| q01 — kiểm tra hỗ trợ WebGL | `graph-nexus-integrations-webgl` | ✓ | ✓ |
| q04 — bố trí node mặc định trong combo | `graph-nexus-basics-combos`, `graph-nexus-basics-layout-basics` | ✓ | ✓ |
| q06 — self links có ảnh hưởng PageRank? | `graph-nexus-features-self-links`, `graph-nexus-features-graph-centrality` | ✓ | ✓ |
| q07 — centrality nào tính hướng liên kết | `graph-nexus-features-graph-centrality` | ✓ | ✓ |
| q11 — PDF export cần thư viện ngoài? | `graph-nexus-features-pdf-export`, `graph-nexus-about-security`, `graph-nexus-integrations-third-party-libraries` | ✓ | ✓ |
| q24 — giá license Nexus | (không có — unanswerable) | – | – |

*(k = 6, cả hai chiến lược; – = không có gold page để đối chiếu)*

Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?

-> BM25 chỉ khớp theo từ khóa, nên breadcrumb đưa cấu trúc phân cấp tài liệu (Title > H2 > H3) vào đầu mỗi chunk, giúp query khớp không chỉ nội dung trực tiếp mà cả ngữ cảnh rộng hơn. Bên cạnh đó, tokenizer tự động chuẩn hóa camelCase, ví dụ setMapMode thành set map mode và setmapmode, giúp các query sử dụng setMapMode hoặc set map mode đều có thể tìm thấy cùng một tài liệu.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q05 — self links mặc định & cách ẩn | 2 | `search(câu hỏi)` → `search("hide self links")` → bước 2 lặp lại **y nguyên** arg bước 1 → không thêm chunk mới | *stuck*: hành động không thêm bằng chứng mới; generator vẫn trả lời đúng từ evidence (bất chấp `sufficient=false`) |
| q23 — vì sao combos tăng tốc | 2 | `search(câu hỏi)` → `search("combos performance")` → judge xác nhận `sufficient=true` | judge chọn `answer` ở bước 2; trả lời đúng, dẫn nguồn `graph-nexus-about-performance` |
| q24 — giá license Nexus | 2 | `search(câu hỏi)` → `search("commercial Nexus license pricing")` — hai query đều không tìm được bằng chứng về license | không còn hành động hữu ích; **abstain đúng** ("The documentation does not cover this") |
| q10 — 3D view + map mode (thêm) | 1 | `search("3D view map mode compatibility")` → search trả về đúng 4 chunk trùng lần đầu → `added=0` | *stuck*: hành động không thêm bằng chứng mới; agent từ chối trả lời dù đáp án ("map mode is always 2D, `view3d` is ignored") nằm trong trang `graph-nexus-features-3d-view` đã có trong evidence — false negative |

*Lưu ý: trong các run này judge chưa từng dùng `follow_links` và có lần lặp lại hành động cũ (q05 bước 2) dù prompt cấm — cơ chế phát hiện stuck (`added=0`) là thứ cứu vòng lặp, không phải kỷ luật của judge.*

**Nhận xét.** 
- Judge thiếu kỷ luật: ở q05 bước 2 nó lặp lại đúng hành động cũ (search("hide self links")) dù prompt cấm rõ.
- Abstain đúng nơi nên từ chối (q24) nhưng từ chối oan nơi có đáp án (q10).
- Không lần nào dùng follow_links.

Agentic tốn thêm bao nhiêu lời gọi LLM / token so với flat?

flat:   alls=1, in=1103, out=47

agentic:    calls=2, in=1547, out=49

**Nhận xét:**
chi phí tốn thêm cho Agentic không bao nhiêu so với flat. chi phí biên thấp vì judge dùng tier fast, nhưng tăng theo số bước; với câu unanswerable agent tiêu token rồi vẫn abstain

## 4. Compiled wiki

- Dòng `CONFLICT:` tìm được (trích nguyên văn) và kết quả kiểm tra trên trang gốc:

  > **export**: CONFLICT: It is stated that PDF export uses PDFKit, which is an external library [graph-nexus-integrations-third-party-libraries], whereas it is also claimed that no additional installation is required for PDF export since the PDF writer is built into Nexus [graph-nexus-features-pdf-export].

  Kiểm chứng trên trang gốc: mâu thuẫn **có thật**. `graph-nexus-features-pdf-export.md` (mục Dependencies) viết *"None. The PDF writer is built into Nexus, so there is nothing extra to install"*, trong khi `graph-nexus-integrations-third-party-libraries.md:25` ghi *"PDF export uses PDFKit and can also use SVG-to-PDFKit"*, và `graph-nexus-installing-upgrading.md:74` liệt kê `pdfkit.standalone.cjs` với chú thích *"Required for PDF export"*. Hai trang nói về cùng một chủ đề nhưng đứng ở hai góc (tính năng vs. danh sách phụ thuộc) nên flat retrieval dễ chỉ thấy một phía.
- Chi phí index wiki (`out/index_costs.json`): **22 lời gọi** (chỉ 22 call compile strong — 110 call enrich fast đã được dùng lại từ LLM cache của lần chạy trước), **65.398 token vào / 10.916 token ra**, ~$0.24, ~103 giây. Wiki đầy đủ: 22 chủ đề, **16 trang near-duplicate** (khớp đúng 16 cặp `timeline-js` ↔ `timeline-react` ở mục 1), **16 dòng CONFLICT** trong `_lint.md`.
- Hỏi thử qua wiki (`--ask "Does PDF export need a third-party library?"`): câu trả lời **chỉ ra mâu thuẫn và trích cả hai phía** kèm nguồn — đúng hành vi rubric yêu cầu với câu conflict (q11), điều mà flat retrieval một lần khó làm được vì hai trang nằm cách xa nhau trong top-k.

## 5. Knowledge graph

| Loại quan hệ | Số lượng | Lớp |
|---|---|---|
| `MENTIONED_IN` | 1329 | derived |
| `RELATED` | 1080 | derived |
| `MENTIONS` | 434 | deterministic |
| `MEMBER_OF` | 434 | deterministic |
| `LINKS_TO` | 347 | deterministic |
| `CONFIGURED_BY` | 338 | llm |
| `PART_OF` | 316 | llm |
| `REQUIRES` | 171 | llm |
| `IN_SECTION` | 110 | deterministic |
| `DEFAULT_IS` | 110 | llm |
| `NEXT` | 95 | deterministic |
| `ALTERNATIVE_TO` | 38 | llm |
| `INCOMPATIBLE_WITH` | 34 | llm |
| `REPLACED_BY` | 25 | llm |
| `IGNORES` | 18 | llm |
| **Tổng** | **4879 cạnh / 1148 node** | |

*Node: 110 `Page` + 11 `Section` đến từ lớp deterministic; 266 `Symbol` từ metadata của trang (lớp LLM **tái sử dụng** node Symbol khi tên trùng thay vì tạo mới); các loại còn lại (`Option` 191, `Feature` 179, `Value` 99, `Method` 91, `Component` 78, `Library` 57, `Mode` 29, `Event` 25, `Object` 12) là head/tail của các triple LLM. Chi phí build: 110 call strong, 139.053 token vào / 66.110 token ra, ~$0.94.*

- Tỉ lệ triple bị loại: sai ontology …%, sai evidence …%. *(chưa đo được — `triples.jsonl` chỉ lưu triple được chấp nhận, bộ lọc không ghi lại số bị loại; xem ghi chú cách đo bên dưới)*
- 3 triple hữu ích nhất (đều kiểm chứng evidence là trích dẫn nguyên văn):
  1. `Alpha feature —INCOMPATIBLE_WITH→ production environment` [graph-nexus-about-alpha-beta-features] — nắm đúng quy tắc nghiệp vụ quan trọng (không deploy alpha lên production), hữu ích cho câu hỏi kiểu q17.
  2. `Custom shaped nodes —CONFIGURED_BY→ borderRadius` [examples-advancednodestyles] — triple chính xác, kết nối tính năng với option cụ thể.
  3. `Alpha feature —REPLACED_BY→ Beta feature` [graph-nexus-about-alpha-beta-features] — mô hình hoá vòng đời alpha → beta, phục vụ câu hỏi về deprecation (q18).
- 1 triple sai lọt qua bộ lọc: `Nexus (Library) —REQUIRES→ JavaScript events (Event)` [graph-nexus-about-accessibility]. Evidence của nó là trích dẫn nguyên văn (*"You can attach to Nexus or JavaScript events to create more shortcuts"*) nên vượt qua `evidence_ok`, nhưng **ngữ nghĩa sai**: Nexus không *bắt buộc* JavaScript events — người dùng *có thể gắn* sự kiện vào Nexus. Nguyên nhân lọt: bộ lọc chỉ kiểm tra trùng lặp từ vựng (từ hơn 70% từ của evidence xuất hiện trong trang), không kiểm tra tính đúng đắn của quan hệ (dù evidence đúng không cứu được relation sai)

## 6. GraphRAG

- q11: trang nào lọt vào subgraph? So với top-6 của flat: hybrid trả về **2/3 trang gold** (`graph-nexus-integrations-third-party-libraries`, `graph-nexus-about-security`) — **thiếu `graph-nexus-features-pdf-export`**, trang mà flat (mục 2) có trong top-6. Subgraph: 300 node / 679 cạnh; seeds gồm `ent:pdf export` (đúng) nhưng cũng có `ent:nexus` — một node hub. Hệ quả thấy ngay: câu trả lời **chọn một phía của mâu thuẫn** ("Yes, PDF export requires PDFKit") thay vì nêu cả hai phía như wiki đã làm (mục 4) — vì phía "built into Nexus, nothing to install" nằm trong trang bị bỏ sót. Judge sẽ chấm câu này 0.5 (đúng một phía của conflict), thấp hơn wiki.
- Bỏ hub cut-off thì sao: đặt tạm `HUB_DEGREE = 10**9` (mọi node đều được đi xuyên qua). Subgraph **q10: 343 → 819 node** (từ ~30% lên **~71%** cả graph), 917 → 2728 cạnh; **q11: 300 → 534 node**, 679 → 1945 cạnh. Cả hai câu trả lời **không đổi chất lượng** (q10 vẫn đúng, q11 vẫn chọn một phía) — nhờ lớp verbalize chỉ giữ `MAX_FACTS = 40` nên nhiễu phần lớn bị chặn ở bước tổng hợp. Kết luận: cut-off không cứu được chất lượng câu trả lời trên corpus này, nhưng giữ subgraph **tập trung** (~3 lần nhỏ hơn) — tương đương ít ngữ cảnh thừa và ít rủi ro khi câu hỏi khó hơn; đáng thử siết ngưỡng thay vì bỏ hẳn. *(Đã revert về 40; xác nhận subgraph q10 về đúng 343 node / 917 cạnh.)*
- *(thêm)* **q10 — "Can I use the 3D view together with map mode?"**: trả lời **đúng** ("map mode is always 2D, `view3d` is ignored") với cả `graph` lẫn `--hybrid`; seeds gồm `ent:map mode`, `ent:3d view` (chính xác) nhưng cũng có seed nhiễu (`ent:mode`, `ent:view`, `page:site`, `page:examples`). Subgraph thu được **343 node / 917 cạnh** — tức ~30% graph và ~19% số cạnh trong một lần mở rộng: bộ lọc hub (`HUB_DEGREE = 40`) và 2 hop vẫn cho vùng mở rộng rất rộng. So với agentic **từ chối oan** cùng câu này (mục 3): GraphRAG cứu được nhờ cạnh `INCOMPATIBLE_WITH` nối trực tiếp hai khái niệm, không phụ thuộc việc search có đưa đúng chunk vào top-k hay không.

## 7. Benchmark

Dán bảng chính từ `out/benchmark.md` (25 câu, generator = `gpt-4o`, judge cùng model — giá 2/10 USD per 1M token strong, 0.1/0.5 fast):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 24% | 0% | 2.40 | 1.0 | 52 / 87 | 0.0010 | 0 |
| flat | 84% | 93% | 2.19 | 1.0 | 1000 / 58 | 0.0026 | 0 |
| agentic | 90% | 92% | 3.45 | 2.2 | 1853 / 93 | 0.0022 | 0 |
| wiki | 62% | 84% | 1.43 | 1.0 | 938 / 31 | 0.0022 | 0 |
| graph | 78% | 30% | 1.56 | 1.0 | 1688 / 46 | 0.0038 | 0 |
| hybrid | **92%** | **94%** | 1.89 | 1.0 | 2117 / 65 | 0.0049 | 0 |

1. **Hệ thống thắng theo loại câu** (bảng accuracy by type trong `out/benchmark.md`): `hybrid` thắng multi_hop (100% — BM25 chunk + graph facts phủ cả hai phía), `agentic` thắng aggregation (100% — vòng lặp search thêm được các thực thể cần liệt kê) và single_hop (96%), `wiki` là hệ thống **duy nhất** đạt 100% ở conflict (q11 = 1.0, mọi hệ khác 0.5 — wiki là hệ thống duy nhất chủ động gom cả hai phía mâu thuẫn, đúng phân tích mục 4). flat/agentic/wiki/hybrid đồng hạng cross_component (100%).
2. **Recall KHÔNG giải thích hết accuracy — và có hai chiều ngược nhau:**
   - *Recall cao vẫn sai*: flat q06 (multi_hop) recall = 1.0 nhưng score = 0.0 — cả hai trang gold đều vào top-6 chunk, nhưng generator không nối được thông tin giữa hai chunk. Wiki còn điển hình hơn: q07, q21, q22 recall = 1.0 mà score = 0.0 — wiki recall 84% nhưng accuracy chỉ 62% vì bản tóm tắt chủ đề **mất chi tiết** (đúng đặc điểm corpus mục 1: trang API dài 6.000+ từ, tóm lại còn khung).
   - *Recall 0 vẫn đúng*: graph recall chung chỉ **30%** nhưng accuracy 78% — vì GraphRAG đưa vào context các **fact trích từ trang**, không đưa nguyên trang, nên `pages` (nơi recall đo) không phản ánh nguồn tri thức thật của nó; graph q11 recall = 0.0 mà vẫn được 0.5 điểm.
3. **Điểm hoà vốn**: wiki index tốn $0.24, đổi lại mỗi câu hỏi rẻ hơn flat $0.0026 − $0.0022 = $0.0004 → hoà vốn sau **600 câu hỏi**. Graph index tốn $0.9392 và mỗi câu **đắt hơn** flat ($0.0038 vs $0.0026) → **không bao giờ hoà vốn về chi phí LLM thuần** — giá trị của nó phải tính bằng accuracy trên loại câu flat yếu (q18: graph 1.0, flat 0.0), chứ không phải bằng tiền token. Hybrid đắt nhất mỗi câu ($0.0049) nhưng cũng chính xác nhất (92%).
4. Kiểm tra tay 5 câu: đồng ý với Judge ở 4/5 trường hợp sau khi xem lại kết quả Q07. Câu trả lời ở Q07 đã có 2/3 ý quan trọng, phù hợp với tiêu chí thiếu một số thông tin thì được 0.5 điểm của JUDGE_SYSTEM. Tuy nhiên, tôi chưa đồng ý với kết quả Q18 khi tôi chấm 0.5 nhưng Judge chấm 0.0. Câu trả lời có viết "until the next major release", trong khi tài liệu gốc nói "only become unsupported in a future major release". Dù cách diễn đạt chưa hoàn toàn chính xác, tôi cho rằng câu trả lời vẫn đúng được 1/3 ý chính nên xứng đáng nhận 0.5 điểm. Ngoài ra, việc Judge và Generator cùng sử dụng GPT-4o có thể tạo ra sự thiên lệch trong đánh giá. Model có xu hướng đánh giá cao những câu trả lời có văn phong và cấu trúc giống cách nó thường tạo ra. Ngoài ra, câu trả lời dài và trôi chảy đôi khi được chấm cao hơn câu ngắn gọn, dù cả hai có lượng thông tin chính xác như nhau.

Giới hạn của kết quả (cỡ mẫu, số lần chạy, giá token có thật hay placeholder): Cỡ mẫu chỉ có 25 câu hỏi và mỗi hệ thống chỉ chạy một lần, nên chưa đủ dữ liệu để đánh giá độ ổn định; chỉ một câu trả lời sai cũng có thể làm điểm trung bình thay đổi 4%. Ngoài ra, Judge và Generator cùng sử dụng GPT-4o nên có thể xuất hiện thiên lệch trong chấm điểm. Chi phí token được tính theo giá thực tế, nhưng bộ dữ liệu chỉ là corpus giả lập 110 trang, đơn giản hơn nhiều so với tài liệu thực tế và ít yếu tố gây nhiễu.

## 8. Khuyến nghị

Với một bộ tài liệu SDK thật của công ty, tôi sẽ ưu tiên chọn Hybrid dù chi phí cao nhất ($0.0049/query và $0.94 cho indexing một lần) vì khả năng tìm kiếm tốt hơn. Tuy nhiên, nếu phần lớn câu hỏi chỉ cần tìm thông tin trực tiếp (single-hop), Flat cũng là lựa chọn hợp lý với độ chính xác 84% và chi phí thấp hơn ($0.0026/query). Ngược lại, nếu tài liệu công ty thường có thông tin mâu thuẫn giữa các nguồn, tôi sẽ cân nhắc Wiki. Lý do là Wiki là hệ thống duy nhất có khả năng phát hiện những mâu thuẫn này. Nhìn chung, lựa chọn cuối cùng nên phụ thuộc vào đặc điểm tài liệu và nhu cầu sử dụng thực tế của công ty.
