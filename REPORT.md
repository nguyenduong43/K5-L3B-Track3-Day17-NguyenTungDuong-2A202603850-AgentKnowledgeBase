# Báo cáo Lab Day 17 — Agent Knowledge Base

> Sao chép tệp này thành `REPORT.md` ở gốc repo. Tối đa 4 trang. Mỗi nhận định nên dẫn về một con số hoặc một câu hỏi cụ thể (`q11`, `q14`…).

**Họ tên:** Nguyễn Tùng Dương  · **MSSV:** 2A202603850 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=openai/gpt-4.1-mini`, `MODEL_FAST=openai/gpt-4.1-nano`

## 0. Đọc repo (mục 0.1)

1. **Tính công bằng của benchmark & cộng dồn token đa luồng (`kb/llm.py`):**
   - Cả 6 hệ thống đều gọi chung hàm `llm.chat()` với cùng provider, cùng model (`MODEL_STRONG` / `MODEL_FAST`) và cùng `max_tokens`; chỉ khác phần *context* truyền vào. Ngay cả khi cache hit (`out/cache/llm_cache.jsonl`), `chat()` vẫn cộng lại thời gian `sec` và số token gốc đã ghi lần đầu để latency và chi phí luôn so sánh công bằng.
   - Mỗi thread giữ một bộ đếm `Usage` riêng qua `threading.local()` (`_local.usage`). Trong `imap()`/`pmap()`, khi worker xử lý xong 1 mục, `finally` lấy `child = reset_usage()` rồi dùng `_lock` gọi `_merge(parent, child)` để cộng dồn token, số lần gọi và latency về bộ đếm của thread cha (`parent`).
2. **Metadata của một trang `data/raw/*.md` (`kb/crawl.py`):**
   - Gồm 7 trường trong front-matter: `url`, `title`, `section`, `prev`, `next`, `links`, `symbols` (khi `read_page()` đọc lên bổ sung `slug` và `markdown`).
   - Ứng dụng ở các phần sau: `links` dùng cho tool `follow_links` (Part 3 — Agentic RAG) và cạnh `LINKS_TO` (Part 5); `prev`/`next` dùng tạo cạnh tuần tự `NEXT` (Part 5); `symbols` tạo node `sym:`/`obj:` và cạnh `MENTIONS`/`MEMBER_OF` ở lớp deterministic (Part 5), làm cơ sở cho cạnh `RELATED` ở lớp derived.
3. **Các loại câu hỏi trong `data/questions.json` (25 câu) & dự đoán:**
   - Gồm 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1).
   - Dự đoán `flat` RAG sẽ thua rõ ở `multi_hop`, `cross_component`, `conflict` và `aggregation` (do 1 lượt top-k khó gom đủ nhiều trang không trùng từ khoá trực tiếp hoặc gom đủ 2 phía mâu thuẫn), và có nguy cơ ảo giác ở `unanswerable` nếu không kiểm tra độ đủ ngữ cảnh.

## 1. Khám phá corpus

| Section | Số trang |
|---|---:|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |
| **Tổng cộng** | **110** |

Trang dài nhất / ngắn nhất: dài nhất `graph-nexus-timeline-js-api` (41.246 ký tự, 6.357 từ; kế tiếp `graph-nexus-timeline-react-api` 34.757 ký tự và `graph-nexus-api` 19.027 ký tự) / ngắn nhất `examples-teammessages` (105 ký tự, 19 từ) · Số cặp gần trùng (5-word shingle, Jaccard ≥ 0,5, khác section): **16 cặp** (toàn bộ giữa `timeline-js` và `timeline-react`, cao nhất `handling-time` 0,98 và `time-zones` 0,97) · Top symbol (trong 266 symbol duy nhất): `Chart.load` (12 trang), `Chart.layout` (10 trang), `Chart.foreground` (8 trang), `Chart.expand` / `Chart.setProperties` / `Graph.neighbours` / `Chart.merge` / `Chart.options` (6 trang).

Nhận xét: Corpus có **45/110 trang (~41%)** thuộc cặp song song `timeline-js`/`timeline-react` với 16 cặp gần trùng nhau, khiến truy hồi chunk-level top-k dễ bị chiếm chỗ bởi hai bản sao gần giống hệt nhau và đẩy các trang liên quan khác ra ngoài. Bên cạnh đó, độ dài trang chênh lệch gần 400 lần (105 vs 41.246 ký tự) làm các trang tham chiếu API bị cắt thành rất nhiều chunk dễ mất ngữ cảnh tiêu đề nếu cắt cố định. Cuối cùng, thông tin về cùng một API (`Chart.load`, `Chart.layout`) hoặc tính năng (như cấu hình/mâu thuẫn xuất PDF) nằm rải rác trên nhiều trang có liên kết chéo (347 internal links), vượt quá khả năng bao phủ của một lượt tìm kiếm top-k đơn lẻ.

## 2. Chunking, BM25, flat RAG

Thống kê chunk toàn corpus: `fixed` tạo **499 chunks** (trung vị 1.200 ký tự, tối đa 1.200), `heading` tạo **811 chunks** (trung vị 388 ký tự, tối đa 3.577). Trên toàn bộ 23 câu hỏi có đáp án (top-6), `heading` đưa đủ toàn bộ gold pages vào top-6 ở **20/23 câu**, cao hơn `fixed` (**19/23 câu**). So sánh chi tiết trên 6 câu đại diện:

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| `q01` (single_hop — WebGL support) | `graph-nexus-integrations-webgl` | 1/1 (rank 1) | 1/1 (rank 1) |
| `q09` (cross_component — combos + map mode) | `basics-map-mode`, `basics-combos` | 1/2 (rank 2, –) | 1/2 (rank 1, –) |
| `q10` (cross_component — 3D view + map mode) | `features-3d-view`, `basics-map-mode` | 1/2 (rank 3, –) | 1/2 (rank 1, –) |
| `q11` (conflict — PDF third-party library) | `features-pdf-export`, `about-security`, `integrations-third-party-libraries` | **2/3** (–, rank 2, 3) | **3/3** (rank 6, 2, 1) |
| `q18` (multi_hop — deprecation + upgrading) | `about-deprecation-process`, `installing-upgrading` | 1/2 (rank 2, –) | 1/2 (rank 4, –) |
| `q22` (single_hop — `getAggregateInfo`) | `features-aggregate-links` | 1/1 (rank 1) | 1/1 (rank 1) |

- **Vì sao breadcrumb giúp BM25:** Các mục con trong tài liệu kỹ thuật thường ngắn và không lặp lại tên trang/chủ đề cha (ví dụ mục `Dependencies` trong `PDF Export` chỉ viết *"None. The PDF writer is built into Nexus..."*, không nhắc lại từ "PDF export" hay "dependencies" nhiều lần). Gắn breadcrumb `PDF Export > Dependencies` vào đầu mỗi chunk giúp BM25 khớp được cả truy vấn chứa tên tính năng lẫn tên mục, đồng thời chunk ngắn gọn hơn (trung vị 388 vs 1.200 ký tự) nên được lợi từ hệ số chuẩn hoá độ dài tài liệu (`b = 0.75`) trong BM25 — giúp `q11` kéo được cả 3/3 trang gold vào top-6.
- **Vì sao tokenizer tách `camelCase` và dấu chấm giúp BM25:** Tài liệu SDK viết định danh liền nhau như `GraphNexus.webGLSupport()` hay `chart.getAggregateInfo()`, trong khi người dùng có thể hỏi bằng ngôn ngữ tự nhiên ("WebGL support", "aggregate info") hoặc gọi đúng tên hàm. Việc sinh đồng thời token nguyên bản, các phần sau dấu chấm và các từ tách theo `camelCase` (`webglsupport` → `web`, `gl`, `support`) giúp BM25 khớp chính xác cả hai kiểu truy vấn mà không cần embedding.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---:|---|---|
| `q01` (dừng ngay bước 1) | 1 | `answer(...)` | Đủ ngữ cảnh ngay sau search ban đầu (`sufficient=True`) |
| `q17` (nhiều bước — multi_hop) | 2 | `search("beta features safety in production")` [+2] → `answer(...)` | Đủ ngữ cảnh sau bước search bổ sung (`sufficient=True`); *(model fast `gpt-4.1-nano` ưu tiên `search` mới thay vì `follow_links`)* |
| `q24` (unanswerable) | 2 | `search("Nexus license pricing")` [+3] → `search("Nexus commercial license pricing")` [+0] | Kẹt — bước 2 không thêm bằng chứng mới (`sufficient=False`), generator trả `"The documentation does not cover this."` |
| `q25` (unanswerable — thêm đối chiếu) | 3 | `search("Nexus Svelte implementation")` [+4] → `search("Nexus in Svelte")` [+3] → `search("install Nexus in Svelte application")` [+0] | Kẹt — bước 3 không thêm bằng chứng mới (`sufficient=False`) |

**Chi phí so với `flat` (đo trên 7 câu `q01, q09, q10, q11, q18, q24, q25`):**
- `flat` luôn tốn **1 lời gọi LLM** (`MODEL_STRONG`), trung bình **969 token vào / 54 token ra** (\$0,00047/câu).
- `agentic` tốn trung bình **2,6 lời gọi LLM** (thêm 1–3 lần gọi judge bằng `MODEL_FAST`), trung bình **2.409 token vào / 139 token ra** (~2,5× tổng token), chi phí trung bình **\$0,00063/câu** (~1,34× `flat` nhờ judge dùng tầng `fast` rẻ hơn 4×). Chi phí phình mạnh nhất ở câu `unanswerable` do agent thử tìm nhiều vòng trước khi chịu dừng (ví dụ `q25`: 4 calls, 5.196 token vào, đắt gấp 3,5× `flat`).

## 4. Compiled wiki

- **Dòng `CONFLICT:` tìm được** (trong `data/wiki/dependencies-security.md`, dòng 46):
  > `CONFLICT: PDF export requires PDFKit [graph-nexus-about-security] vs PDF export needs no dependency [graph-nexus-features-pdf-export].`
  - *(Ngoài ra wiki còn gắn cờ `CONFLICT:` ở `accessibility.md` về hỗ trợ bàn phím của Timeline và `versions-upgrading.md` về hỗ trợ tính năng alpha.)*
  - **Kiểm chứng trên trang gốc:** Mâu thuẫn là **có thật trong corpus**:
    - `data/raw/graph-nexus-features-pdf-export.md` (mục *Dependencies*): *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."*
    - `data/raw/graph-nexus-about-security.md` (chú thích `*`): *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."*
    - `data/raw/graph-nexus-integrations-third-party-libraries.md` (mục *Runtime dependencies*): *"Two optional features require additional libraries: ... PDF export uses PDFKit and can also use SVG-to-PDFKit."*
  - Khi chạy `python -m kb.compile_wiki --ask "Does PDF export need a third-party library?"`, hệ thống truy hồi `wiki:dependencies-security` + `wiki:export` và chỉ rõ cả hai phía mâu thuẫn kèm trích dẫn nguồn.
- **Chi phí index wiki (`out/index_costs.json`):** **132 lời gọi LLM** (110 fast `page_notes` + 22 strong `compile_topic`, phát hiện 16 trang gần trùng), **184.314 token vào / 45.679 token ra**, tổng thời gian LLM 572,9s, chi phí một lần **\$0,0805**.

## 5. Knowledge graph

Tổng đồ thị đầy đủ (`out/graph.json`): **1.421 nodes / 4.217 cạnh** (chi phí xây dựng từ `out/index_costs.json`: **110 lời gọi `MODEL_STRONG`**, 113.602 token vào / 72.184 token ra, 1.104,0s, **\$0,1609**; bản `--no-llm` chỉ có 398 nodes / 1.398 cạnh).

| Lớp | Loại node / quan hệ | Số lượng |
|---|---|---:|
| **deterministic** (1.242 cạnh) | Nodes: `Symbol` (266), `Page` (110), `Section` (11), `Object` (11) | 398 nodes |
| `deterministic` | `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) | 1.242 cạnh |
| **llm** (1.009 cạnh) | Nodes thực thể mới: `Feature` (293), `Option` (274), `Value` (192), `Method` (100), `Library` (53), `Component` (42), `Event` (38), `Mode` (31) | 1.023 nodes |
| `llm` | `CONFIGURED_BY` (376), `REQUIRES` (214), `PART_OF` (164), `DEFAULT_IS` (119), `IGNORES` (59), `ALTERNATIVE_TO` (46), `INCOMPATIBLE_WITH` (20), `REPLACED_BY` (11) | 1.009 cạnh |
| **derived** (1.966 cạnh) | `MENTIONED_IN` (1.416), `RELATED` (550) | 1.966 cạnh |

- **Tỉ lệ triple bị loại (trên 1.047 triple thô từ LLM → giữ lại 1.009 = 96,4%):**
  - Sai ontology (`relation` ngoài `RELATIONS`, như `USED_FOR`, `REMOVED_BY`, `RECOMMENDED_FOR`, `IGNORE`): **29/1.047 (2,8%)**; rỗng/self-loop: **2/1.047 (0,2%)**.
  - Sai evidence (`evidence_ok == False`): **7/1.047 (0,7%)**.
- **3 triple hữu ích nhất:**
  1. `3D View -[INCOMPATIBLE_WITH]-> map mode` `[graph-nexus-features-3d-view]` (*"Map mode is always 2D: view3d is ignored while a map is shown"*) — nối trực tiếp 2 component cho câu cross-component `q10`.
  2. `PDF export -[REQUIRES]-> PDFKit` `[graph-nexus-about-security]` (*"Using PDF chart export requires importing PDFKit... as third-party plugins."*) — bắc cầu khái niệm `PDF export` tới trang `security` để lộ mâu thuẫn ở `q11`.
  3. `text in PDF -[INCOMPATIBLE_WITH]-> characters outside Latin-1` `[graph-nexus-features-pdf-export]` (*"Characters outside Latin-1 ... are written as '?'"*) — nén gọn ràng buộc kỹ thuật cho câu `q12`.
- **1 triple sai lọt qua bộ lọc, và vì sao lọt:**
  - `map mode -[DEFAULT_IS]-> network mode` `[graph-nexus-basics-map-mode]` (*"Nexus starts in network mode by default."*): sai ngữ nghĩa vì `network mode` là chế độ mặc định của toàn **Nexus**, không phải giá trị mặc định của `map mode`. Triple vẫn lọt lưới vì `DEFAULT_IS` thuộc ontology hợp lệ và câu `evidence` tồn tại nguyên văn 100% trên trang — bộ lọc `evidence_ok` chỉ kiểm tra chuỗi trích dẫn có xuất hiện trong trang chứ không xác minh quan hệ chủ–vị ngữ của triple có đúng với câu trích dẫn hay không.

## 6. GraphRAG

- **`q11` (mâu thuẫn PDF export) — subgraph vs top-6 của `flat`:**
  - Seeds khớp được: `ent:pdf export`, `ent:export`, `ent:nexus` + 3 trang BM25 (`third-party-libraries`, `about-security`, `basics-architecture`).
  - Subgraph (`hops=2`, `HUB_DEGREE=40`): **262 nodes / 469 cạnh**, chạm tới **57 trang**; top-6 trang được `textualize()` chọn gắn đoạn văn là: `about-security`, `features-pdf-export`, `basics-architecture`, `integrations-third-party-libraries`, `installing-graph-nexus-and-typescript`, `basics-loading-data` — chứa đủ **3/3 trang gold** (tương đương top-6 của `flat` heading, nhưng tìm được `features-pdf-export` nhờ bước nhảy đồ thị qua `ent:pdf export` dù trang này không nằm trong top-3 BM25 seed).
  - *Điểm đáng chú ý:* Dù đạt 100% gold-page recall, `graph` vẫn chọn một phía ("cần PDFKit") vì `textualize()` chỉ lấy **1 chunk BM25 cao nhất mỗi trang** nên chọn nhầm `PDF Export > Introduction` thay vì `PDF Export > Dependencies` (*"None. The PDF writer is built into Nexus..."*).
- **Ảnh hưởng khi bỏ hub cut-off (`HUB_DEGREE=40` → bỏ giới hạn):**
  - Số node phình từ **262 → 466 nodes (+78%)**, số cạnh từ **469 → 1.033 cạnh (+120%)**, số trang bị kéo vào tăng từ **57 → 95/110 trang (~86% toàn corpus)** do BFS đi xuyên qua các hub bậc cao (`ent:nexus`, `page:graph-nexus-api`…).
  - Chất lượng câu trả lời ở `q11` không cải thiện (thậm chí tăng rủi ro nhiễu làm các cạnh xa chủ đề lấn chỗ trong top `MAX_FACTS=40` và làm chậm duyệt đồ thị). Vì vậy hub cut-off là thiết yếu để giữ subgraph cục bộ và sạch.

## 7. Benchmark

Bảng chính từ `out/benchmark.md` (25 câu · generator & judge: `openai/gpt-4.1-mini`, fast: `openai/gpt-4.1-nano`; giá OpenRouter thật: strong `0,4 / 1,6`, fast `0,1 / 0,4` USD/1M tokens):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| `closed_book` | 36% | 0% | 2,12 | 1,0 | 52 / 50 | 0,0001 | 0 |
| `flat` | 96% | 93% | 2,74 | 1,0 | 1000 / 89 | 0,0005 | 0 |
| `agentic` | **98%** | 93% | 5,79 | 2,4 | 2184 / 164 | 0,0006 | 0 |
| `wiki` | 78% | 86% | 2,41 | 1,0 | 1688 / 80 | 0,0008 | 0 |
| `graph` | 92% | 86% | 2,85 | 1,0 | 2656 / 85 | 0,0012 | 0 |
| `hybrid` | 96% | **100%** | 2,66 | 1,0 | 2798 / 91 | 0,0013 | 0 |

Accuracy theo loại câu (`out/benchmark.md`): `single_hop` (13): `flat`/`agentic`/`graph`/`hybrid` cùng **100%**, `wiki` 81%, `closed_book` 31% · `multi_hop` (4): `flat`/`agentic`/`graph`/`hybrid` **100%**, `wiki` 88% · `cross_component` (3): `flat`/`agentic`/`wiki`/`hybrid` **100%**, `graph` 67% · `aggregation` (2): `agentic` **100%**, `flat`/`graph`/`hybrid` 75%, `wiki` 25% · `conflict` (1): `wiki` **100%**, 4 hệ thống RAG còn lại 50% · `unanswerable` (2): `flat`/`agentic`/`graph`/`hybrid` **100%**, `wiki` 50%. Chi phí index một lần: `wiki` **\$0,0805** (132 calls), `graph` **\$0,1609** (110 calls).

1. **Hệ thống thắng ở từng loại câu & nguyên nhân:**
   - **`agentic` thắng tổng thể (98%) và thắng nhóm `aggregation` (100% vs 75%):** Ở `q07` (các thước đo centrality dùng hướng liên kết), `flat` chỉ kéo được phần PageRank và EigenCentrality nên bỏ sót Betweenness (`0,5`), còn `agentic` kiểm tra đủ ngữ cảnh, tìm bổ sung thêm chunk trên trang `graph-centrality` và trả lời đủ cả 3 thước đo (`1,0`).
   - **`wiki` là hệ thống duy nhất thắng `conflict` (`q11`: 100% vs 50%):** Nhờ bước biên dịch ghép facts của `about-security` cạnh `features-pdf-export` thành dòng `CONFLICT:` rõ ràng trong `dependencies-security.md`, nên khi hỏi generator nêu đủ cả hai phía mâu thuẫn. Ngược lại, `wiki` thua mạnh ở câu hỏi chi tiết hẹp (`q08`, `q15`, `q21`: đều `0,0`) do nén mỗi trang còn ≤10 facts làm rơi chi tiết (ví dụ ngưỡng Leaflet `< 1.3.4`, tiêu cự camera 3D mặc định, danh sách ngôn ngữ WebGL không hỗ trợ).
   - **`flat` (heading + BM25) mạnh bất ngờ hơn dự đoán ở mục 0.1 (96%):** Đạt 100% trên cả `single_hop`, `multi_hop`, `cross_component`, `unanswerable` vì tài liệu SDK dùng thuật ngữ/API đặc thù và chunk theo heading + breadcrumb giữ ngữ cảnh gọn, đủ để 1 lượt BM25 khớp chính xác.
   - **`graph` (92%) thua ở `q14` (`0,0`, recall 0,5)** vì chỉ lấy được trang `timeline-react-migration` mà thiếu đoạn mở đầu trỏ sang `timeline-js-migration`, dẫn tới suy diễn sai rằng React khác JS thường; **`hybrid`** bù chunk BM25 nên đạt **100% gold-page recall** và khôi phục `q14` lên `1,0` (tổng 96%).

2. **Gold-page recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai:**
   - Recall chỉ là **điều kiện cần, chưa phải điều kiện đủ**. Có nhiều trường hợp đạt **recall = 100% nhưng điểm < 1,0**:
     - `wiki` có tới 4 ca (`q07=0,5`, `q08=0,0`, `q15=0,0`, `q21=0,0`): trang gold có được trích nguồn `[slug]` trong bài wiki, nhưng chi tiết cụ thể đã bị lược bỏ trong quá trình tóm tắt.
     - `flat`, `agentic`, `graph`, `hybrid` trên `q11` (`recall=1,0`, `score=0,5`): cả 3 trang gold đều có mặt (hoặc được nhắc), nhưng do chọn sai chunk mục con (như `graph` lấy `PDF Export > Introduction` thay vì `Dependencies`) hoặc các đoạn nói "cần PDFKit" áp đảo về độ nổi bật nên generator vẫn chọn một phía thay vì báo mâu thuẫn.
     - `flat`, `graph`, `hybrid` trên `q07` (`recall=1,0`, `score=0,5`): đã vào đúng trang `graph-centrality` nhưng chưa lấy đủ hết các mục con mô tả `Betweenness`.

3. **Điểm hoà vốn (break-even) của `wiki` và `graph`/`hybrid`:**
   - Công thức: $N_{\text{hoà vốn}} = \text{Cost}_{\text{index}} / (\text{Cost}_{\text{baseline}/q} - \text{Cost}_{\text{sys}/q})$.
   - So với `flat` (\$0,0005/câu, index \$0) và `agentic` (\$0,0006/câu, index \$0): cả `wiki` (\$0,0008/câu, index \$0,0805), `graph` (\$0,0012/câu, index \$0,1609) và `hybrid` (\$0,0013/câu, index \$0,1609) đều **tốn nhiều token đầu vào hơn ở mỗi câu hỏi** (1.688–2.798 vs 1.000 tokens của `flat`), nên $\Delta\text{Cost}/q < 0$ → **không bao giờ hoà vốn về chi phí truy vấn**. *(Ngay cả khi chỉ so `wiki` với `hybrid`, `wiki` rẻ hơn \$0,0005/câu nên cần `0,0805 / 0,0005 = 161` câu để bù chi phí index, nhưng accuracy lại thấp hơn 18 điểm %.)* Do đó, chi phí index chỉ đáng bỏ ra cho giá trị chất lượng đặc thù (như phát hiện mâu thuẫn ở `wiki`), không phải để tiết kiệm tiền API.

4. **Kiểm tra tay 5 câu của judge & thiên lệch (Zheng et al. 2023; Panickssery et al. 2024):**
   - Kiểm tra 5 cặp `(hệ thống, câu)` đối chiếu trực tiếp với `expected`:
     1. `flat | q07` (judge `0,5`): **Đồng ý** — thiếu `betweenness` có `directed:true`.
     2. `wiki | q11` (judge `1,0`): **Đồng ý** — nêu rõ mâu thuẫn cả 2 phía kèm trích nguồn.
     3. `graph | q14` (judge `0,0`): **Đồng ý** — khẳng định sai là React có khác biệt so với JS thường.
     4. `wiki | q25` (judge `0,0`): **Đồng ý** — bịa hướng dẫn cài cho Svelte thay vì từ chối.
     5. `closed_book | q09` (judge `1,0`): **Không đồng ý (nên là `0,5`)** — câu trả lời nêu đóng/mở lại combo nhưng **bỏ sót ý thứ 3 của đáp án chuẩn** (*"combos cannot be opened in map mode"*).
   - **Tỉ lệ đồng ý thủ công: 4/5 (80%).** Khi judge dùng chung model (`gpt-4.1-mini`) với generator, dễ xuất hiện *self-preference bias* (nới tay với cách diễn đạt quen thuộc của chính mình như ca `closed_book | q09` ở trên) và *verbosity bias* (ưu ái câu trả lời dài, trình bày mạch lạc dù thiếu ràng buộc phụ).

5. **Ý nghĩa thống kê — Bootstrap 95% CI (1.000 lần lấy mẫu lại có hoàn lại trên 25 câu, `seed=42`):**
   - `flat` vs `closed_book`: **+60,0 pp**, 95% CI **`[+44,0, +76,0]` pp** (có ý nghĩa thống kê).
   - `flat` vs `wiki`: **+18,0 pp**, 95% CI **`[+4,0, +32,0]` pp**; `agentic` vs `wiki`: **+20,0 pp**, 95% CI **`[+4,0, +34,0]` pp** (có ý nghĩa thống kê, không chứa 0).
   - `agentic` vs `flat`: **+2,0 pp**, 95% CI **`[+0,0, +6,0]` pp**; `flat` vs `graph`: **+4,0 pp**, 95% CI **`[+0,0, +12,0]` pp**; `hybrid` vs `flat`: **0,0 pp**, 95% CI **`[0,0, 0,0]` pp** — đều chứa 0 nên **chưa đủ bằng chứng thống kê** để khẳng định hơn thua giữa `flat`, `agentic`, `graph` và `hybrid` trên cỡ mẫu 25 câu (cần chênh lệch cỡ ~15–18 pp mới vượt qua nhiễu cỡ mẫu nhỏ).

**Giới hạn của kết quả:** Cỡ mẫu chỉ 25 câu (đặc biệt `conflict` chỉ có n=1, `aggregation` và `unanswerable` chỉ có n=2); chạy 1 lượt duy nhất (dù cache giúp tái lập); judge dùng chung model với generator; giá token là bảng giá thực tế trên OpenRouter tại thời điểm chạy (`gpt-4.1-mini` / `gpt-4.1-nano`) nhưng chưa bao gồm chi phí prompt caching hay chi phí cập nhật lại index khi tài liệu thay đổi.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` RAG (heading chunking + breadcrumb + BM25 tách `camelCase`) làm mặc định**, nâng cấp có điều kiện sang **`agentic` (sufficient-context)** cho các câu hỏi phức tạp, và dùng **compiled `wiki` làm công cụ lint định kỳ (CI/CD)** thay vì làm hệ thống hỏi đáp chính — vì số liệu benchmark chứng minh cấu trúc này đạt hiệu quả chi phí–chất lượng vượt trội."*

Cụ thể, `flat` đã đạt **96% accuracy**, latency thấp (2,74s), chi phí rẻ nhất (**\$0,0005/câu**) và **\$0 chi phí index**, không thua có ý nghĩa thống kê so với `agentic` (98%, CI chứa 0) hay `hybrid` (96%, đắt gấp 2,6× mỗi câu + \$0,1609 index). Khi gặp câu hỏi tổng hợp nhiều phần như `q07`, chỉ cần kích hoạt vòng lặp `agentic` với model fast để cải thiện độ đầy đủ mà vẫn giữ chi phí ở mức \$0,0006/câu. Riêng `wiki` tuy không nên thay thế chunk retrieval (do nén mất chi tiết nhỏ làm tụt accuracy xuống 78%), nhưng lại cực kỳ đáng giá (\$0,08/lần build) khi chạy tự động mỗi lần phát hành docs để phát hiện sớm tài liệu mâu thuẫn (như lỗi PDFKit ở `q11`) và các trang trùng lặp.
