# REVIEW-V2 — review độc lập (static, không chạy)

Ngày: 2026-12-29. Phạm vi: `notebooks/PaperBrief_V2.ipynb`, `score.py`,
`predict_v1.py`, `collect.py`; đối chiếu tĩnh với `src/paperbrief/core.py`,
`bundle.py`, `audit_tokens.py`, `dataset.py`. Không đọc dữ liệu, không sửa mã.

## A. Sai checkpoint

**A1 (nghiêm trọng) — `restore()` trả `None` âm thầm khi toàn bộ checkpoint hỏng → mất tiến trình.**
Cell `b3d9b781`: khi marker `step-*.sha256` tồn tại mà file `.pt` thiếu,
`sha(p)` ném `OSError` → `continue`. Nếu mọi checkpoint rơi vào trường hợp này,
điều kiện `if any(root.glob("step-*.pt"))` ở cuối hàm là false (không còn file .pt)
và hàm `return None` → train từ step 0, âm thầm bỏ mọi tiến trình đã có.
Hành vi đúng: có marker mà thiếu/hỏng `.pt` → raise.

**A2 — crash giữa chừng trên Kaggle không lưu được working dir.**
Chỉ run kết thúc bình thường mới có output để gắn làm Input cho phiên sau.
OOM/timeout → mất toàn bộ và train lại từ step 0. Snapshot hiện tại: step 1,
mỗi 5 step và cuối epoch (cell `8eca21f1`). Adapter r=8 nhỏ, nên cân nhắc
lưu mỗi step để giảm thiệt hại.

**A3 — `torch.load(weights_only=True)` với state tổ hợp cần xác nhận.**
State chứa optimizer state_dict, `torch.cuda.get_rng_state()`,
`random.getstate()` (tuple có None). Kiểu có vẻ được phép nhưng cần chạy thử
nạp một checkpoint thực trước khi tin hệ thống resume; nếu PyTorch trên Kaggle
từ chối, mọi checkpoint cũ đều không nạp được.

**A4 — `collect.py` cứng `step-000177` (dòng 38, 56–63).**
177 = ceil(472/(2·4))·3, ghép với hằng số của notebook (EPOCHS/BATCH/ACC/số data).
Đổi một trong các giá trị đó → pattern tải không khớp → lỗi khó hiểu. Số bước
cuối nên được sinh/ghim từ một nguồn duy nhất.

## B. Sai đánh giá

**B1 (nghiêm trọng) — nhánh RAG trùng chunk với baseline, không khử trùng.**
Cell `72a82f46`: `selected = base + rag`, với `base = [chunks[0], chunks[-1]]`
và `rag = retrieve(chunks, Q, k=2)`. Top-2 truy xuất thường chính là chunk
đầu/cuối → nhánh "rag" nhét lại chunk của nhánh "baseline". Bài ≤2 chunk:
rag ≈ baseline hoàn toàn; 1 chunk: rag = cùng chunk đó. Delta rag−vit5 trong
`score.py` do vậy bị kéo về 0 sai, đánh giá sai nhánh RAG. Cần loại base khỏi
kết quả truy xuất (top-k distinct ngoài base) và log tỷ lệ trùng theo bài.

**B2 — `predict_v1.py` dòng 55: `"eos": bool(y[0][-1] == 1)` cứng mã EOS là 1.**
Nếu `eos_token_id` của ViT5 không phải 1, thống kê `eos_failures.v1` trong
`score.py` (dòng 95) sai. Notebook cell 5 đã làm đúng kiểu (tìm
`tok.eos_token_id` trong output); predict_v1 lệch. Sửa dùng `tok.eos_token_id`.

**B3 — độ phủ input khác nhau giữa các phương pháp, ROUGE chưa chuẩn hóa.**
`extract4`/`ridge` (core.extractive, 3–5 câu theo ranker) thấy câu rải khắp body;
`vit5`/`rag` chỉ thấy ≤4 chunk (mỗi chunk tối đa 448 token); v1 sinh tối đa
192 token, v2 là 288. Hiệu ROUGE giữa các nhánh gồm cả phần do độ dài/phủ,
không chỉ do phương pháp — vi phạm giao kèo so sánh công bằng đã duyệt.
Report có `lengths` và `target_length` nhưng không có chỉ số phủ. Cần ghi rõ
giới hạn này trong metrics hoặc giới hạn extractive trên cùng vùng chunk.

**B4 — `eos_failures` trong `score.py` (dòng 91–94) phụ thuộc âm thầm vào k=2, base=2.**
`eos[-2]`, `eos[-1]` đúng với notebook hiện tại (4+2 phần), nhưng đổi k hoặc base
lệch vị trí; chỉ có kiểm `len(eos) >= 2`, không chặn được. Ghim độ dài vector
`eos` trong kết quả và kiểm bằng hash.

## C. Chạy hỏng trên Kaggle

**C1 — assert độ dài (cell `27df0ea7`) chặn cả run hợp lệ.**
`assert max(lengths) <= cap` áp cho cả target (cap 576). `bundle.py` chỉ cắt
`source` về ≤512, không cắt `target`; `dataset.py` cho phép target dài tới 2400
ký tự. Nếu có target >576 token → crash trước khi train, không có đường xử lý.
`audit_tokens.py` chỉ đếm số vượt trên v1, không ghim điều kiện cho pb2. Cần
ghim kiểm tra token này trước khi đóng gói, hoặc chấp nhận cut target.

**C2 — T4 không hỗ trợ bf16 → train fp32 im lặng (đúng nhưng chậm).**
`torch.cuda.is_bf16_supported()` = False trên T4, autocast tự tắt. Ghi nhận
để đặt kế hoạch thời gian chạy 12h.

**C3 — cell 1: `INPUT.rglob` có thể khớp trùng tên.**
Nếu người dùng gắn cả output cũ lẫn dataset mới, `rglob('pb2-train.json')`
trả về 2 file → `assert paths` vẫn qua nhưng lấy nhầm file (lấy `paths[0]`).
Đề xuất: assert đúng 1 file cho mỗi split.

## Đã xác nhận đúng (không cần sửa)

- Checkpoint: tmp + fsync + replace + marker `.pending`→replace; `key` ghim hash
  dữ liệu + cấu hình đầy đủ; snapshot đủ cả epoch boundary (59, 118, 177).
- `collect.py`: chuỗi kiểm best.txt ↔ results, history khớp, hash
  `step-000177`, tồn tại `adapter_model.safetensors`; `verified.json` không tự
  hash chính nó; seal test trong `score.py` chỉ mở test một lần.
- Nhãn test giữ ngoại tuyến: pb2-test không có `target`; `load("test",
  final=True)` chỉ chạy cục bộ; per-document predictions idempotent.
- Số đếm 472/59/531 (notebook) khớp 590 (bundle) = train+valid+test.
- gzip `mtime=0` → hash dữ liệu ổn định giữa các run; peft pin 0.18.0 khớp venv.
- Chồng lấn chunk `i=j-overlap` là đúng ngữ nghĩa (chunk kế bắt đầu giữa
  chunk trước), khớp với search.py.

## Ưu tiên đề xuất (không kèm sửa mã trong review này)

1. A1: raise khi marker có mà `.pt` hỏng/thiếu.
2. B1: khử trùng chunk RAG + log tỷ lệ trùng.
3. B2: sửa mã EOS token trong predict_v1.
4. A4/B4: ghim số bước cuối và độ dài vector `eos` vào lock chung.
5. C1: ghim điều kiện độ dài pb2 trước khi đóng gói.
