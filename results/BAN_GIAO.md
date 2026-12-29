# PaperBrief V2 • Bàn giao ngày 30/12/2026

Bản GitHub mô tả cả các tệp chỉ có trên máy riêng. Trên Kaggle cần gắn thêm ranker.json từ models/v2 dưới dạng Input riêng tư.

## Hướng dẫn tìm thư mục

Các đường dẫn dưới đây tính từ `D:\CV\paperbrief`. Khi mới mở dự án, đọc [README](../README.md) để chạy thử hoặc mở [notebook chính](../notebooks/PaperBrief.ipynb) để xem từng bước. Tệp [requirements.txt](../requirements.txt) liệt kê thư viện Python.

| Thư mục gốc | Chức năng | Khi nào cần mở |
|---|---|---|
| data/ | Dữ liệu bài báo, các tập đã chia và bản lưu trước khi dọn | Kiểm tra đầu vào hoặc chuẩn bị dữ liệu Kaggle |
| [docs/](../docs/) | Kế hoạch, tiêu chí kiểm tra và nhận xét kỹ thuật | Đọc [PLAN.md](../docs/PLAN.md), [quality.md](../docs/quality.md) hoặc [REVIEW-V2.md](../docs/REVIEW-V2.md). Bản kế hoạch ban đầu nằm trong `docs/superpowers/plans/` |
| models/ | Trọng số Ridge, adapter ViT5 và trạng thái huấn luyện | Chạy mô hình hoặc kiểm tra checkpoint |
| [notebooks/](../notebooks/) | Notebook chính gồm 20 mục | Học quy trình, xem biểu đồ, thử PDF/DOCX và so sánh kết quả |
| results/ | Tài liệu bàn giao, điểm số, gợi ý CV và tệp mẫu | Xem kết quả hoặc chuẩn bị demo |
| [src/](../src/) | Mã Python xử lý dữ liệu, huấn luyện, truy xuất và tóm tắt | Theo dõi cách một tài liệu được xử lý |
| [tests/](../tests/) | Kiểm thử dữ liệu, mô hình, checkpoint, notebook và chế độ so sánh | Kiểm tra sau khi thay đổi mã |
| web/ | API và giao diện web, có kho Git riêng | Chỉnh giao diện hoặc cách API nhận và trả kết quả |
| `.venv/` | Môi trường Python cục bộ | Dùng để chạy lệnh demo. Có thể tạo lại khi chuyển máy |
| `.git/` | Lịch sử và cấu hình Git của dự án gốc | Giữ lại khi cần chuyển nguyên kho. `web/.git/` quản lý lịch sử riêng của web |

### Dữ liệu và các phiên bản notebook

| Đường dẫn | Nội dung và lưu ý |
|---|---|
| data/cache/ | Văn bản nguồn dạng JSONL dùng để dựng bộ dữ liệu. Cần giữ để tái tạo thí nghiệm |
| data/v2/ | `train.json`, `valid.json`, `test.json` và thông tin chia đoạn. Giữ nhãn test trên máy riêng |
| data/v2/kaggle/ | Bộ đầu vào pb2 cho Kaggle. Tệp test ở đây đã bỏ nhãn. Notebook mới cần thêm `data/v2/valid.json` có đủ thân bài |
| data/v2/kernel/ | Notebook và cấu hình của lần chạy Kaggle V2 trước đây. Dùng để đối chiếu với lần train gốc. Mở `notebooks/PaperBrief.ipynb` khi làm việc với BGE-M3 |
| data/embeddings/v2/ | Chỉ mục FAISS từ vựng của V2 theo từng bài. Web hiện tạo chỉ mục BGE-M3 trong RAM cho từng tệp |
| data/archive/ | Bản sao trước khi dọn, gồm `before-cleanup.zip`, `legacy/` và `cache/`. Thư mục `legacy/notebooks/` chứa notebook cũ |

### Mô hình và checkpoint cần giữ

| Đường dẫn | Nội dung và lưu ý |
|---|---|
| models/v1/ | Bản đối chứng ViT5 V1, gồm `vit5-lora-v1/best-236/` và log cũ |
| models/v2/ | `ranker.json` chứa trọng số Ridge. `checkpoints/` lưu các mốc của bộ xếp hạng câu |
| models/v2/kaggle/ | Kết quả tải từ Kaggle, log và `verified.json` dùng để kiểm tra tính toàn vẹn khi nạp adapter |
| models/v2/kaggle/vit5-lora-v2/ | `best-59/`, `best-118/` và **`best-177/`** là các adapter theo từng mốc. Web dùng `best-177/`. Giữ cả `best.txt`, `history.json`, `step-000177.pt` và `step-000177.sha256` để kiểm tra và khôi phục trạng thái cuối |

**Khi chuyển máy**, sao lưu nguyên thư mục `models/` cùng mã nguồn, dữ liệu riêng và kết quả. ViT5 nền và BGE-M3 trên máy này nằm ngoài dự án, trong `%USERPROFILE%\.cache\huggingface\hub`. Nếu máy mới chạy ngoại tuyến, cần chuẩn bị sẵn cả hai model đúng phiên bản. Gói ZIP phục vụ CV chỉ chứa một phần dự án.

### Kết quả, mã nguồn và web

| Đường dẫn | Nội dung và lưu ý |
|---|---|
| results/details/ | Cấu hình khóa dữ liệu, kiểm tra checkpoint, dự đoán V1 trong `pred-v1/` và kết quả BGE-M3 trên validation |
| results/logs/ | Nhật ký huấn luyện, suy luận, kiểm thử và API theo từng lần chạy |
| results/samples/ | Bài báo PDF khoảng 1 MB, PDF ngắn và DOCX ngắn để thử web |
| [src/paperbrief/](../src/paperbrief/) | `demo.py` đọc tệp và đối chiếu nguồn, `inference.py` chạy ViT5, `semantic.py` tạo vector BGE-M3, `search.py` chia đoạn và giữ cách truy xuất cũ. `make_v2.py` tạo lại notebook và có thể ghi đè các chỉnh sửa trực tiếp |
| web/demo/ | `index.html` là giao diện so sánh mà web/demo_api.py phục vụ trên cổng 8786 |
| web/dist/ | Bản web tĩnh đóng gói cùng thư viện đọc PDF. Khi sửa giao diện so sánh cục bộ, mở `web/demo/index.html` |
| web/tests/ | Kiểm thử API web |
| `web/.openai/` | Cấu hình hosting của phần web |
| `src/paperbrief/__pycache__/`, `web/__pycache__/` | Bộ nhớ đệm mã Python, có thể tạo lại khi chạy |

## Notebook và RAG ngữ nghĩa

Mở `notebooks/PaperBrief.ipynb` từ thư mục gốc hoặc `notebooks`, chọn Python trong `.venv`. Mặc định `RESUME = False`, dùng adapter `best-177`. Trên Kaggle cần gắn bộ pb2, output V2 có thư mục vit5-lora-v2 và data/v2/valid.json riêng tư. Không tải nhãn test lên Kaggle.

Bản web dùng BGE-M3 ONNX 8-bit của Xenova, vector CLS 1.024 chiều chuẩn hóa L2 và FAISS top 2 theo từng tài liệu. Để chuẩn bị cache trên máy mới sau khi cài requirements.txt, chạy `.venv\Scripts\python -m src.paperbrief.semantic` khi có Internet. Máy này đã có cache. ViT5 và adapter vẫn dùng bản gốc. Với tối đa hai đoạn, cả hai nhánh sinh dùng cùng nguồn. CPU có thể mất hơn một phút cho RAG.

Bảng test, CV và gói ZIP cũ phản ánh phiên bản RAG từ vựng. Không gán điểm test đó cho BGE-M3. Điểm ROUGE-1/2/L trung bình trên 3 bài đầu của validation là 24,41 / 11,29 / 15,03 với BGE-M3 và 20,06 / 6,35 / 11,21 với RAG cũ. Xem `results/details/semantic-validation.json` để đối chiếu từng bài. Mẫu nhỏ chỉ dùng kiểm tra kỹ thuật. Chia đoạn theo chủ đề là ví dụ ở mục 13, không dùng trong bảng điểm.

**Kaggle đã hoàn tất huấn luyện và dự đoán.** Đã lưu adapter tốt nhất, checkpoint, kết quả từng bài và kiểm tra nạp lại. Mã nguồn ở D:\CV\paperbrief. Kết quả riêng ở D:\CV\paperbrief\results.

Mở bảng điểm · [Notebook](../notebooks/PaperBrief.ipynb) · [Kế hoạch](../docs/PLAN.md) · [Review độc lập](../docs/REVIEW-V2.md) · Kaggle riêng tư

## Kết quả test đã khóa

59 bài. Mỗi cột là F1 trung bình theo bài nhân 100. Chuẩn hóa NFC, chữ thường, lấy chuỗi ký tự từ Unicode, tách theo khoảng trắng và dấu câu. Với tiếng Việt, đơn vị này gần với âm tiết. ROUGE-L dùng dãy con chung dài nhất trên toàn văn bản. Điểm cao cho biết độ trùng với nhãn tác giả, chưa xác nhận tính đúng đắn của từng phát biểu.

| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Độ dài trung bình |
|---|---:|---:|---:|---:|
| Trích 4 câu theo tần suất | **42,68** | 18,58 | 20,17 | 175,6 |
| Ridge chọn tối đa 5 câu | 42,52 | **20,76** | **23,29** | 127,1 |
| ViT5 LoRA V1, best-236 | 33,16 | 14,10 | 18,34 | 130,8 |
| ViT5 LoRA V2, đầu và cuối bài | 24,38 | 9,75 | 15,36 | 89,9 |
| ViT5 LoRA V2, FAISS top 2 | 21,61 | 8,23 | 13,13 | 81,3 |

Nhãn trung bình dài 186,9 đơn vị. V1 nhận bản rút gọn cũ và sinh tối đa 192 token. Hai phương pháp trích câu xét toàn thân bài. So sánh giữa các hệ thống này mô tả kết quả của từng quy trình, không tách riêng tác động của việc huấn luyện.

**Thử nghiệm có cùng điều kiện** dùng chung best-177, cùng cách chia đoạn, tối đa 112 token cho mỗi tóm tắt trung gian và 288 token khi tổng hợp. V2 dùng hai đoạn đầu/cuối so với hai đoạn FAISS truy xuất theo truy vấn cố định. RAG giảm lần lượt 2,78 / 1,52 / 2,24 điểm. Khoảng bootstrap ghép cặp 95% cho chênh lệch ROUGE-L là [−3,54, −0,93] với 5.000 lần lấy mẫu, seed 42. Có 42 bài không trùng đoạn giữa hai nhánh, 16 trùng một đoạn và một trùng cả hai. Không loại các trường hợp trùng vì làm vậy sẽ thay đổi phương pháp truy xuất.

**Giới hạn quan sát được**

- 81/236 lượt tóm tắt trung gian không sinh EOS trước giới hạn. Số bản cuối thiếu EOS là 13/59 cho V1, 2/59 cho V2 đầu/cuối và 0/59 cho V2 RAG. Một dự đoán V2 đầu/cuối không còn từ sau chuẩn hóa, đã giữ nguyên điểm 0.
- Lúc train, ViT5 nhận các câu Ridge chọn ở cấp bài. Khi suy luận phân tầng, mô hình đọc từng đoạn rồi tóm tắt lại. Sự khác biệt này và việc nén nhiều lần có thể làm mất ý. Chưa có thí nghiệm xác định nguyên nhân.
- FAISS dùng vector băm từ vựng 1.024 chiều, chuẩn L2, tìm theo tích vô hướng trong từng bài. Chưa có nhãn đoạn để tính Recall@k hay MRR. Chưa chấm độ trung thực bởi chuyên gia, chưa thử tải hoặc kiểm toán bảo mật.
- Không tinh chỉnh tiếp trên 59 bài đã chấm. Thí nghiệm mới nên dùng validation cho phát triển và tập giữ lại mới cho kết luận độc lập.

## Câu đề xuất cho CV

> Xây dựng pipeline tóm tắt bài báo khoa học tiếng Việt trên 590 bài, fine-tune ViT5 bằng LoRA trên Kaggle T4 với 0,39% tham số được cập nhật, đánh giá 5 phương pháp trên 59 bài test. Mô hình trích câu Ridge đạt ROUGE-1/2/L lần lượt 42,52/20,76/23,29. Tích hợp FastAPI và giao diện đối chiếu nguồn theo từng câu cho PDF/DOCX.

> Built a Vietnamese scientific-paper summarization pipeline on 590 papers, fine-tuned ViT5 with LoRA on a Kaggle T4 using 0.39% trainable parameters, and benchmarked five methods on 59 held-out papers. The extractive Ridge ranker achieved ROUGE-1/2/L F1 of 42.52/20.76/23.29. Built a FastAPI demo with sentence-level evidence for PDF and DOCX files.

Không gán điểm Ridge cho ViT5. Nếu chỉ nêu mô hình sinh, ghi rõ V1 đạt ROUGE-L 18,34 và thí nghiệm RAG V2 chưa cải thiện kết quả.

## Dữ liệu và huấn luyện

- 102 tệp cache văn bản, 809 mã, giữ 590 bài. Chia 472 train, 59 validation và 59 test theo V1. Mã kiểm tra V1 không đổi. Không giả định có đủ PDF hay số trang. Lọc phần tóm tắt hai ngôn ngữ theo ranh giới thân bài và kiểm tra trùng. Chưa rà tay toàn bộ tài liệu.
- 10.655 đoạn train/validation, FAISS tách theo bài. Ridge dùng 23 đặc trưng, chọn alpha 10 và 5 câu bằng validation từ 9 cấu hình.
- Dataset riêng không chứa nhãn test. Bản gốc và nhãn test ở máy. Notebook cũ giữ trong data/archive/legacy/notebooks.
- ViT5 nền VietAI/vit5-base-vietnews-summarization, revision a54febd011c0a39ce49ceacd9225e63ef3a73ad3. LoRA q/v, r=8, alpha=16, dropout 0,05. Cập nhật 884.736/226.835.712 tham số. Seed 42, AdamW 0,0002, batch 2, tích lũy 4, batch hiệu dụng 8, 59 bước/epoch. Một GPU Tesla T4 được dùng trên máy T4 x2.
- Nguồn train/validation dài nhất 303/512 token, nhãn 549/576 token. Không cắt 358 nhãn từng vượt 192 token. Validation loss theo epoch là 3,369668 → 2,991270 → 2,922923. Chính sách độ dài khác V1 nên không suy luận chất lượng giữa hai lần train từ loss.
- Kaggle ghi nhận 39 lần lưu. Nhật ký có cảnh báo xung đột thư viện Gradio và Diffusers cài sẵn, hai thư viện này không tham gia huấn luyện. Tác vụ đã hoàn thành đủ 177 bước và 59 bài dự đoán.

## Kết quả và khôi phục

| Tệp | Công dụng |
|---|---|
| metrics.json và per_document.csv | Điểm tổng hợp thang 100, 295 dòng chi tiết thang 0–1 |
| evaluation.json và lock.json | Dấu thời gian, checksum đầu ra, phân chia tập |
| best-177 | Trọng số adapter, cấu hình và tokenizer. Cần mô hình nền để suy luận |
| step-000177.pt | Trạng thái cuối bao gồm optimizer, scheduler, RNG và adapter |
| checkpoint-check.json | Nạp thành công ở CPU, 144 tensor trùng khớp adapter, scheduler bước 177 |
| history.json | Loss theo epoch |
| paperbrief-results.json | Dự đoán V2 và đoạn đã chọn. Giữ riêng tư |
| Ridge và V1 | Mô hình demo và checkpoint đối chứng |
| Kiểm thử pipeline và API | 11 kiểm thử pipeline và 15 kiểm thử web đạt |

Lưu bước 1, mỗi 5 bước và cuối epoch. Ghi tạm, đồng bộ, thay tên rồi ghi SHA-256. Khi gián đoạn, gắn output riêng còn nguyên thư mục vit5-lora-v2 vào Kaggle Input và chạy lại cùng cấu hình. Notebook chọn checkpoint hợp lệ gần nhất. Checkpoint hoàn tất sẽ bỏ qua train. Không trộn checkpoint V1 với V2. Không thể khôi phục các tệp bị mất hoàn toàn khi runtime xóa working trước khi lưu output. Đã thử phục hồi trên T5 nhỏ và nạp checkpoint thật, chưa chủ động làm gián đoạn phiên GPU thật.

Bản chạy Kaggle gốc có 20 cell, lưu trong `data/v2/kernel/PaperBrief_V2.ipynb`. Bản hiện tại ở `notebooks/PaperBrief.ipynb` có 79 cell, chia thành 20 mục. Đã kiểm tra luồng mặc định trên CPU, chưa chạy lại bản mới trên Kaggle.

## Chạy demo

Từ D:\CV\paperbrief chạy lệnh sau rồi mở [PaperBrief cục bộ](http://127.0.0.1:8786/).

```powershell
.venv\Scripts\python -m uvicorn web.demo_api:app --host 127.0.0.1 --port 8786
```

Dùng PDF mẫu hoặc DOCX mẫu. Demo hiện có Ridge, ViT5 LoRA V2 và RAG + ViT5 V2. Chọn So sánh cả 3 để xem thời gian, độ dài và đối chiếu từng kết quả. Ridge trích nguyên văn. Hai nhánh ViT5 dùng best-177 và tô sáng văn bản có từ trùng để tham khảo, chưa xác minh độ chính xác của câu sinh. Không suy diễn số trang DOCX, chưa hỗ trợ OCR. Giới hạn 8 MiB và 100 trang PDF. Đã thử cả hai định dạng qua API và kiểm tra thao tác đổi câu trên Edge. Chưa nghiệm thu đủ kích thước thiết bị.

