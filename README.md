# PaperBrief

Bản GitHub gồm mã nguồn và tài liệu. Để chạy đầy đủ, khôi phục dữ liệu, trọng số và bộ nhớ đệm theo [bàn giao](results/BAN_GIAO.md). Khi chạy trên Kaggle, gắn thêm tệp riêng `models/v2/ranker.json` cho Ridge. Đặt biến môi trường `PAPERBRIEF_KERNEL` thành `owner/slug` khi dùng collect.py.

## Notebook và RAG ngữ nghĩa

Mở `notebooks/PaperBrief.ipynb` từ thư mục gốc hoặc `notebooks`, chọn Python trong `.venv`. Mặc định `RESUME = False`, dùng adapter `best-177`. Trên Kaggle cần gắn bộ pb2, output V2 có thư mục vit5-lora-v2 và data/v2/valid.json riêng tư. Không tải nhãn test lên Kaggle.

Bản web dùng BGE-M3 ONNX 8-bit của Xenova, vector CLS 1.024 chiều chuẩn hóa L2 và FAISS top 2 theo từng tài liệu. Để chuẩn bị cache trên máy mới sau khi cài requirements.txt, chạy `.venv\Scripts\python -m src.paperbrief.semantic` khi có Internet. Máy này đã có cache. ViT5 và adapter vẫn dùng bản gốc. Với tối đa hai đoạn, cả hai nhánh sinh dùng cùng nguồn. CPU có thể mất hơn một phút cho RAG.

Bảng test, CV và gói ZIP cũ phản ánh phiên bản RAG từ vựng. Không gán điểm test đó cho BGE-M3. Điểm ROUGE-1/2/L trung bình trên 3 bài đầu của validation là 24,41 / 11,29 / 15,03 với BGE-M3 và 20,06 / 6,35 / 11,21 với RAG cũ. Xem `results/details/semantic-validation.json` để đối chiếu từng bài. Mẫu nhỏ chỉ dùng kiểm tra kỹ thuật. Chia đoạn theo chủ đề là ví dụ ở mục 13, không dùng trong bảng điểm.

[Mở bàn giao](results/BAN_GIAO.md) · [Bảng điểm](results/BAN_GIAO.md#kết-quả-test-đã-khóa) · [Notebook](notebooks/PaperBrief.ipynb) · [Kế hoạch và lệnh chạy](docs/PLAN.md)

| Thư mục | Nội dung |
|---|---|
| results/ | Bàn giao, báo cáo ROUGE, CV, tài liệu mẫu và kết quả chi tiết |
| models/v2/kaggle/vit5-lora-v2/ | Adapter best-177, checkpoint step-000177.pt, SHA-256 và các epoch trước |
| models/v1/vit5-lora-v1/ | Adapter best-236 và checkpoint step-000236.pt |
| models/v2/ | ranker.json cho demo và các mốc Ridge trong checkpoints/ |
| data/ | Dữ liệu riêng, vector FAISS trong embeddings/, bản sao trước khi dọn trong archive/ |
| src/paperbrief/ | Mã Python. Chạy từ gốc dự án theo cú pháp python -m src.paperbrief.tên_module |
| notebooks/ | Một notebook chính cho Kaggle |
| web/ | Repo riêng cho FastAPI và giao diện |
| tests/ | Kiểm thử mô hình, dữ liệu, checkpoint và tích hợp |
| docs/ | Hướng dẫn, review và [ghi chú V1](docs/V1.md) |

## Demo cục bộ

Từ thư mục gốc với môi trường Python 3.12 đã cài requirements.txt, chạy lệnh dưới đây rồi mở http://127.0.0.1:8786/.

```powershell
.venv\Scripts\python -m uvicorn web.demo_api:app --host 127.0.0.1 --port 8786
```

Chọn một tệp PDF hoặc DOCX tối đa 8 MB. Chế độ mặc định **So sánh cả 3** chạy tuần tự và hiển thị kết quả ngay khi từng phương pháp hoàn tất. Chọn **Đối chiếu nguồn** để xem phần tô sáng. Đồng hồ đo cả thời gian nạp model ở lần đầu. Nút **Dừng chờ** dừng gửi các bước tiếp theo, còn lượt suy luận đã gửi có thể tiếp tục trên máy chủ.

- **Ridge** trích tối đa 5 câu nguyên văn trong thân bài.
- **ViT5 LoRA** dùng adapter V2 best-177, tóm tắt đoạn đầu và cuối rồi tổng hợp.
- **RAG + ViT5** dùng cùng adapter và ngân sách sinh, truy xuất tối đa hai đoạn bằng BGE-M3 ONNX 8-bit và FAISS theo truy vấn cố định. Tài liệu ngắn có thể cho hai kết quả giống nhau. Đoạn tô sáng của AI được chọn theo mức trùng từ để hỗ trợ kiểm tra, chưa xác minh phát biểu.

API nhận POST /api/summarize?method=ridge, vit5 hoặc rag với trường file dạng multipart. Bỏ method sẽ dùng Ridge. Hai chế độ AI dùng chung một bản ViT5 trên CPU. Máy cần sẵn bộ nhớ đệm Hugging Face cho VietAI/vit5-base-vietnews-summarization đúng revision trong src/paperbrief/core.py cùng adapter trong models/v2/kaggle/vit5-lora-v2/best-177. Máy chủ chỉ đọc model cục bộ. Khi thiếu model, Ridge vẫn hoạt động. Chỉ số ROUGE trên tập test ở results/ không đại diện cho tệp mới.

Tệp mô hình, dữ liệu, kết quả riêng và bản sao trước khi dọn chỉ lưu trên máy, không đưa vào Git. Phiên bản cũ trong data/archive/legacy chỉ dùng để đối chiếu.
