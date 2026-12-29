# PaperBrief V2 • Kế hoạch và giao kèo kỹ thuật

Ngày 30/12/2026. Kế hoạch ban đầu gồm 11 notebook đã được thay bằng một notebook Kaggle chia theo cell. Các tác vụ có nhãn test chạy trên máy nghiên cứu. Dữ liệu, mô hình và kết quả riêng nằm ngoài Git.

## Trách nhiệm

- Codex điều phối, quản lý dữ liệu, huấn luyện, khóa đánh giá và kiểm tra tích hợp trên nhánh codex/pipeline-v2.
- Claude Fable 5.2 phản biện kiến trúc, I/O, checkpoint và đánh giá trong docs/REVIEW-V2.md. Repo gốc chưa có commit nên phần review được tách theo tệp.
- Antigravity quản lý FastAPI, giao diện và kiểm thử hợp đồng trong repo web riêng trên nhánh antigravity/demo-v2.
- Chủ dự án quyết định duyệt, merge, phát hành và công bố. Không có bước tự động đẩy GitHub.

## Dữ liệu và mô hình

1. Đọc cache UTF-8 cùng audit hiện có. Loại phần trước thân bài, chặn dấu hiệu tóm tắt Việt/Anh còn sót, so khớp định danh SHA-256 với V1. Giữ 472/59/59, kiểm tra lock.json và sources.json. Tệp PDF/DOCX của demo đi theo luồng đọc riêng, không đưa vào tập train.
2. Dùng train để huấn luyện hồi quy Ridge 23 đặc trưng dự đoán mức trùng từ giữa mỗi câu và nhãn. Chọn hệ số và số câu bằng trung bình ba ROUGE trên validation. Chỉ dùng nhãn để đặt mục tiêu trong train và chấm điểm.
3. Đếm token ViT5 và tách đoạn không quá 448 token với vùng giao 48 token. Đoạn chứa mã bài, thứ tự, văn bản, vị trí đầu và cuối. Vector từ vựng băm 1.024 chiều chuẩn hóa L2 dùng FAISS IndexFlatIP theo từng bài. Không có encoder ngữ nghĩa học sẵn trong thí nghiệm này.
4. Gói pb2-train và pb2-valid chứa ID, câu nguồn do Ridge chọn và nhãn. pb2-test chỉ có ID, nguồn và thân bài. Tệp cục bộ input_hashes.json phải khớp với notebook.
5. Chạy notebooks/PaperBrief.ipynb trên Kaggle riêng tư. Huấn luyện ViT5 LoRA cấp bài, chọn adapter theo validation loss. Lưu bước 1, mỗi 5 bước và cuối epoch. Dùng checkpoint trọn vẹn kèm SHA-256 cho khôi phục. Nếu runtime xóa toàn bộ thư mục working thì phải dùng bản output đã lưu từ trước.
6. Cố định V2 trước đánh giá. Baseline lấy đoạn đầu và cuối, nhánh RAG dùng top 2 theo truy vấn cố định về mục tiêu, phương pháp, kết quả và kết luận. Cả hai tóm tắt mỗi đoạn tối đa 112 token rồi tổng hợp tối đa 288 token. Giữ nguyên các đoạn mà cả hai phương pháp chọn trùng.
7. Chạy dự đoán V1 từ best-236. Sau khi đủ kết quả, collect.py kiểm tra tệp và gọi score.py. Chấm một lần trên 59 bài. Lưu dự đoán, dấu thời gian, checksum, điểm từng bài và cả kết quả kém. Không dùng test để điều chỉnh ngưỡng. V1 và các phương pháp trích câu có đầu vào khác nên chỉ đối chiếu mô tả.
8. Demo cục bộ dùng Ridge để phản hồi nhanh và trích nguyên văn. Mỗi câu tham chiếu một hay nhiều bằng chứng. Kiểm tra quote khớp chính xác block.text[start:end] theo Unicode, không suy đoán trang. Không dùng điểm ROUGE thay cho xác nhận sự thật.

## Tái lập

Từ thư mục gốc, dùng Python 3.12 và môi trường .venv. Cần dữ liệu riêng và tokenizer đúng revision đã có trong bộ nhớ đệm. Không chạy lại để chọn cấu hình theo test.

```powershell
.venv\Scripts\python -c "from src.paperbrief.core import prepare,train_ranker; print(prepare()); print(train_ranker())"
.venv\Scripts\python -c "from src.paperbrief.search import build; [print(i,build(i)) for i in range(5,10)]"
.venv\Scripts\python -m src.paperbrief.bundle
.venv\Scripts\python -m src.paperbrief.make_v2
# Sau khi có output Kaggle và checkpoint V1
.venv\Scripts\python -m src.paperbrief.predict_v1
.venv\Scripts\python -m src.paperbrief.collect
.venv\Scripts\python -m unittest discover -s tests -v
.venv\Scripts\python -m unittest web.tests.test_demo_api -v
```

Gói upload chỉ gồm ba tệp pb2-*.json. Không tải lên cả thư mục data. Khi thí nghiệm mới thay đổi dữ liệu hoặc phương pháp, tạo phiên bản mới với đường dẫn và tập kiểm định phù hợp.
