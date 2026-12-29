# PaperBrief

**Tóm tắt bài báo khoa học tiếng Việt và đối chiếu từng câu với văn bản gốc.**

Nếu chỉ được đọc hai đoạn của một bài báo dài, ViT5 nên chọn đoạn đầu và đoạn cuối hay tìm hai đoạn liên quan nhất? PaperBrief so sánh hai cách chọn này với nhau và với các phương pháp trích câu.

[Chạy thử](#chạy-thử) · [Notebook 20 mục](notebooks/PaperBrief.ipynb) · [Kết quả](#kết-quả) · [Tài liệu bàn giao](results/BAN_GIAO.md)

## Chạy thử

Ví dụ dùng bảy câu tiếng Việt tự tạo. Chương trình loại hai phần tóm tắt Việt và Anh, bỏ danh mục tham khảo rồi chọn hai câu dựa trên tần suất từ và mức độ bổ sung thông tin. Bạn chỉ cần Python 3.12 và PyMuPDF.

```bash
git clone https://github.com/nguyentrong129/PaperBrief.git
cd PaperBrief
python -m pip install pymupdf==1.26.7
python -m examples.demo
```

![Kết quả trên dữ liệu mô phỏng. Thuật toán chọn câu 2 về số người tham gia và câu 6 về điểm đọc hiểu trong phòng có tiếng ồn.](docs/demo.svg)

Ví dụ này cho thấy một hạn chế của trích câu. Câu 6 nói điểm **giảm còn sáu**, nhưng câu 5 chứa mốc **tám trên mười** lại bị bỏ qua. Bạn có thể đổi `count=2` trong [ví dụ](examples/demo.py) để xem ngữ cảnh thay đổi thế nào.

Với PDF có lớp văn bản và tiêu đề phần mở đầu rõ ràng, chạy lệnh sau để trích tối đa bốn câu. Bộ đọc chưa hỗ trợ OCR.

```bash
python -m src.paperbrief.papers "duong-dan/bai-bao.pdf"
```

## Kiến trúc

```mermaid
flowchart TD
    A["PDF hoặc DOCX"] --> B["Tách thân bài và giữ vị trí ký tự"]
    B --> C["Ridge xếp hạng câu"]
    B --> D["Chia đoạn theo tokenizer ViT5"]
    D --> E["Chọn đoạn đầu và cuối"]
    D --> F["BGE-M3 và FAISS chọn hai đoạn liên quan"]
    E --> G["ViT5 LoRA tóm tắt từng đoạn rồi tổng hợp"]
    F --> G
    C --> H["Câu trích và vị trí nguồn"]
    G --> I["Câu sinh và đoạn gợi ý để đối chiếu"]
```

- **Ridge** xếp hạng câu bằng 23 đặc trưng và trả về tối đa năm câu theo thứ tự gốc.
- **ViT5 LoRA** chia bài thành các đoạn tối đa 448 token, chồng lấn khoảng 48 token. Mỗi đoạn được chọn có ngân sách sinh 112 token, sau đó ViT5 tổng hợp trong tối đa 288 token.
- **RAG** lập chỉ mục riêng cho từng bài. Bản hiện tại dùng BGE-M3 ONNX 8-bit, vector 1.024 chiều chuẩn hóa L2 và FAISS. Truy vấn cố định tìm mục tiêu, phương pháp, kết quả và kết luận. Với tối đa hai đoạn, hai nhánh ViT5 dùng cùng nguồn.

Đoạn gợi ý cho câu do ViT5 sinh dựa trên từ trùng với văn bản đầu vào. Người đọc vẫn cần kiểm tra phát biểu và số liệu. Hệ thống giữ số trang khi đọc được từ PDF và không tự gán trang cho DOCX.

## Kết quả

### Tập test đã khóa gồm 59 bài

Từ 590 bài, dự án dành 472 bài để huấn luyện, 59 bài để chọn cấu hình và 59 bài để kiểm thử. Điểm là trung bình F1 theo bài, nhân 100. Bộ chấm chuẩn hóa Unicode NFC, chuyển về chữ thường và tách từ bằng biểu thức chính quy.

| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|
| Trích 4 câu theo tần suất | **42,68** | 18,58 | 20,17 |
| Ridge | 42,52 | **20,76** | **23,29** |
| ViT5 LoRA V1 | 33,16 | 14,10 | 18,34 |
| ViT5 LoRA V2, đầu và cuối bài | 24,38 | 9,75 | 15,36 |
| ViT5 LoRA V2, RAG từ vựng | 21,61 | 8,23 | 13,13 |

**Ridge đạt ROUGE-L cao nhất.** Khi giữ nguyên adapter `best-177` và ngân sách sinh, truy xuất từ vựng làm ROUGE-L giảm 2,24 điểm so với chọn đầu và cuối bài. Hai nhánh V2 là cặp phù hợp để đo tác động của truy xuất. V1 và các phương pháp trích câu dùng đầu vào hoặc giới hạn độ dài khác.

### Thử nghiệm BGE-M3 trên 3 bài validation

| Truy xuất cùng ViT5 V2 | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|
| Từ vựng | 20,06 | 6,35 | 11,21 |
| BGE-M3 | 24,41 | 11,29 | 15,03 |

BGE-M3 tăng 3,82 điểm ROUGE-L trên ba bài đầu của validation. Mẫu nhỏ này chỉ dùng để kiểm tra kỹ thuật. **BGE-M3 chưa được chấm trên tập test.** ROUGE đo mức trùng văn bản, chưa đánh giá tính đúng đắn của từng phát biểu.

## Huấn luyện và khôi phục

ViT5 được tinh chỉnh trên Kaggle bằng LoRA ở các lớp `q` và `v`, rank 8, alpha 16, dropout 0,05. Sau ba epoch, validation loss giảm từ 3,37 xuống 2,92. Adapter được chọn ở bước 177.

Checkpoint lưu trạng thái mô hình, optimizer, scheduler và bộ sinh số ngẫu nhiên. Khi khôi phục, chương trình kiểm tra SHA-256 và bỏ qua bản ghi chưa hoàn tất. Notebook đặt `RESUME = False` và `N_VALID = 0` theo mặc định. Chạy toàn bộ vẫn thực hiện suy luận mẫu.

## Phạm vi bản công khai

Bạn có thể đọc [notebook](notebooks/PaperBrief.ipynb), xem biểu đồ đã lưu và chạy ví dụ trích câu ngay sau khi cài PyMuPDF. Dữ liệu bài báo, trọng số Ridge, adapter, checkpoint và ứng dụng web được lưu riêng. Các kiểm thử tích hợp và quy trình huấn luyện đầy đủ cần những tài nguyên này.

| Muốn tìm hiểu | Tệp nên đọc |
|---|---|
| Tách thân bài và loại tóm tắt tham chiếu | [papers.py](src/paperbrief/papers.py) · [demo.py](src/paperbrief/demo.py) |
| Xếp hạng câu và tính ROUGE | [core.py](src/paperbrief/core.py) |
| Chia đoạn và tìm kiếm ngữ nghĩa | [search.py](src/paperbrief/search.py) · [semantic.py](src/paperbrief/semantic.py) |
| Nạp adapter và sinh tóm tắt | [inference.py](src/paperbrief/inference.py) |
| Kiểm tra rò rỉ dữ liệu và phục hồi checkpoint | [test_core.py](tests/test_core.py) · [test_delivery.py](tests/test_delivery.py) |
| Cấu trúc thư mục và tệp cần khôi phục | [Bàn giao](results/BAN_GIAO.md) |

Để chạy notebook đầy đủ, cài [requirements.txt](requirements.txt) và khôi phục các tệp riêng theo tài liệu bàn giao. Bản GitHub đọc trọng số Ridge từ `models/v2/ranker.json`. Trên Kaggle, gắn thêm tệp này dưới dạng Input riêng tư. Chỉ khi tải kết quả bằng `collect.py` mới cần đặt `PAPERBRIEF_KERNEL` theo dạng `owner/slug`.

Mô hình nền dùng [ViT5 của VietAI](https://huggingface.co/VietAI/vit5-base-vietnews-summarization) và [BGE-M3 bản ONNX](https://huggingface.co/Xenova/bge-m3).
