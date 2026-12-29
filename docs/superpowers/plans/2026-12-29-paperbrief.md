# PaperBrief • Kế hoạch tách quy trình nghiên cứu

**Mục tiêu** — Từ bài báo khoa học tiếng Việt đến bản tóm tắt có thể đối chiếu nguồn. Mỗi notebook xử lý đúng một bước, ghi đầu ra, tự kiểm tra và dừng. Người dùng mở bước tiếp sau khi xem kết quả.

## Hiện trạng kiểm tra ngày 29/12/2026

- Thư mục gốc D:\CV\paperbrief đã có Git nhưng chưa có commit hoặc remote. web/ là repo độc lập, chứa cấu hình triển khai. Giữ nó độc lập.
- Ba notebook cũ đều có năm ô. Ô định nghĩa dài 133–135 dòng, ô kế tiếp gọi train(ROOT). Chưa có notebook kiểm tra từng bước. Không xóa ba bản này.
- 102 tệp cache chứa văn bản trích của 809 mã. Không có 809 PDF trên đĩa. Văn bản cache không chứng minh được số trang. Chỉ ghi trang nếu đọc được từ PDF gốc.
- Bộ V1 có 590 mã khác nhau, 472 train, 59 valid và 59 test. SHA-256 là 6dd6157e5c3bac061ebd2db4abb5a4166befa1a4bb6aa7f4be9efdeeb3ff7350. Không ghi đè.
- Nguồn V1 đã được rút còn tối đa bảy câu hoặc một đoạn mở đầu. Phải dùng thân bài gốc để chia đoạn. 38 nguồn trên 512 token và 358 nhãn trên 192 token trong 531 mẫu train/valid.
- papers.py có trích xuất, tách nhãn và xếp hạng câu. dataset.py đang gộp kiểm tra, lọc trùng, chia tập và rút gọn; thư mục raw rỗng cũng làm bỏ qua cache. train.py có thể dùng lại cơ chế lưu trạng thái và checksum. evaluate.py dùng giới hạn V1. Chưa có mã embedding, FAISS và truy xuất trong dự án này.

## Các mốc cần duyệt

Mỗi bước có mục tiêu, giải thích, đoạn mã ngắn, mẫu đầu ra, kiểm tra, tệp trung gian và câu hỏi duyệt. Notebook độc lập theo nghĩa có thể khởi động kernel mới và đọc kết quả đã lưu của bước trước. Không tự chạy chuỗi notebook.

| Bước | Tệp và thao tác | Đầu ra, tiêu chí duyệt |
|---|---|---|
| 01 | 01_data_acquisition.ipynb · lập danh mục PDF hoặc cache | Danh mục mã, nguồn, mã kiểm tra, lỗi. Không im lặng bỏ qua tệp trống hoặc mã trùng. |
| 02 | 02_data_extraction.ipynb · đọc chữ và thông tin trang nếu có | Văn bản gốc và lỗi theo bài. Phân biệt cache với bản PDF có thể đối chiếu trang. |
| 03 | 03_data_cleaning.ipynb · chuẩn hóa, lọc trùng | Ví dụ trước/sau, số lượng loại và lý do. Không sửa bản gốc. |
| 04 | 04_preprocessing.ipynb · tách thân bài, nhãn và tập dữ liệu | Loại cả hai tóm tắt khỏi đầu vào. Kiểm tra giao giữa các tập, giữ phân chia V1 cho mã khớp. |
| 05 | 05_tokenization.ipynb · đếm bằng hai tokenizer | Phân vị độ dài và số vượt ngưỡng của encoder truy xuất và ViT5. Không âm thầm cắt văn bản. |
| 06 | 06_chunking.ipynb · chia có chồng lấn | Mã bài, tiêu đề, vị trí và nội dung đoạn. Kiểm tra độ phủ, thứ tự và giới hạn token. |
| 07 | 07_embedding_generation.ipynb · mã hóa đoạn | embeddings.npy và thứ tự mã. Kiểm tra số chiều, NaN, chuẩn vector. |
| 08 | 08_faiss_index.ipynb · lập chỉ mục tìm kiếm | FAISS, ánh xạ mã, kiểm tra lưu rồi đọc lại và truy vấn chính đoạn đó. |
| 09 | 09_retrieval.ipynb · tìm đoạn cho câu hỏi trong bài | Bảng top-k gồm điểm và đoạn gốc. Không lấy đoạn của bài khác hoặc dùng nhãn làm truy vấn. |
| 10 | 10_vit5_summarization.ipynb · sinh từ các đoạn đã chọn | Tóm tắt, mã đoạn đã dùng, ngân sách token và cảnh báo. Tách riêng fine-tuning tùy chọn. |
| 11 | 11_evaluation.ipynb · so sánh với trích câu | ROUGE-1/2/L, Recall@k khi có nhãn đoạn, phiếu kiểm tra độ đầy đủ và sai sự thật. Không báo điểm giả khi thiếu nhãn. |

## Tổ chức và bàn giao

- notebooks/ lưu notebook theo thứ tự. Mã tái sử dụng ở src/paperbrief/. Tách thí nghiệm cũ khỏi luồng chính. Giữ tests/, docs/ và README trong repo.
- Dữ liệu gốc và trung gian ở data/. Tách embeddings/, models/ và outputs/. Tệp được tạo phải ghi phiên bản dữ liệu, cấu hình và nguồn đầu vào để phát hiện kết quả cũ.
- Kiểm tra notebook bằng kernel mới và dữ liệu minh họa khi có thể. Không train, không mở tập test để tinh chỉnh. Báo rõ chức năng chưa thử.
- Trước khi đưa lên GitHub, cho xem cây thư mục, các notebook, kiểm thử, danh sách tệp dự kiến công bố. Loại dữ liệu riêng, trọng số, khóa, cấu hình triển khai và repo lồng. Chờ người dùng xác nhận.
