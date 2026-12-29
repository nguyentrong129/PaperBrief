# PaperBrief • nghiệm thu

Dùng core, data, AI, backend và web. Không nhập tệp PDF, nội dung bài, checkpoint hay thông tin đăng nhập vào Git. Tệp xử lý nội bộ chỉ ở máy và thư mục Drive riêng.

- Kiểm tra 30 bài mới, yêu cầu tách đúng ít nhất 27, cách ly mọi trường hợp nghi lộ đáp án. Kiểm tra tự động toàn bộ và loại bài trùng trước khi chia. Bài đã kiểm tra thuộc tập phát triển. Cố định test trước khi thử mô hình.
- Chọn checkpoint theo loss validation. So sánh trích câu, mô hình ban đầu và LoRA trên cùng test sau khi chốt. Báo ROUGE và kiểm tra sai số liệu, thiếu ý thủ công. Không dùng điểm test để chọn phiên bản.
- Chạy python -m unittest discover -s tests và ruff check . trong môi trường sạch. Kiểm tra khởi động lại, hỏng lần lưu cuối, thay đổi dữ liệu, lỗi PDF, trang nguồn.
- Đo thời gian và bộ nhớ trên thiết bị đích. Không khẳng định qua kiểm thử tải hay bảo mật nếu chưa kiểm tra. Không công khai tập dữ liệu hoặc nhật ký chứa nội dung.
