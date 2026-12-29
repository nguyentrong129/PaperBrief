"""Ví dụ mô phỏng với dữ liệu tự tạo, không cần trọng số hay GPU."""

from src.paperbrief.papers import select, split

SAMPLE = """Tóm tắt
Đây là phần tham chiếu tiếng Việt cần loại khỏi đầu vào.
Từ khóa: tiếng ồn, thư viện
Abstract
This reference must stay out of the input.
1. Giới thiệu
Nhóm nghiên cứu khảo sát ảnh hưởng của tiếng ồn đến khả năng đọc hiểu.
Bốn mươi sinh viên tham gia hai buổi đọc tại thư viện.
Mỗi sinh viên đọc hai văn bản có độ dài tương đương.
Nhóm nghiên cứu đảo thứ tự phòng đọc giữa hai buổi để giảm sai lệch.
Trong phòng yên tĩnh, sinh viên trả lời đúng trung bình tám trên mười câu hỏi.
Trong phòng có tiếng ồn, điểm trung bình giảm còn sáu trên mười.
Kết quả chỉ phản ánh nhóm sinh viên tham gia khảo sát.
Tài liệu tham khảo
Danh mục minh họa.
"""


if __name__ == "__main__":
    body, reference = split(SAMPLE)
    assert reference and reference not in body
    assert "This reference" not in body and "Danh mục" not in body
    print(select(body, count=2))
