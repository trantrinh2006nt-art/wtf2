# TỔNG KẾT GIAI ĐOẠN 1: HỆ THỐNG TRUY XUẤT VĂN BẢN ĐA CHIỀU

*(Text Retrieval & Baseline)*

Chúc mừng bạn đã hoàn thành Giai đoạn 1 của hệ thống **Video Evidence Retrieval**. Dưới đây là bức tranh toàn cảnh về những gì bạn đã tự tay xây dựng được từ con số 0.

## 1. Môi trường & Kiến trúc Kỹ thuật (Infrastructure)

Thay vì cài đặt thư viện lộn xộn trên máy tính cá nhân, bạn đã thiết lập được một môi trường chuẩn công nghiệp:

- **WSL (Windows Subsystem for Linux):** Tận dụng sức mạnh của Linux ngay trên Windows.
- **uv (Astral):** Sử dụng trình quản lý gói thế hệ mới (viết bằng Rust) giúp cài đặt thư viện AI nhanh gấp 10-100 lần so với `pip`.
- **Dev Containers & Docker:** Đóng gói toàn bộ môi trường (Python, PyTorch, OpenCV, thư viện C++) vào một hộp chứa cô lập. Đảm bảo code chạy trên máy bạn cũng sẽ chạy chính xác trên máy chủ của Ban tổ chức.

## 2. Tiền xử lý & Đồng bộ Dữ liệu (Buổi 1 & 4)

Để đối phó với dữ liệu Video lớn, bạn đã học được tư duy **Xử lý Offline**:

- **OpenAI Whisper:** Tự động "bóc băng" (ASR) lời nói tiếng Việt trong video thành văn bản.
- **Segments Schema:** Xây dựng cấu trúc dữ liệu chuẩn (File JSON gồm `start_time`, `end_time`, `text`). Đây là "bộ xương" để sau này gắn thêm dữ liệu hình ảnh vào.

## 3. Lõi Tìm Kiếm Cốt Lõi (Buổi 2)

Bạn đã hiểu và kết hợp thành công 2 trường phái tìm kiếm lớn nhất hiện nay thành một hệ thống **Hybrid Search**:

- **Dense Retrieval (Vector Search):** Dùng mô hình `sentence-transformers` biến câu văn thành dải số (Vector). Giúp tìm kiếm theo **Ngữ nghĩa** (VD: Tìm "thời tiết" ra "khí hậu").
- **Sparse Retrieval (BM25):** Đếm tần suất từ khóa. Giúp tìm kiếm **Chính xác** (VD: Biển số xe, tên riêng, số điện thoại).
- **RRF (Reciprocal Rank Fusion):** Thuật toán gộp điểm thông minh, giúp kết quả hiển thị lấy được ưu điểm của cả 2 phương pháp trên.

## 4. Tích hợp AI Tạo Sinh - GenAI (Buổi 3)

Bạn đã giải quyết trực tiếp một yêu cầu của cuộc thi ("Sử dụng AI tạo sinh") bằng kỹ thuật hiện đại:

- **HyDE (Hypothetical Document Embeddings):** Thay vì tìm kiếm bằng một từ khóa cộc lốc của người dùng, bạn dùng LLM (`Gemini 1.5 Flash` qua SDK `google-genai`) để tưởng tượng/sinh ra một đoạn văn bản giả định giàu ngữ cảnh, sau đó mới mang đoạn văn đó đi tìm kiếm.
- Kỹ thuật này giúp hệ thống thông minh hơn hẳn khi đối mặt với các truy vấn ngắn hoặc từ lóng.

## 5. Lưu trữ Dữ liệu Lớn - Big Data (Buổi 11)

Hệ thống của bạn đã sẵn sàng scale lên hàng ngàn video nhờ:

- **FAISS (Facebook AI Similarity Search):** Thay thế mảng numpy bằng Vector Database chuyên dụng.
- Thay vì mỗi lần tìm kiếm phải tính toán lại từ đầu, FAISS lưu trữ (Index) hàng triệu vector xuống ổ cứng (`.index`) và có thể tìm kiếm trả về kết quả chỉ trong vài mili-giây trên CPU. Chúng ta ưu tiên bản CPU để đảm bảo tính tương thích và ổn định tối đa với Python hiện đại.

## 🚀 HỆ THỐNG CỦA BẠN ĐANG HOẠT ĐỘNG NHƯ THẾ NÀO?

*(Dòng chảy của một truy vấn)*

1. Người dùng gõ: *"tiền mất giá"*
2. **[Gemini]** dịch thành: *"Kinh tế đang đối mặt với lạm phát cao, đồng tiền trượt giá khiến người dân lo lắng..."*
3. **[FAISS + BM25]** song kiếm hợp bích, quét qua Database hàng vạn câu nói đã được **[Whisper]** trích xuất từ trước.
4. Thuật toán **[RRF]** chấm điểm và chọn ra đúng Giây thứ 45 của Video Bản tin Tài chính.
5. In kết quả ra màn hình!

*Mục tiêu tiếp theo: Chúng ta sẽ bước sang Giai đoạn 2, đưa "Đôi mắt" (Thị giác máy tính - CLIP/InternVideo) vào để hệ thống không chỉ nghe được mà còn nhìn thấy được nội dung video!*