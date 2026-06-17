# Báo cáo Phân tích & Đánh giá Mô hình (VER)

Đây là tài liệu lưu trữ lại các bài học, kết quả so sánh và các nút thắt (bottlenecks) được phát hiện trong quá trình đánh giá các mô hình SOTA trên tập dữ liệu đặc thù của dự án.

## 1. Object Detection (Zero-shot vs Supervised)
**Task:** Identify the performance difference when searching for specific objects and attributes.
- **YOLO-World (Open Vocab - with English Translation):** 727/1407 (51.67%)
- **YOLOv8s (COCO 80 classes only):** 157/1407 (11.16%)
- **YOLO-World (Without Translation - Vietnamese):** 204/1407 (14.50%)

**Insights:**
- **The Language Barrier:** YOLO-World (và các mô hình Vision-Language nói chung như CLIP) được huấn luyện chủ yếu bằng tiếng Anh. Khi truyền thẳng "tiếng Việt" vào, mô hình bị "mù ngôn ngữ" dẫn đến Recall chỉ đạt 14.5%. Việc dùng Google Translate dịch sang tiếng Anh trước khi đưa vào mô hình là **bắt buộc** và giúp hiệu năng tăng vọt lên 51.67%.
- **Open-Vocabulary vs COCO:** YOLOv8 truyền thống chỉ được huấn luyện để nhận diện đúng 80 vật thể cơ bản (người, xe hơi, chó, mèo...). Trong khi đó, tập dữ liệu của bạn có rất nhiều object cụ thể (ví dụ: "áo màu đỏ", "biển báo giao thông", "logo"). YOLO-World cho phép đưa một văn bản mô tả bất kỳ (open-vocabulary) và nó sẽ tự tìm vật thể đó trong ảnh. Sự vượt trội này giải thích khoảng cách khổng lồ 51.67% so với 11.16%.
- **Kết luận Module Object Detection:** YOLO-World kết hợp với Module Translation là sự lựa chọn tối ưu nhất cho bài toán tìm kiếm vật thể đặc thù trong Video Retrieval hiện tại.

**Hành động tiếp theo (Action Item):**
- **Bắt buộc:** Cần xây dựng một hệ thống dịch máy (Machine Translation module) để dịch toàn bộ `entities` tiếng Việt sang tiếng Anh trước khi bơm prompt vào các mô hình SOTA phương Tây (YOLO-World, GroundingDINO, SAM).
- Hoặc nghiên cứu việc fine-tune / thay thế CLIP Text Encoder bên trong YOLO-World thành Multilingual-CLIP / BGE-M3 để model có thể xử lý Zero-shot prompt bằng tiếng Việt tự nhiên.

---

*(Từ giờ về sau, bất kỳ đánh giá ASR, OCR hay Segmentation nào có phát hiện mới, chúng ta sẽ cập nhật trực tiếp vào tài liệu này!)*
