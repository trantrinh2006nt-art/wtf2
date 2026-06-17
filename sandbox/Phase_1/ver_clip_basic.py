import cv2
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import numpy as np

class SimpleVideoRetrieval:
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        """
        Khởi tạo mô hình CLIP từ Hugging Face.
        CLIP sẽ giúp chúng ta ánh xạ cả Ảnh và Text vào cùng một không gian vector để so sánh.
        """
        print("Đang tải mô hình CLIP. Vui lòng đợi...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        print(f"Đã tải xong mô hình lên thiết bị: {self.device}")

    def extract_frames(self, video_path, sample_rate=1):
        """
        Đọc video và trích xuất các khung hình (frames).
        sample_rate: Số khung hình trích xuất mỗi giây (tránh việc xử lý quá nhiều frame trùng lặp).
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Không thể mở video!")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(fps / sample_rate)
        
        frames = []
        timestamps = []
        count = 0

        print(f"Đang trích xuất khung hình từ video: {video_path}...")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if count % frame_interval == 0:
                # Chuyển đổi BGR (OpenCV) sang RGB (Pillow)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(frame_rgb)
                frames.append(pil_img)
                
                # Tính toán thời gian (giây) của frame hiện tại
                timestamp = count / fps
                timestamps.append(timestamp)
                
            count += 1

        cap.release()
        print(f"Đã trích xuất {len(frames)} khung hình.")
        return frames, timestamps

    def search_video(self, video_path, text_query, top_k=3):
        """
        Tìm kiếm phân đoạn trong video dựa trên text query.
        """
        # Bước 1: Trích xuất khung hình
        frames, timestamps = self.extract_frames(video_path)

        if not frames:
            return []

        print(f"Đang tìm kiếm với câu query: '{text_query}'...")

        # Bước 2: Chuyển đổi Text và toàn bộ Frames qua CLIP Processor
        # Vì số lượng frame có thể lớn, ta có thể chia batch, nhưng ở ví dụ này ta chạy luôn 1 lần (nếu video ngắn)
        inputs = self.processor(
            text=[text_query], 
            images=frames, 
            return_tensors="pt", 
            padding=True
        ).to(self.device)

        # Bước 3: Đưa qua mô hình để lấy features
        with torch.no_grad():
            outputs = self.model(**inputs)
            
        # Bước 4: Lấy điểm tương đồng (Logits) giữa Text và từng Image
        # logits_per_image: shape (số lượng frames, số lượng text)
        logits_per_image = outputs.logits_per_image
        
        # Chuyển thành dạng numpy array 1 chiều
        similarity_scores = logits_per_image.squeeze().cpu().numpy()

        # Bước 5: Lấy Top K khung hình có điểm cao nhất
        top_indices = np.argsort(similarity_scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "timestamp_seconds": timestamps[idx],
                "score": float(similarity_scores[idx]),
                "frame_index": idx
            })

        return results

# ==========================================
# CÁCH CHẠY THỬ CHƯƠNG TRÌNH
# ==========================================
if __name__ == "__main__":
    # Khởi tạo hệ thống
    ver_system = SimpleVideoRetrieval()

    MY_VIDEO_PATH = "data/raw/test.mp4" 
    
    QUERY = "police man with greeen clothe" 

    try:
        results = ver_system.search_video(MY_VIDEO_PATH, QUERY, top_k=3)
        
        print("\n--- KẾT QUẢ TÌM KIẾM ---")
        for i, res in enumerate(results):
            time_sec = res['timestamp_seconds']

            # Format giây sang phút:giây
            mins, secs = divmod(time_sec, 60)
            time_str = f"{int(mins):02d}:{int(secs):02d}"
            
            print(f"Top {i+1}:")
            print(f"  - Thời điểm: {time_str} (Giây thứ {time_sec:.2f})")
            print(f"  - Độ tin cậy (Score): {res['score']:.2f}")
    except Exception as e:
        print(f"Lỗi: {e}. Vui lòng kiểm tra lại đường dẫn video hoặc cài đặt thư viện.")