import cv2
import torch
import faiss
import json
import os
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

class VisualDatabase:
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        """
        Khởi tạo hệ thống Database Hình ảnh sử dụng CLIP + FAISS.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Đang tải mô hình Vision ({model_name}) lên {self.device}...")
        
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
        # Lấy kích thước vector của mô hình CLIP (thường là 512)
        self.dimension = self.model.config.projection_dim
        
        # Khởi tạo FAISS CPU cho hình ảnh
        self.index = faiss.IndexFlatIP(self.dimension)
        self.frames_metadata = []

    def extract_and_embed_video(self, video_path, sample_rate=1):
        """
        Đọc video, trích xuất frame mỗi giây và biến thành Vector ngay lập tức.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

        print(f"Đang xử lý hình ảnh từ video: {video_path}...")
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(fps / sample_rate)
        
        count = 0
        batch_images = []
        batch_timestamps = []
        
        # Đọc video
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Lấy 1 frame mỗi giây
            if count % frame_interval == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(frame_rgb)
                
                batch_images.append(pil_img)
                batch_timestamps.append(count / fps)
                
            count += 1
            
            # Xử lý theo batch nhỏ (ví dụ 32 ảnh một lần) để tránh tràn RAM GPU
            if len(batch_images) == 32:
                self._process_batch(batch_images, batch_timestamps, video_path)
                batch_images, batch_timestamps = [], []

        # Xử lý nốt batch cuối cùng nếu còn dư
        if batch_images:
            self._process_batch(batch_images, batch_timestamps, video_path)

        cap.release()
        print("Trích xuất và nhúng (embedding) hình ảnh hoàn tất!")

    def _process_batch(self, images, timestamps, video_path):
        """Hàm nội bộ: Đẩy hình ảnh qua CLIP để lấy Vector và đưa vào FAISS"""
        inputs = self.processor(images=images, return_tensors="pt", padding=True).to(self.device)
        
        with torch.no_grad():
            image_features = self.model.get_image_features(**inputs)
            
        # Đưa về CPU và numpy array
        embeddings = image_features.cpu().numpy()
        
        # Chuẩn hóa Vector cho IndexFlatIP
        faiss.normalize_L2(embeddings)
        
        # Thêm vào FAISS
        self.index.add(embeddings)
        
        # Lưu Metadata
        for ts in timestamps:
            self.frames_metadata.append({
                "video_file": os.path.basename(video_path),
                "timestamp": ts,
                "type": "visual"
            })

    def save_database(self, index_path):
        faiss.write_index(self.index, index_path)
        meta_path = index_path.replace(".index", "_meta.json")
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(self.frames_metadata, f, indent=4)
        print(f"Đã lưu Visual Database tại: {index_path}")

    def load_database(self, index_path):
        meta_path = index_path.replace(".index", "_meta.json")
        self.index = faiss.read_index(index_path)
        with open(meta_path, 'r', encoding='utf-8') as f:
            self.frames_metadata = json.load(f)
        print(f"Đã tải {self.index.ntotal} vector hình ảnh.")

    def search_by_text(self, text_query, top_k=3):
        """
        Tìm kiếm khung hình video bằng câu văn bản mô tả (Zero-shot text-to-image)
        """
        print(f"\nĐang tìm kiếm hình ảnh cho query: '{text_query}'...")
        # Mã hóa câu Query (Text) thành cùng không gian Vector với Hình ảnh
        inputs = self.processor(text=[text_query], return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            
        query_vector = text_features.cpu().numpy()
        faiss.normalize_L2(query_vector)
        
        # Tìm kiếm trong FAISS
        scores, indices = self.index.search(query_vector, top_k)
        
        results = []
        for j, idx in enumerate(indices[0]):
            if idx != -1:
                meta = self.frames_metadata[idx]
                results.append({
                    "timestamp": meta["timestamp"],
                    "video": meta["video_file"],
                    "score": float(scores[0][j])
                })
        return results

# ==========================================
# CÁCH CHẠY THỬ CHƯƠNG TRÌNH
# ==========================================
if __name__ == "__main__":
    # Đảm bảo bạn có file video trong thư mục
    MY_VIDEO = "data/raw/thoi_su.mp4"
    VISUAL_DB_PATH = "data/processed/visual_database.index"

    db = VisualDatabase()
    
    # 1. TẠO DATABASE (Chỉ chạy 1 lần)
    if not os.path.exists(VISUAL_DB_PATH):
        db.extract_and_embed_video(MY_VIDEO, sample_rate=1) # 1 frame/giây
        db.save_database(VISUAL_DB_PATH)
    else:
        db.load_database(VISUAL_DB_PATH)

    # 2. THỬ TÌM KIẾM BẰNG MÔ TẢ HÌNH ẢNH
    # Chú ý: CLIP gốc hiểu tiếng Anh tốt nhất. Nên dịch query sang tiếng Anh.
    QUERY = "a person wearing a green suit" # Ví dụ: Tìm "một người mặc áo vest"
    
    results = db.search_by_text(QUERY)
    for i, res in enumerate(results):
        mins, secs = divmod(res['timestamp'], 60)
        print(f"Top {i+1} [Điểm: {res['score']:.2f}]: {res['video']} tại {int(mins):02d}:{int(secs):02d}")