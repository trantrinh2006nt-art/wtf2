import json
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os

class DenseVideoSearch:
    def __init__(self, model_name="paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Khởi tạo mô hình Embedding đa ngôn ngữ (hỗ trợ tiếng Việt).
        Lưu ý: Lộ trình Anh Long khuyên dùng BGE-M3 (BAAI/bge-m3), đó là mô hình SOTA.
        Nhưng để chạy thử mượt mà trên máy tính cá nhân ở bước này, 
        ta dùng bản MiniLM-L12-v2 (nhẹ, nhanh và vẫn khá chính xác).
        """
        print(f"Đang tải mô hình Embedding: {model_name}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=self.device)
        print(f"Đã tải xong lên {self.device}!")

        # Lưu trữ dữ liệu
        self.segments = []
        self.embeddings = None

    def build_index(self, json_path):
        """
        Đọc file JSON đã trích xuất từ Whisper và biến đổi toàn bộ text thành Vector Embeddings
        """
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Không tìm thấy file {json_path}. Bạn đã chạy bước Whisper chưa?")

        print("Đang đọc dữ liệu phụ đề...")
        with open(json_path, 'r', encoding='utf-8') as f:
            self.segments = json.load(f)

        # Trích xuất danh sách các câu nói
        texts = [seg["text"] for seg in self.segments]

        print(f"Đang chuyển đổi {len(texts)} câu văn thành Vector. Quá trình này chạy offline 1 lần...")
        # Encode các câu thành Embeddigns
        self.embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        print("Hoàn tất xây dựng Vector Index!")

    def search(self, query, top_k=3):
        """
        Tìm kiếm đoạn video dựa trên ngữ nghĩa của câu Query
        """
        if self.embeddings is None:
            raise ValueError("Chưa có Index! Hãy chạy hàm build_index() trước.")

        # 1. Biến câu query của người dùng thành Vector
        query_vector = self.model.encode([query], convert_to_numpy=True)

        # 2. Tính toán độ tương đồng (Cosine Similarity) giữa câu query và toàn bộ video
        # similarity_scores sẽ là một mảng chứa điểm số từ -1 đến 1 (càng gần 1 càng giống nhau)
        similarity_scores = cosine_similarity(query_vector, self.embeddings)[0]

        # 3. Lấy ra Top K kết quả có điểm cao nhất
        top_indices = np.argsort(similarity_scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            seg = self.segments[idx]
            results.append({
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
                "score": float(similarity_scores[idx])
            })
            
        return results

if __name__ == "__main__":
    # Trỏ vào file JSON mà bạn đã tạo ra từ file text_baseline.py trước đó
    JSON_DATA_PATH = "data/processed/video_thoi_su_subs.json"

    # Khởi tạo hệ thống
    search_engine = DenseVideoSearch()

    # Xây dựng kho dữ liệu vector (Chỉ mất vài giây với file nhỏ)
    search_engine.build_index(JSON_DATA_PATH)

    # THỬ NGHIỆM SỰ VI DIỆU CỦA AI
    # Hãy thử dùng một từ ĐỒNG NGHĨA với từ người ta nói trong video.
    # VD: Trong video nói "thời tiết", bạn hãy search "khí hậu"
    # VD: Trong video nói "tình hình kinh tế", bạn hãy search "tiền bạc thị trường"
    QUERY = "kinh phí" 
    
    print(f"\n--- TÌM KIẾM THEO NGỮ NGHĨA (DENSE RETRIEVAL) ---")
    print(f"Câu truy vấn: '{QUERY}'\n")
    
    results = search_engine.search(QUERY, top_k=3)
    
    for i, res in enumerate(results):
        time_start = res['start']
        mins, secs = divmod(time_start, 60)
        time_str = f"{int(mins):02d}:{int(secs):02d}"
        
        print(f"Top {i+1} (Độ khớp: {res['score']:.2f}):")
        print(f"  [{time_str}] - {res['text']}")
        print("-" * 50)