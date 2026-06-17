import json
import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class FaissVideoDatabase:
    def __init__(self, model_name="paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Khởi tạo hệ thống Database Vector sử dụng FAISS.
        FAISS giúp tìm kiếm hàng triệu vector chỉ trong vài mili-giây.
        """
        print(f"Đang tải mô hình Embedding: {model_name}...")
        self.model = SentenceTransformer(model_name)
        # Lấy số chiều (dimension) của vector do mô hình tạo ra (ví dụ: 384)
        self.dimension = self.model.get_sentence_embedding_dimension()
        
        # Sử dụng thuật toán IndexFlatIP (Inner Product) để tính Cosine Similarity
        # Đây là index cơ bản nhất, nếu dữ liệu quá lớn (hàng chục triệu), ta sẽ dùng IndexIVFFlat
        self.index = faiss.IndexFlatIP(self.dimension)
        self.segments = []

    def build_and_save_index(self, json_path, index_save_path):
        """
        Đọc text, biến thành Vector, đưa vào FAISS và LƯU XUỐNG Ổ CỨNG.
        Việc này giúp lần sau mở app không cần build lại.
        """
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Không tìm thấy file {json_path}")

        print("Đang đọc dữ liệu phụ đề...")
        with open(json_path, 'r', encoding='utf-8') as f:
            self.segments = json.load(f)

        texts = [seg["text"] for seg in self.segments]

        print(f"Đang chuyển đổi {len(texts)} câu văn thành Vector...")
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        
        # Quan trọng: Để Inner Product hoạt động như Cosine Similarity, ta phải normalize vector
        faiss.normalize_L2(embeddings)
        
        # Nạp dữ liệu vào CSDL FAISS
        self.index.add(embeddings)
        print(f"Đã nạp {self.index.ntotal} vectors vào FAISS.")

        # Lưu index xuống đĩa
        faiss.write_index(self.index, index_save_path)
        
        # Lưu lại metadata (text, timestamp)
        metadata_path = index_save_path.replace(".index", "_meta.json")
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.segments, f, ensure_ascii=False)
            
        print(f"Đã lưu Database tại: {index_save_path} và {metadata_path}")

    def load_index(self, index_saved_path):
        """
        Load Database từ ổ cứng lên RAM siêu nhanh.
        """
        metadata_path = index_saved_path.replace(".index", "_meta.json")
        
        if not os.path.exists(index_saved_path) or not os.path.exists(metadata_path):
            raise FileNotFoundError("Không tìm thấy file Database. Hãy chạy build_and_save_index trước!")
            
        print(f"Đang tải FAISS Index từ {index_saved_path}...")
        self.index = faiss.read_index(index_saved_path)
        
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.segments = json.load(f)
            
        print(f"Tải thành công! Hệ thống đang có {self.index.ntotal} bản ghi.")

    def search(self, query, top_k=3):
        """
        Tìm kiếm siêu tốc trong không gian hàng triệu Vector
        """
        # 1. Mã hóa câu hỏi thành Vector
        query_vector = self.model.encode([query], convert_to_numpy=True)
        
        # 2. Chuẩn hóa Vector câu hỏi (bắt buộc khi dùng IndexFlatIP)
        faiss.normalize_L2(query_vector)
        
        # 3. Truy vấn FAISS (trả về điểm số D và vị trí I)
        scores, indices = self.index.search(query_vector, top_k)
        
        results = []
        for j, idx in enumerate(indices[0]):
            if idx == -1: # Không tìm thấy đủ top_k
                continue
                
            seg = self.segments[idx]
            results.append({
                "start": seg["start"],
                "text": seg["text"],
                "score": float(scores[0][j])
            })
            
        return results


if __name__ == "__main__":
    # Đường dẫn file json cũ và đường dẫn file database mới
    JSON_DATA_PATH = "data/processed/video_thoi_su_subs.json"
    FAISS_DB_PATH = "data/processed/video_database.index"

    db = FaissVideoDatabase()
    
    # KỊCH BẢN 1: TẠO DATABASE (Chỉ cần chạy 1 lần)
    print("\n--- BƯỚC 1: XÂY DỰNG DATABASE ---")
    if not os.path.exists(FAISS_DB_PATH):
        db.build_and_save_index(JSON_DATA_PATH, FAISS_DB_PATH)
    else:
        print("Database đã tồn tại, bỏ qua bước xây dựng.")

    # KỊCH BẢN 2: MỞ DATABASE VÀ TÌM KIẾM
    print("\n--- BƯỚC 2: TÌM KIẾM ---")
    # Khởi tạo một đối tượng mới hoàn toàn để giả lập việc bạn tắt máy mở lại
    search_engine = FaissVideoDatabase() 
    search_engine.load_index(FAISS_DB_PATH)
    
    QUERY = "chiêu trò"
    print(f"\nTruy vấn: '{QUERY}'")
    results = search_engine.search(QUERY, top_k=3)
    
    for i, res in enumerate(results):
        print(f"Top {i+1} [Điểm: {res['score']:.4f}]: {res['text']} (Giây: {res['start']})")