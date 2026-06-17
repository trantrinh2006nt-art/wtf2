import json
import torch
import numpy as np
import os
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

class HybridVideoSearch:
    def __init__(self, model_name="paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Hệ thống tìm kiếm kết hợp cả Dense (Vector) và Sparse (BM25)
        """
        print(f"[Dense] Đang tải mô hình Vector: {model_name}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=self.device)
        print(f"Đã tải xong lên {self.device}!")

        # Lưu trữ dữ liệu
        self.segments = []
        
        # Dữ liệu cho Dense
        self.dense_embeddings = None
        
        # Dữ liệu cho Sparse (BM25)
        self.bm25 = None
        self.tokenized_corpus = []

    def _tokenize(self, text):
        """
        Hàm tách từ cơ bản: Chuyển chữ thường, xóa dấu câu để BM25 đếm từ khóa chính xác.
        (Trong dự án thực tế với tiếng Việt, bạn có thể dùng thư viện 'pyvi' để tách từ tốt hơn)
        """
        text = text.lower()
        # Xóa các ký tự đặc biệt, chỉ giữ lại chữ và số
        text = re.sub(r'[^\w\s]', '', text)
        return text.split()

    def build_index(self, json_path):
        """
        Xây dựng cả 2 bộ Index (Vector và BM25) cùng lúc
        """
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Không tìm thấy {json_path}.")

        print("\nĐang đọc dữ liệu phụ đề...")
        with open(json_path, 'r', encoding='utf-8') as f:
            self.segments = json.load(f)

        texts = [seg["text"] for seg in self.segments]

        # 1. BUILD DENSE INDEX
        print(f"[Dense] Đang tạo vector cho {len(texts)} câu văn...")
        self.dense_embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        
        # 2. BUILD SPARSE (BM25) INDEX
        print(f"[Sparse] Đang tạo chỉ mục BM25...")
        self.tokenized_corpus = [self._tokenize(text) for text in texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        
        print("Hoàn tất xây dựng Hybrid Index!")

    def search(self, query, top_k=3, rrf_k=60):
        """
        Thực hiện tìm kiếm lai và gộp kết quả bằng thuật toán RRF
        rrf_k: Hằng số phạt (thường đặt là 60 theo các paper nghiên cứu chuẩn)
        """
        if self.dense_embeddings is None or self.bm25 is None:
            raise ValueError("Chưa có Index! Hãy chạy hàm build_index() trước.")

        # --- BƯỚC 1: TÌM KIẾM BẰNG DENSE (NGỮ NGHĨA) ---
        query_vector = self.model.encode([query], convert_to_numpy=True)
        dense_scores = cosine_similarity(query_vector, self.dense_embeddings)[0]
        # Xếp hạng Dense: Điểm cao nhất có rank = 1
        dense_sorted_indices = np.argsort(dense_scores)[::-1]
        dense_ranks = {idx: rank + 1 for rank, idx in enumerate(dense_sorted_indices)}

        # --- BƯỚC 2: TÌM KIẾM BẰNG SPARSE (TỪ KHÓA BM25) ---
        tokenized_query = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        # Xếp hạng BM25: Điểm cao nhất có rank = 1
        bm25_sorted_indices = np.argsort(bm25_scores)[::-1]
        bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(bm25_sorted_indices)}

        # --- BƯỚC 3: GỘP KẾT QUẢ BẰNG RRF (Reciprocal Rank Fusion) ---
        rrf_scores = {}
        for idx in range(len(self.segments)):
            # Thuật toán RRF: Điểm = 1 / (k + Xếp_hạng_bảng_1) + 1 / (k + Xếp_hạng_bảng_2)
            score = (1.0 / (rrf_k + dense_ranks[idx])) + (1.0 / (rrf_k + bm25_ranks[idx]))
            rrf_scores[idx] = score

        # Lấy Top K có điểm RRF cao nhất
        top_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

        results = []
        for idx in top_indices:
            seg = self.segments[idx]
            results.append({
                "start": seg["start"],
                "text": seg["text"],
                "rrf_score": float(rrf_scores[idx]),
                "dense_rank": dense_ranks[idx],
                "bm25_rank": bm25_ranks[idx]
            })
            
        return results


if __name__ == "__main__":
    JSON_DATA_PATH = "data/processed/video_thoi_su_subs.json"

    search_engine = HybridVideoSearch()
    search_engine.build_index(JSON_DATA_PATH)

    # Thử nghiệm truy vấn
    QUERY = "chiêu trò" 
    
    print(f"\n--- TÌM KIẾM HYBRID (DENSE + SPARSE) ---")
    print(f"Câu truy vấn: '{QUERY}'\n")
    
    results = search_engine.search(QUERY, top_k=3)
    
    for i, res in enumerate(results):
        time_start = res['start']
        mins, secs = divmod(time_start, 60)
        time_str = f"{int(mins):02d}:{int(secs):02d}"
        
        print(f"Top {i+1} [Điểm RRF: {res['rrf_score']:.4f}]:")
        print(f"  Thời gian: [{time_str}]")
        print(f"  Nội dung:  {res['text']}")
        print(f"  (Xếp hạng Dense: {res['dense_rank']} | Xếp hạng BM25: {res['bm25_rank']})")
        print("-" * 50)