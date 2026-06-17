import os
# IMPORT THƯ VIỆN MỚI CỦA GOOGLE
from google import genai
from tim_kiem_lai_RRF import HybridVideoSearch 

class HyDESearchEngine:
    def __init__(self, api_key):
        """
        Hệ thống tích hợp LLM để tạo Hypothetical Document (Tài liệu giả định)
        """
        print("Đang khởi tạo LLM (Gemini - SDK Mới)...")
        # Cách khởi tạo Client mới của Google GenAI
        self.client = genai.Client(api_key=api_key)
        
        # Có thể dùng gemini-2.5-flash hoặc gemini-1.5-flash
        self.model_name = 'gemini-2.5-flash' 
        
        # Khởi tạo cỗ máy tìm kiếm Hybrid từ bài trước
        self.hybrid_engine = HybridVideoSearch()

    def build_index(self, json_path):
        # Tái sử dụng hàm build_index của HybridVideoSearch
        self.hybrid_engine.build_index(json_path)

    def _generate_hypothetical_document(self, query):
        """
        Prompt Engineering cơ bản: Yêu cầu LLM viết một đoạn mô tả chi tiết dựa trên từ khóa.
        """
        prompt = f"""
        Bạn là một trợ lý ảo chuyên phân tích video tin tức, thời sự và an ninh.
        Người dùng đang muốn tìm kiếm đoạn video có nội dung: "{query}".
        
        Hãy tưởng tượng bạn đang xem đoạn video đó, hãy miêu tả chi tiết những gì 
        đang diễn ra trong khung hình (khoảng 2-3 câu). 
        Không cần mở bài hay kết bài, chỉ cần viết thẳng vào đoạn miêu tả cảnh quay.
        """
        
        print(f"\n[HyDE] Đang nhờ LLM tưởng tượng ngữ cảnh cho: '{query}'...")
        
        # Cú pháp gọi API mới của thư viện google-genai
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )
        hypo_doc = response.text.strip()
        
        return hypo_doc

    def search(self, query, top_k=3):
        """
        Quy trình HyDE:
        Query gốc -> LLM -> Document giả định -> Hybrid Search -> Kết quả
        """
        # 1. LLM tạo ra tài liệu giả định
        hypothetical_doc = self._generate_hypothetical_document(query)
        print(f"[HyDE] LLM đã tạo ra đoạn văn giả định:\n> \"{hypothetical_doc}\"\n")
        
        # 2. Dùng tài liệu giả định này để đi tìm kiếm thực tế trong Database
        print("[HyDE] Đang tìm kiếm sự tương đồng trong hệ thống Hybrid...")
        results = self.hybrid_engine.search(hypothetical_doc, top_k=top_k)
        
        return results

# ==========================================
# CÁCH CHẠY THỬ CHƯƠNG TRÌNH
# ==========================================
if __name__ == "__main__":
    # Điền API Key của bạn vào đây
    GEMINI_API_KEY = "ĐIỀN_API_KEY_CỦA_BẠN_VÀO_ĐÂY"
    
    if GEMINI_API_KEY == "ĐIỀN_API_KEY_CỦA_BẠN_VÀO_ĐÂY":
        print("LỖI: Bạn chưa điền GEMINI_API_KEY. Vui lòng tạo key tại Google AI Studio và điền vào code.")
        exit()

    JSON_DATA_PATH = "data/processed/video_thoi_su_subs.json"

    # Khởi tạo hệ thống HyDE
    search_system = HyDESearchEngine(api_key=GEMINI_API_KEY)
    
    # Load dữ liệu (Mất chút thời gian tạo Index như bài trước)
    search_system.build_index(JSON_DATA_PATH)

    # Thử nghiệm với một câu truy vấn RẤT NGẮN
    QUERY = "nguy cơ lừa đảo" 
    
    print(f"\n--- BẮT ĐẦU TRUY VẤN: '{QUERY}' ---")
    results = search_system.search(QUERY, top_k=3)
    
    print(f"\n--- KẾT QUẢ TỐT NHẤT ---")
    for i, res in enumerate(results):
        time_start = res['start']
        mins, secs = divmod(time_start, 60)
        time_str = f"{int(mins):02d}:{int(secs):02d}"
        
        print(f"Top {i+1}:")
        print(f"  Thời gian: [{time_str}]")
        print(f"  Nội dung:  {res['text']}")
        print(f"  (Điểm RRF: {res['rrf_score']:.4f})")
        print("-" * 50)