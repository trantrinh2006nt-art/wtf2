import os
import re
from google import genai

class KnowledgeGroundingEngine:
    def __init__(self, api_key):
        """
        Khởi tạo động cơ Nhận diện thực thể và Neo tri thức bằng Gemini.
        """
        print("Đang khởi tạo Knowledge Engine...")
        self.client = genai.Client(api_key=api_key)
        self.model_name = 'gemini-1.5-flash'

    def extract_and_ground_entities(self, query):
        """
        Bước 1 & 2: Phân tích câu hỏi, tìm thực thể đặc thù 
        và bổ sung các đặc điểm thị giác (Visual Attributes).
        """
        print(f"\n[Grounding] Đang phân tích thực thể cho truy vấn: '{query}'...")
        
        # Thiết kế prompt tập trung tối đa vào đặc điểm nhận diện thị giác cho CLIP
        prompt = f"""
        Bạn là một chuyên gia hỗ trợ hệ thống AI thị giác (Computer Vision) phân tích dữ liệu đặc thù Việt Nam.
        Câu truy vấn của người dùng là: "{query}"
        
        Nhiệm vụ:
        1. Xác định xem có "Thực thể" cụ thể nào (Tên người, Địa điểm nổi tiếng, Tổ chức) trong câu không?
        2. Nếu CÓ, hãy cung cấp từ 3-5 đặc điểm nhận diện thị giác đặc trưng nhất của thực thể đó (Ví dụ: khuôn mặt, màu áo thi đấu quen thuộc, số áo, kiểu tóc, dáng vẻ nổi bật) giúp mô hình CLIP dễ dàng tìm ra hình ảnh/video của họ.
        3. Nếu KHÔNG có thực thể cụ thể cần bổ sung tri thức, hãy trả về duy nhất chữ "NONE".

        Yêu cầu định dạng đầu ra:
        - Nếu không có thực thể: NONE
        - Nếu có thực thể: Chỉ viết một dòng ngắn gọn chứa các từ khóa thị giác, không giải thích dài dòng, không kể lịch sử.
        """
        
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt
            )
            knowledge = response.text.strip()
            
            # Khắc phục lỗi lọc chuỗi "NONE" (Dùng regex hoặc tìm kiếm an toàn hơn)
            if re.search(r'\bNONE\b', knowledge.upper()) or len(knowledge) == 0:
                print("[Grounding] Không tìm thấy thực thể đặc thù cần bổ sung tri thức.")
                return None
                
            print(f"[Grounding] Tri thức thị giác thu thập được:\n> {knowledge}")
            return knowledge
            
        except Exception as e:
            print(f"[Grounding] Lỗi khi trích xuất tri thức: {e}")
            return None

    def enrich_query(self, original_query, knowledge):
        """
        Bước 3: Gộp câu truy vấn gốc và các từ khóa thị giác mở rộng.
        """
        if not knowledge:
            return original_query
            
        # Làm sạch các ký tự xuống dòng nếu có để câu văn liền mạch
        clean_knowledge = knowledge.replace('\n', ' ').strip()
        enriched = f"{original_query}, {clean_knowledge}"
        return enriched


if __name__ == "__main__":
    GEMINI_API_KEY = "ĐIỀN_API_KEY_CỦA_BẠN_VÀO_ĐÂY"
    
    if GEMINI_API_KEY == "ĐIỀN_API_KEY_CỦA_BẠN_VÀO_ĐÂY":
        print("LỖI: Vui lòng điền GEMINI_API_KEY.")
        exit()

    grounder = KnowledgeGroundingEngine(api_key=GEMINI_API_KEY)

    # Thử nghiệm 1: Câu hỏi CÓ thực thể đặc thù Việt Nam
    QUERY_1 = "Cầu thủ Quang Hải ghi bàn"
    
    # Thử nghiệm 2: Câu hỏi KHÔNG CÓ thực thể (chung chung)
    QUERY_2 = "Một chiếc xe máy màu đỏ đang chạy trên đường"
    
    for query in [QUERY_1, QUERY_2]:
        print("\n==========================================")
        knowledge = grounder.extract_and_ground_entities(query)
        
        if knowledge:
            final_query = grounder.enrich_query(query, knowledge)
            print(f"\n[Kết quả] Câu truy vấn MỚI (để đưa vào FAISS/CLIP) là:\n=> {final_query}")
        else:
            print(f"\n[Kết quả] Dùng nguyên câu truy vấn GỐC:\n=> {query}")