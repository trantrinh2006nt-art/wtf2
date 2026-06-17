import os
import cv2
import re
from PIL import Image
from google import genai
from visual_indexer import VisualDatabase

class LVLMReranker:
    def __init__(self, api_key):
        """
        Khởi tạo Giám khảo LVLM bằng mô hình Gemini 2.5 Flash.
        Sử dụng SDK mới: thư viện `google-genai`
        """
        print("Đang khởi tạo Giám khảo LVLM (Gemini 2.5 Flash)...")
        self.client = genai.Client(api_key=api_key)
        self.model_name = 'gemini-2.5-flash'

    def _extract_frame(self, video_path, timestamp_sec):
        """
        Cắt đúng 1 bức ảnh từ video tại thời điểm timestamp để gửi cho Gemini.
        """
        if not os.path.exists(video_path):
            print(f"[Cảnh báo] Không tìm thấy video: {video_path}")
            return None

        cap = cv2.VideoCapture(video_path)
        # Nhảy tới đúng giây đó (tính bằng mili-giây)
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000)
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(frame_rgb)
        
        print(f"[Cảnh báo] Không thể cắt frame tại {timestamp_sec}s của {video_path}")
        return None

    def rerank_results(self, query, initial_results, base_video_dir="data/raw/"):
        """
        Nhận vào danh sách kết quả sơ bộ từ FAISS, dùng Gemini chấm điểm lại.
        """
        reranked_results = []
        
        print(f"\n[Reranker] Bắt đầu chấm điểm lại {len(initial_results)} khung hình bằng LVLM...")
        
        for i, res in enumerate(initial_results):
            video_full_path = os.path.join(base_video_dir, res['video'])
            
            # 1. Trích xuất bức ảnh gốc
            image = self._extract_frame(video_full_path, res['timestamp'])
            if image is None:
                res['lvlm_score'] = 0.0
                reranked_results.append(res)
                continue

            # 2. Xây dựng Prompt
            prompt = f"""
            Bạn là một giám khảo AI khắt khe chuyên phân tích bằng chứng video.
            Truy vấn của người dùng là: "{query}"
            
            Hãy nhìn kỹ vào bức ảnh đính kèm. Bức ảnh này có nội dung khớp với truy vấn trên ở mức độ nào?
            Chấm điểm từ 0 đến 100. 
            Tuyệt đối CHỈ TRẢ VỀ MỘT CON SỐ DUY NHẤT, không giải thích, không viết thêm bất kỳ chữ nào khác.
            """
            
            try:
                # 3. Gửi ẢNH và TEXT cho Gemini
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=[image, prompt]
                )
                
                # 4. Ép kiểu an toàn bằng Regex (Tìm chuỗi số nguyên hoặc thập phân)
                raw_text = response.text.strip()
                match = re.search(r'\d+(\.\d+)?', raw_text)
                new_score = float(match.group()) if match else 0.0
                
            except Exception as e:
                print(f"[Lỗi API] ở frame {res['timestamp']}s: {e}")
                new_score = 0.0

            print(f" - Frame tại {res['timestamp']}s: Điểm cũ (CLIP): {res['score']:.2f} -> Điểm mới (LVLM): {new_score}")
            
            # Lưu lại kết quả với điểm số mới
            res['lvlm_score'] = new_score
            reranked_results.append(res)
            
        # 5. Sắp xếp lại danh sách theo điểm mới của Gemini từ cao xuống thấp
        reranked_results.sort(key=lambda x: x.get('lvlm_score', 0), reverse=True)
        return reranked_results

# ==========================================
# KỊCH BẢN TÌM KIẾM 2 GIAI ĐOẠN (TWO-STAGE)
# ==========================================
if __name__ == "__main__":
    GEMINI_API_KEY = "ĐIỀN_API_KEY_CỦA_BẠN_VÀO_ĐÂY"
    
    if GEMINI_API_KEY == "ĐIỀN_API_KEY_CỦA_BẠN_VÀO_ĐÂY":
        print("LỖI: Vui lòng điền GEMINI_API_KEY.")
        exit()

    VISUAL_DB_PATH = "data/processed/visual_database.index"
    QUERY = "người đàn ông mặc đồ vest đen đang phát biểu"

    print("\n--- GIAI ĐOẠN 1: KÉO LƯỚI (FAISS + CLIP) ---")
    visual_db = VisualDatabase()
    # Hãy đảm bảo hàm load_database và search_by_text hoạt động đúng
    visual_db.load_database(VISUAL_DB_PATH)
    
    initial_candidates = visual_db.search_by_text(QUERY, top_k=5) 
    
    print("\n--- GIAI ĐOẠN 2: TINH LỌC BẰNG GEMINI (RERANKING) ---")
    reranker = LVLMReranker(api_key=GEMINI_API_KEY)
    
    final_results = reranker.rerank_results(QUERY, initial_candidates)
    
    print("\n==========================================")
    print("🏆 KẾT QUẢ CHUNG CUỘC TỐT NHẤT 🏆")
    for i, res in enumerate(final_results[:3]):
        mins, secs = divmod(res['timestamp'], 60)
        print(f"Top {i+1}: Video {res['video']} | Thời điểm: {int(mins):02d}:{int(secs):02d}")
        print(f"   => Điểm LVLM: {res.get('lvlm_score', 0)}/100")
        print("------------------------------------------")