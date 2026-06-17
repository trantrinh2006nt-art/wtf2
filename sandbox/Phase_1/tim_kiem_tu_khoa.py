import whisper
import json
import os

class VideoTextExtractor:
    def __init__(self, model_size="medium"):
        """
        Khởi tạo mô hình Whisper.
        Các size có thể dùng: 'tiny', 'base', 'small', 'medium', 'large'
        'small' là sự cân bằng tốt giữa tốc độ và độ chính xác cho tiếng Việt trên máy cá nhân.
        """
        print(f"Đang tải mô hình Whisper ({model_size})...")
        # Mô hình sẽ tự động dùng GPU nếu đã được setup PyTorch CUDA chuẩn
        self.model = whisper.load_model(model_size)
        print("Tải mô hình hoàn tất!")

    def extract_and_save_subtitles(self, video_path, output_json_path):
        """
        Trích xuất âm thanh từ video, nhận diện giọng nói (tiếng Việt/Anh) 
        và lưu kết quả thành file JSON.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Không tìm thấy video tại: {video_path}")

        print(f"Đang phân tích âm thanh từ video: {video_path}...")
        
        # Hàm transcribe tự động xử lý việc tách audio từ mp4 và nhận diện ngôn ngữ
        result = self.model.transcribe(video_path)
        
        # Tạo cấu trúc dữ liệu chuẩn (Giống như yêu cầu "segments schema" ở Buổi 4 của Mentor)
        segments_data = []
        for segment in result["segments"]:
            segments_data.append({
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"].strip()
            })

        # Lưu dữ liệu offline để sau này search (Không phải chạy lại model mỗi lần search)
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(segments_data, f, ensure_ascii=False, indent=4)
            
        print(f"Đã lưu thành công {len(segments_data)} đoạn hội thoại vào {output_json_path}")
        return segments_data

    def simple_text_search(self, json_path, query):
        """
        Một thuật toán search cực kỳ cơ bản (Keyword matching).
        Đây là bước đệm trước khi bạn học BM25 hoặc Dense Retrieval ở Buổi 2.
        """
        with open(json_path, 'r', encoding='utf-8') as f:
            segments = json.load(f)

        query = query.lower()
        results = []
        
        for seg in segments:
            if query in seg["text"].lower():
                results.append(seg)
                
        return results


if __name__ == "__main__":
    MY_VIDEO_PATH = "data/raw/thoi_su.mp4" 

    OUTPUT_JSON = "data/processed/video_thoi_su_subs.json"

    extractor = VideoTextExtractor(model_size="medium")
    
    # BƯỚC 1: Xử lý dữ liệu offline (Chỉ chạy 1 lần)
    # Bước này có thể mất thời gian tùy độ dài video
    print("\n--- BƯỚC 1: TIỀN XỬ LÝ (OFFLINE) ---")
    extractor.extract_and_save_subtitles(MY_VIDEO_PATH, OUTPUT_JSON)
    
    # BƯỚC 2: Tìm kiếm (Chạy siêu nhanh vì dữ liệu đã thành Text)
    print("\n--- BƯỚC 2: TÌM KIẾM ---")
    
    # Thử gõ một từ/câu mà bạn biết chắc người trong video có nói
    QUERY = "kinh phí" 
    
    search_results = extractor.simple_text_search(OUTPUT_JSON, QUERY)
    
    print(f"\nKết quả tìm kiếm cho: '{QUERY}'")
    if not search_results:
         print("Không tìm thấy kết quả nào.")
    else:
        for res in search_results:
            time_start = res['start']
            mins, secs = divmod(time_start, 60)
            time_str = f"{int(mins):02d}:{int(secs):02d}"
            print(f"[{time_str}] - Nội dung: {res['text']}")