import json
import warnings
from pathlib import Path

# Tắt một số warning không cần thiết của FP16 khi chạy trên CPU/GPU nhỏ
warnings.filterwarnings("ignore")

import whisper

def extract_asr(video_path: Path, output_json_path: Path, model_name: str = "medium"):
    """
    Trích xuất toàn bộ ASR (lời nói) từ video sử dụng Whisper gốc.
    """
    print(f"Bat dau qua trinh trich xuat ASR tu: {video_path.name}")
    print(f"Dang tai model Whisper ({model_name})... (Lan dau co the mat vai phut tai model)")
    
    # Load model (tự động chọn GPU nếu có, nếu không thì CPU)
    # Nếu máy yếu hoặc ít VRAM, bạn có thể đổi thành 'base' hoặc 'small'
    model = whisper.load_model(model_name)
    print("Da tai model thanh cong. Bat dau phien am...")
    
    # Transcribe: Whisper tự động trích xuất âm thanh từ file mp4
    result = model.transcribe(str(video_path), language="vi", verbose=False)
    
    # Định dạng lại dữ liệu
    segments_data = []
    for segment in result.get("segments", []):
        segments_data.append({
            "start": round(segment["start"], 2),
            "end": round(segment["end"], 2),
            "text": segment["text"].strip()
        })
    
    # Lưu xuống thư mục data/processed
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(segments_data, f, ensure_ascii=False, indent=4)
        
    print(f"Phien am hoan tat! Da luu {len(segments_data)} phan doan vao {output_json_path}")

if __name__ == "__main__":
    # Cấu hình đường dẫn
    BASE_DIR = Path(__file__).resolve().parent.parent
    VIDEO_PATH = BASE_DIR / "dataset" / "batch" / "videos" / "videos_k01" / "K01_V001.mp4"
    OUTPUT_PATH = BASE_DIR / "data" / "processed" / "asr_transcripts.json"
    
    if not VIDEO_PATH.exists():
        print(f"❌ Không tìm thấy video tại: {VIDEO_PATH}")
    else:
        # Gọi hàm trích xuất
        extract_asr(VIDEO_PATH, OUTPUT_PATH, model_name="base") # Dùng model base cho nhanh, có thể chỉnh lên medium
