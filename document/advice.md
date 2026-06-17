KIẾN TRÚC PIPELINE LAI TẠO HOÀN HẢO (AI CHALLENGE 2026)

Kiến trúc này là sự kết hợp (merge) giữa khả năng chịu tải siêu tốc của hệ thống Offline/Online và sức mạnh xử lý đa phương thức sâu của Logic Thi đấu VBS/LSC.

Hệ thống được chia thành 2 khối chính để đảm bảo: Xử lý triệt để dữ liệu tiếng Việt & Âm thanh (Offline) và Truy xuất, rẽ nhánh siêu tốc (Online).

SƠ ĐỒ HỆ THỐNG (MERMAID ARCHITECTURE)

graph TD
    %% OFFLINE PHASE
    subgraph OFFLINE [GIAI ĐOẠN 1: OFFLINE - XỬ LÝ & LẬP CHỈ MỤC]
        style OFFLINE fill:#f0f8ff,stroke:#0066cc,stroke-width:2px
        
        Raw[Raw Videos .mp4] --> Segment[Canonicalize & Split]
        
        Segment --> P1(PhoWhisper <br/> ASR Tiếng Việt)
        Segment --> P2(CLAP / AudioCLIP <br/> Âm thanh môi trường)
        Segment --> P3(VietOCR <br/> Text trên hình)
        Segment --> P4(InternVideo2 <br/> Chuỗi Hành Động)
        Segment --> P5(SigLIP2 <br/> Khung hình tĩnh)
        
        P1 & P2 & P3 & P4 & P5 --> Align[Temporal Alignment <br/> Căn chỉnh đồng bộ thời gian]
        
        Align --> Indexing{Lưu trữ FAISS / HNSW}
        
        Indexing --> I1[(Sparse Text Index <br/> BM25)]
        Indexing --> I2[(Dense Text Index <br/> BGE-M3)]
        Indexing --> I3[(Visual/Temporal Index)]
        Indexing --> I4[(Audio Event Index)]
    end

    %% ONLINE PHASE
    subgraph ONLINE [GIAI ĐOẠN 2: ONLINE - TRUY XUẤT & RẼ NHÁNH THI ĐẤU]
        style ONLINE fill:#f5fffa,stroke:#2e8b57,stroke-width:2px
        
        Q[User Query <br/> Text/Image/Video] --> T1[TẦNG 1: Query Analyzer LLM]
        
        T1 -->|Phân rã Intent| Routes{Routing & Expansion}
        Routes -->|Có Thực thể VN| EG(Entity Grounding - Wikidata)
        Routes -->|Mở rộng ngữ cảnh| HyDE(HyDE Expansion)
        
        EG & HyDE --> T2[TẦNG 2: High-Speed Retrieval]
        
        T2 -.-> I1 & I2 & I3 & I4
        
        T2 --> Fusion[Candidate Fusion <br/> Cross-Modal RRF]
        Fusion --> Top100[Top 100 Candidates]
        
        Top100 --> T3{TẦNG 3: Phân Luồng Track}
        
        %% Nhánh Tự Động
        T3 -->|Track Tự Động| Auto[Cross-Encoder <br/> bge-reranker]
        Auto --> CRAG[Fast CRAG Evaluator]
        CRAG --> Out1((Auto Output <br/> Dưới 2 giây))
        
        %% Nhánh Bán Tự Động
        T3 -->|Track Truyền Thống| Semi[LVLM Reranker <br/> Gemini Vision]
        Semi --> UI[Interactive UI Dashboard <br/> Sketch/Color/Timeline]
        UI -->|Negative/Positive| Feedback(Human Feedback)
        Feedback -.-> T1
        UI --> Out2((Final Evidence Output))
    end


DIỄN GIẢI CHI TIẾT KIẾN TRÚC

KHỐI 1: OFFLINE (Chuẩn bị Vũ khí)

Mọi xử lý tốn thời gian đều được "nén" vào đây để tối ưu hóa Latency khi thi đấu.

Nâng cấp "Giác quan": * Ngoài PhoWhisper (Nghe giọng nói) và VietOCR (Đọc chữ), hệ thống được trang bị thêm CLAP/AudioCLIP để nghe âm thanh môi trường (tiếng nổ, còi xe).

Thay vì chỉ dùng SigLIP2 (nhìn ảnh tĩnh), bổ sung InternVideo2 để phân tích hành động theo chuỗi thời gian (ví dụ: hành vi trộm cắp, chạy trốn).

Temporal Alignment: Tất cả các luồng dữ liệu (Audio, Action, Text, OCR) được căn chỉnh lên cùng một trục thời gian có độ dốc (overlap) để không bỏ lót bất kỳ mili-giây chứng cứ nào.

Indexing: Lưu trữ sẵn sàng dưới dạng các Vector Database (FAISS/HNSW).

KHỐI 2: ONLINE (Tốc độ & Trí tuệ)

Chia làm 3 Tầng xử lý logic rõ ràng, đáp ứng linh hoạt các luật chơi của AI Challenge.

TẦNG 1: Hiểu Truy Vấn & Bóc Tách (Query Parsing)

Nhận truy vấn từ người dùng và dùng LLM chia nhỏ thành các cụm: visual_query, temporal_query, audio_query, ocr_text.

Tự động kích hoạt Entity Grounding nếu phát hiện tên riêng địa danh Việt Nam, kết hợp HyDE để mở rộng truy vấn.

TẦNG 2: Truy Xuất Siêu Tốc (Retrieval & Fusion)

Bắn các truy vấn đã được bóc tách vào đúng Index tương ứng trong khối Offline.

Sử dụng RRF (Reciprocal Rank Fusion) để tính tổng điểm chéo giữa Âm thanh, Hình ảnh và Văn bản, lọc ra Top 100 kết quả tiềm năng nhất.

TẦNG 3: Lọc Sâu & Rẽ Nhánh (Reranking & Competition Tracks)

Đây là điểm khác biệt quyết định chiến thắng, hệ thống tự tách luồng tùy thuộc vào Track thi đấu:

Track Tự Động (Bot vs Bot): Tốc độ là vua. Không dùng LLM thị giác nặng nề. Top 100 được ném qua mô hình bge-reranker gọn nhẹ. CRAG Evaluator check nhanh logic và xuất kết quả ngay lập tức (Độ trễ < 2 giây).

Track Truyền Thống (Người dùng thi đấu): Chấp nhận độ trễ để đổi lấy chính xác tuyệt đối. Đẩy Top ứng viên qua Gemini Vision / GPT-4o để soi chi tiết. Đặc biệt, kết quả được hiển thị trên Interactive UI Dashboard. Tại đây, con người có thể vẽ phác thảo bổ sung, lọc màu sắc, và feedback "Đúng/Sai" để hệ thống tự động cuộn lại vòng lặp tìm kiếm (Self-Correction).