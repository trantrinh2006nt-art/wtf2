```mermaid
graph TD
    %% ================= ĐỊNH DẠNG STYLE =================
    classDef offline fill:#f4f9ff,stroke:#1a73e8,stroke-width:2px,stroke-dasharray: 5 5
    classDef online fill:#f0fdf4,stroke:#16a34a,stroke-width:2px,stroke-dasharray: 5 5
    classDef db fill:#fef08a,stroke:#ca8a04,stroke-width:2px
    classDef loop fill:#fef2f2,stroke:#ef4444,stroke-width:2px,stroke-dasharray: 3 3
    classDef final fill:#dcfce7,stroke:#22c55e,stroke-width:3px

    %% ================= OFFLINE PHASE =================
    subgraph OFFLINE [GIAI ĐOẠN 1: OFFLINE - Tiền xử lý & Lập chỉ mục không gian]
        
        Raw[Raw video .mp4] --> Split[Adaptive Scene Splitting & Keyframes<br/>Phân mảnh động theo sự kiện - Thuật toán DAKE]
        
        Split --> S1(SigLIP2<br/>Đặc trưng Khung hình Tĩnh)
        Split --> S2(InternVideo-Next<br/>Đặc trưng Không gian - Thời gian)
        Split --> S3(PaddleOCR & Co-DETR<br/>Văn bản tĩnh & Bounding Boxes)
        Split --> S4(CLAP<br/>Sự kiện Âm thanh môi trường)
        Split --> S5(PhoWhisper<br/>ASR - Hội thoại Tiếng Việt)
        
        S1 & S2 & S3 & S4 & S5 --> Align[Temporal Alignment<br/>Đồng bộ hóa các trục thời gian]
        
        Align --> Captioning[Surrogate Text Generation<br/>Mạng Video Captioning sinh<br/>Văn bản đại diện cho Video]
        
        Align & Captioning --> Storage{Hệ quản trị CSDL Milvus<br/>Lưu trữ Vector HNSW & Parquet}
        
        Storage --> I1[(BM25<br/>Sparse Index)]
        Storage --> I2[(BGE-M3 Dense<br/>Bao gồm Surrogate Text)]
        Storage --> I3[(Static Frame<br/>SigLIP2 Index)]
        Storage --> I4[(Action Video<br/>InternVideo Index)]
        Storage --> I5[(Audio Event<br/>CLAP Index)]
    end
    class OFFLINE offline

    %% ================= ONLINE PHASE =================
    subgraph ONLINE [GIAI ĐOẠN 2: ONLINE - Truy vấn, Truy xuất & Tái xếp hạng]
        
        Query[User Query: Text/Image/Audio] --> Parser[Query Analyzer LLM<br/>Phân tích & Lập chiến lược]
        Parser --> Route[Routing & Expansion]
        
        Route -->|Mở rộng ngữ cảnh ảo| HyDE[HyDE bằng Gemini 1.5]
        Route -->|Neo thực thể| Entity[Entity Grounding bằng Wikidata]
        
        HyDE & Entity --> Search[High-Speed Hybrid Retrieval<br/>Tìm kiếm đa luồng song song]
        
        %% Kết nối truy xuất
        Search -.-> I1 & I2 & I3 & I4 & I5
        
        Search --> Fusion[Reciprocal Rank Fusion - RRF<br/>Dung hợp điểm số nghịch đảo khoa học]
        Fusion --> Top100[Top 100 Ứng viên<br/>Đã cân bằng Thị giác, Âm thanh, Văn bản]
        
        Top100 --> Track{Định tuyến Track Thi Đấu}
        
        %% --------- NHÁNH TỰ ĐỘNG (AUTOMATED TRACK) ---------
        Track -->|Track Tự Động| AutoRerank[Text-based Cross-Encoder<br/>bge-reranker-v2-m3<br/>So khớp: Query vs Surrogate Text]
        
        AutoRerank --> CRAG_Eval{CRAG Evaluator<br/>Đánh giá độ tin cậy của Top kết quả}
        
        CRAG_Eval -->|Low Confidence / Lỗi Logic| Corrective[Corrective Action / Agentic RAG<br/>Khởi tạo truy vấn phụ / Web Search]
        Corrective -.->|Vòng lặp tự động| Search
        class Corrective loop
        
        CRAG_Eval -->|High Confidence| Out1(((Auto Output<br/>Độ trễ < 2s)))
        class Out1 final
        
        %% --------- NHÁNH TRUYỀN THỐNG (INTERACTIVE TRACK) ---------
        Track -->|Track Tương Tác| Semi1[LVLM Reranker<br/>GPT-4o / Qwen2-VL]
        Semi1 --> Semi2[Interactive UI Dashboard<br/>Trục thời gian, Pivot Keyframes, Sketch]
        
        Semi2 --> Feedback{Human-in-the-loop<br/>Chuyên gia đánh giá}
        
        Feedback -->|Negative: Trượt/Sai đối tượng| CorrectiveUser[Điều chỉnh trọng số vector / Negative Prompt]
        CorrectiveUser -.->|Vòng lặp tương tác| Search
        class CorrectiveUser loop
        
        Feedback -->|Positive: Xác nhận| Out2(((Final Evidence Output<br/>Chính xác 100%)))
        class Out2 final
    end
    class ONLINE online
```