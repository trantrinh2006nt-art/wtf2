12 buổi huấn luyện về "Video News Evidence Retrieval — Research, Engineering & Build"_

||**Focus**|**Trọng tâm buổi học**|
|---|---|---|
|**GIAI ĐOẠN 1: TEXT RETRIEVAL & BASELINE**|||
|**1**|**Bài toán & Đánh giá (Framing & Eval)**|Hiểu rõ bài toán Video Evidence Retrieval, phân biệt với các retrieval task khác. Thiết lập môi trường kỹ thuật (GitHub, GPU) và các tiêu chí đánh giá (Aspect Recall, IoU).|
|**2**|**Nền tảng Truy xuất Văn bản (Text Retrieval Foundation)**|Xây dựng baseline truy xuất chỉ dựa trên văn bản (ASR transcripts). Nghiên cứu sự khác biệt giữa Sparse (BM25), Dense (BGE-M3) và cách kết hợp(RRF).|
|**3**|**Embedding Nhận biết Ngữ cảnh (Context-Aware Embedding)**|Giải quyết vấn đề embedding "thiếu ngữ cảnh" bằng 3 chiến lược (HyDE, Late Chunking). Thực hành tạo "hypothetical evidence" (HyDE) bằng LLM để cải thiện retrieval.|
|**4**|**Baseline & Multimodal Alignment**|Hoàn thành Baseline Text-only. Temporal alignment giữa Text, Audio, Visual, tạo bản ghi thống nhất (segments schema) cho toàn bộ dữ liệu|
|**GIAI ĐOẠN 2: MULTIMODAL & RERANKING**|||
|**5**|**Visual Embeddings & Cross-Modal**|Học cách sử dụng các mô hình thị giác (BEiT-3, InternVideo2) và quyết định khi nào cần visual embedding, khi nào cần text. Xây dựng baseline truy xuất chỉ bằng hình ảnh.|
|**6**|**Reranking & Cross-Encoder**|Triển khai mô hình Reranking hai giai đoạn (two-stage retrieval) bằng BGE-reranker và Cross-encoder (sử dụng Gemini-Flash). Đo lường đánh đổi giữa độ trễ (latency) và độ chính xác (accuracy).|
|**7**|**Entity Grounding & External Knowledge**|Hoàn thành quy trình trích xuất đa phương thức. Xử lý việc nhận diện thực thể (entity grounding) và liên kết với tri thức bên ngoài (Wikidata, InfoSeek) để cải thiện độ chính xác.|
|**GIAI ĐOẠN 3: AGENTIC RAG & VERIFICATION**|||
|**8**|**Agentic Multimodal Search**|Nghiên cứu kiến trúc MMSearch và MMSearch-Plus. Triển khai mô-đun Set-of-Marks (SoM) zoom-and-retrieve để tìm kiếm chi tiết cấp vùng (region-level) trong ảnh.|
|**9**|**Self-Correction & Reflection (RAG)**|Thiết kế hệ thống Agentic RAG có khả năng tự sửa lỗi (CRAG) và cơ chế Reflection khi agent thất bại. Thảo luận về kiến trúc multi-agent specialists.|
|**10**|**Fact-Checking & Verification**|Hoàn thành hệ thống Retrieval. Phân biệt rõ Retrieval (truy xuất) và Verification (xác thực). Xây dựng Verifier Agent và mô hình truy vấn bán tự động (semi-auto) với phản hồi từ người dùng (relevance feedback).|
|**GIAI ĐOẠN 4: PRODUCTION & FINAL SYSTEM**|||
|**11**|**Engineering & Scaling Workshop**|Giải quyết các vấn đề thực tế khi triển khai thực tế: độ trễ (latency), chi phí API, và lựa chọn chỉ mục ANN (FAISS, HNSW). Debug và tối ưu hóa pipeline của từng nhóm.|
|**12**|**Final Demos**|Trình bày hệ thống hoàn chỉnh theo 2 Track (Fully Auto và Semi-Auto). Phân tích kết quả, thực hiện error analysis và định hướng|


Dưới đây là cấu trúc phân tích chi tiết toàn bộ 12 buổi học theo đúng 4 tiêu chí bạn yêu cầu: **Điều kiện tiên quyết, Mục tiêu bài học, Nội dung cụ thể** và **Ứng dụng sau này**.

Cách trình bày này sẽ giúp bạn dễ dàng theo dõi tiến trình và hiểu rõ tại sao mỗi kỹ thuật lại được đặt ở vị trí đó trong lộ trình.

## 📅 GIAI ĐOẠN 1: TEXT RETRIEVAL & BASELINE

### Buổi 1: Bài toán & Đánh giá (Framing & Eval)

- **Điều kiện tiên quyết:** Có kỹ năng lập trình Python cơ bản, biết cách sử dụng Git/GitHub để quản lý mã nguồn và hiểu thao tác cấu hình môi trường phần cứng máy học cơ bản (GPU).
    
- **Mục tiêu bài học:** Nắm vững bản chất bài toán và thiết lập hệ thống "thước đo" chất lượng.
    
- **Nội dung cụ thể:** Phân biệt bài toán Video Evidence Retrieval với các retrieval task khác. Thiết lập môi trường kỹ thuật với GitHub và GPU. Định nghĩa và áp dụng các tiêu chí đánh giá cốt lõi là Aspect Recall và IoU.
    
- **Ứng dụng sau này:** Các tiêu chí đánh giá này sẽ liên tục được gọi lại ở các buổi sau (đặc biệt là Buổi 6 và Buổi 12) để đo lường xem việc áp dụng thêm các công nghệ mới có thực sự làm hệ thống thông minh hơn không.
    

### Buổi 2: Nền tảng Truy xuất Văn bản (Text Retrieval Foundation)

- **Điều kiện tiên quyết:** Hiểu biết cơ bản về Xử lý ngôn ngữ tự nhiên (NLP) (như làm sạch văn bản) và nguyên lý toán học của Vector.
    
- **Mục tiêu bài học:** Xây dựng hệ thống tìm kiếm thông tin cốt lõi đầu tiên (Baseline) chỉ dựa trên văn bản.
    
- **Nội dung cụ thể:** Xây dựng baseline truy xuất dựa trên ASR transcripts (bản ghi âm thanh sang văn bản). Nghiên cứu sự khác biệt giữa tìm kiếm Sparse (BM25) và tìm kiếm Dense (BGE-M3). Kết hợp cả hai phương pháp bằng thuật toán RRF.
    
- **Ứng dụng sau này:** Đây là mốc chuẩn (anchor) bắt buộc phải có. Sau này, khi đưa hình ảnh (Buổi 5) hay Agent (Buổi 8) vào, bạn sẽ phải so sánh với kết quả của Buổi 2 này để xem sự cải thiện.
    

### Buổi 3: Embedding Nhận biết Ngữ cảnh (Context-Aware Embedding)

- **Điều kiện tiên quyết:** Hiểu kiến trúc cơ bản của Transformer và nguyên lý hoạt động của Mô hình ngôn ngữ lớn (LLM) trong hệ thống RAG (Retrieval-Augmented Generation).
    
- **Mục tiêu bài học:** Xử lý bài toán "mất ngữ cảnh" khi chia nhỏ dữ liệu văn bản.
    
- **Nội dung cụ thể:** Giải quyết vấn đề embedding "thiếu ngữ cảnh" bằng các chiến lược tiên tiến như Late Chunking và HyDE. Thực hành dùng LLM tạo ra dữ liệu giả định ("hypothetical evidence" - HyDE) nhằm cải thiện độ trúng đích của truy xuất.
    
- **Ứng dụng sau này:** Nâng cao chất lượng dữ liệu đầu vào, trực tiếp giúp tác nhân xác thực (Verifier Agent) ở Buổi 10 không bị nhận những thông tin nhiễu hoặc sai lệch ngữ cảnh.
    

### Buổi 4: Baseline & Multimodal Alignment

- **Điều kiện tiên quyết:** Kỹ năng Xử lý dữ liệu (Data Engineering) và tư duy logic xây dựng cấu trúc dữ liệu (Database Schema).
    
- **Mục tiêu bài học:** Đồng bộ hóa tất cả các nguồn dữ liệu rời rạc lên cùng một trục thời gian.
    
- **Nội dung cụ thể:** Hoàn thành toàn bộ hệ thống Baseline Text-only. Thực hiện temporal alignment (căn chỉnh theo thời gian) giữa 3 luồng riêng biệt: Text, Audio, Visual. Tạo bản ghi thống nhất (segments schema) cho toàn bộ dữ liệu hệ thống.
    
- **Ứng dụng sau này:** Khung xương dữ liệu thống nhất này là điều kiện tiên quyết bắt buộc để có thể bắt đầu ghép nối và đối chiếu các luồng đa phương thức ở Giai đoạn 2.
    

## 📅 GIAI ĐOẠN 2: MULTIMODAL & RERANKING

### Buổi 5: Visual Embeddings & Cross-Modal

- **Điều kiện tiên quyết:** Nền tảng về Mạng nơ-ron thị giác (Computer Vision Models) và cách trích xuất khung hình (frame) từ video bằng code (như OpenCV/FFmpeg).
    
- **Mục tiêu bài học:** Bổ sung "đôi mắt" cho hệ thống, cho phép tìm kiếm thông tin bằng hình ảnh trực tiếp.
    
- **Nội dung cụ thể:** Học cách gọi và sử dụng các mô hình thị giác hàng đầu (BEiT-3, InternVideo2). Xây dựng tư duy kiến trúc để quyết định lúc nào cần dùng hình ảnh, lúc nào ưu tiên văn bản. Xây dựng thành công baseline truy xuất hoàn toàn bằng hình ảnh.
    
- **Ứng dụng sau này:** Cung cấp các vector hình ảnh chất lượng cao để ghép nối hoặc đối chiếu chéo trong bộ xếp hạng (Reranker) đa phương thức ở Buổi 6.
    

### Buổi 6: Reranking & Cross-Encoder

- **Điều kiện tiên quyết:** Tư duy về giới hạn tài nguyên hệ thống (Memory Management) vì các mô hình này ngốn rất nhiều VRAM của GPU.
    
- **Mục tiêu bài học:** Sàng lọc và tái xếp hạng kết quả tìm kiếm để đạt độ chính xác tối đa.
    
- **Nội dung cụ thể:** Triển khai cấu trúc tìm kiếm 2 giai đoạn (two-stage retrieval). Tích hợp BGE-reranker và Cross-encoder sử dụng sức mạnh của Gemini-Flash. Đo lường bài toán đánh đổi giữa tốc độ phản hồi (latency) và độ chính xác (accuracy).
    
- **Ứng dụng sau này:** Là bộ lọc thông minh nhất của toàn bộ hệ thống, đóng vai trò sống còn trong việc hệ thống tự động hoàn toàn (Track Fully Auto) ở Buổi 12 có trả về kết quả chuẩn xác hay không.
    

### Buổi 7: Entity Grounding & External Knowledge

- **Điều kiện tiên quyết:** Biết về thuật toán Nhận dạng thực thể (NER - Named Entity Recognition) và cách viết truy vấn để lấy dữ liệu từ Đồ thị tri thức (Knowledge Graph) bên ngoài.
    
- **Mục tiêu bài học:** Dùng tri thức thế giới thực để "neo giữ" (grounding) thông tin, tránh AI bị ảo giác (hallucination).
    
- **Nội dung cụ thể:** Hoàn thiện quy trình trích xuất đa phương thức. Nhận diện các thực thể có trong video (entity grounding). Tích hợp API liên kết với nguồn tri thức ngoài (Wikidata, InfoSeek) nhằm cải thiện độ chính xác tuyệt đối.
    
- **Ứng dụng sau này:** Nguồn dữ liệu bên ngoài này sẽ đóng vai trò như "tài liệu tham khảo" vững chắc để tác nhân Verifier Agent dùng làm căn cứ kiểm tra sự thật ở Buổi 10.
    

## 📅 GIAI ĐOẠN 3: AGENTIC RAG & VERIFICATION

### Buổi 8: Agentic Multimodal Search

- **Điều kiện tiên quyết:** Làm quen với các framework lập trình Agent (như LangChain hoặc LlamaIndex) và cách tương tác với Vision-Language Models (VLM).
    
- **Mục tiêu bài học:** Huấn luyện AI khả năng tự động "soi" vào từng chi tiết siêu nhỏ trên hình ảnh để tìm bằng chứng.
    
- **Nội dung cụ thể:** Nghiên cứu sâu kiến trúc MMSearch và MMSearch-Plus. Ứng dụng kỹ thuật tiền xử lý ảnh Set-of-Marks (SoM) kết hợp tư duy zoom-and-retrieve để tìm kiếm ở cấp độ vùng (region-level).
    
- **Ứng dụng sau này:** Tạo ra một "chuyên gia thị giác" hoạt động độc lập, sẵn sàng phối hợp trong mạng lưới nhiều chuyên gia AI (multi-agent) ở buổi tiếp theo.
    

### Buổi 9: Self-Correction & Reflection (RAG)

- **Điều kiện tiên quyết:** Tư duy logic thiết kế luồng (Flow Engineering) và rẽ nhánh thuật toán.
    
- **Mục tiêu bài học:** Xây dựng hệ thống RAG có khả năng tự nhận thức, biết mình đã làm sai và tự động tìm kiếm lại.
    
- **Nội dung cụ thể:** Thiết kế hệ thống RAG thông minh tự sửa lỗi (Corrective RAG - CRAG). Thiết lập cơ chế tự phản chiếu (Reflection) để thay đổi hành vi khi tác nhân tìm kiếm thất bại. Thảo luận về thiết kế phối hợp nhiều tác nhân (multi-agent specialists).
    
- **Ứng dụng sau này:** Đảm bảo hệ thống có sự bền bỉ (robustness) để hoạt động tự động trên môi trường thực tế (Buổi 11) mà không cần con người liên tục can thiệp sửa lỗi.
    

### Buổi 10: Fact-Checking & Verification

- **Điều kiện tiên quyết:** Tư duy phân tách module rõ ràng trong thiết kế phần mềm. Hiểu khái niệm "Human-in-the-loop" (con người trong vòng lặp AI).
    
- **Mục tiêu bài học:** Cô lập quá trình gom nhặt tài liệu (Retrieval) ra khỏi quá trình đưa ra phán quyết (Verification).
    
- **Nội dung cụ thể:** Phân biệt rạch ròi tư duy giữa việc truy xuất và việc xác thực. Xây dựng Verifier Agent để thẩm định thông tin. Thiết lập mô hình hoạt động bán tự động (semi-auto) để tiếp nhận đánh giá trực tiếp từ người dùng (relevance feedback).
    
- **Ứng dụng sau này:** Đây là nền tảng cốt lõi định hình nên định hướng sản phẩm "Track Semi-Auto" (bán tự động) cho buổi báo cáo Final Demos.
    

## 📅 GIAI ĐOẠN 4: PRODUCTION & FINAL SYSTEM

### Buổi 11: Engineering & Scaling Workshop

- **Điều kiện tiên quyết:** Kiến thức về cấu trúc dữ liệu đồ thị, quản lý chi phí hệ thống (FinOps) và kinh nghiệm tối ưu hóa code Python.
    
- **Mục tiêu bài học:** Biến bộ code từ môi trường nghiên cứu (Jupyter Notebook) thành một phần mềm chạy thực tế, mượt mà và tiết kiệm.
    
- **Nội dung cụ thể:** Workshop tháo gỡ các vấn đề triển khai thực tế như: giảm thiểu độ trễ, tối ưu hóa chi phí API. So sánh và lựa chọn hệ thống chỉ mục (ANN Indexing) thích hợp như FAISS hoặc HNSW. Trực tiếp debug và tối ưu pipeline cho từng nhóm dự án.
    
- **Ứng dụng sau này:** Kiến thức sinh tồn của kỹ sư AI khi đưa bất kỳ mô hình Machine Learning nào tích hợp vào các sản phẩm phần mềm thương mại.
    

### Buổi 12: Final Demos

- **Điều kiện tiên quyết:** Kỹ năng phân tích nguyên nhân gốc rễ (Root Cause Analysis), trực quan hóa dữ liệu và trình bày báo cáo.
    
- **Mục tiêu bài học:** Đánh giá độ trưởng thành của hệ thống và năng lực giải quyết vấn đề của người học thông qua báo cáo lỗi (Error Analysis).
    
- **Nội dung cụ thể:** Thuyết trình và trình diễn trực tiếp hệ thống theo 2 Track đã thiết kế (Fully Auto và Semi-Auto). Phân tích kết quả đầu ra, thực hiện phân tích lỗi (error analysis) để giải thích lý do hệ thống hoạt động sai sót và đề xuất các định hướng nâng cấp.
    
- **Ứng dụng sau này:** Kỹ năng cực kỳ quan trọng để bảo vệ các dự án (Capstone Project), viết báo cáo nghiệm thu nghiên cứu khoa học, hoặc bổ sung vào Portfolio cá nhân đi xin việc.