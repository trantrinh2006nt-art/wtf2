PS D:\VER> uv run python src/main.py preprocess --dir data/raw


╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   ██╗   ██╗███████╗██████╗                                   ║
║   ██║   ██║██╔════╝██╔══██╗                                  ║
║   ██║   ██║█████╗  ██████╔╝                                  ║
║   ╚██╗ ██╔╝██╔══╝  ██╔══██╗                                  ║
║    ╚████╔╝ ███████╗██║  ██║                                  ║
║     ╚═══╝  ╚══════╝╚═╝  ╚═╝                                  ║
║                                                              ║
║   VIDEO EVIDENCE RETRIEVAL — AI Challenge 2026               ║
║   Hybrid Multi-Modal Pipeline for Vietnamese News Video      ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝


▶ [PREPROCESS] Bắt đầu tiền xử lý offline

▶ [VER Pipeline] ═══ Khởi tạo hệ thống (track=auto) ═══
  ⚠ QueryAnalyzer: GEMINI_API_KEY chưa cấu hình, sẽ dùng fallback
  ✓ QueryAnalyzer: ✓

▶ [MultiIndexRetriever] Khởi tạo retriever...
  ✓ Loaded 823 segments
  ✓ text_dense index loaded: 812 vectors
  ✓ visual index loaded: 823 vectors
  ✓ audio index loaded: 823 vectors
  ✓ temporal index loaded: 822 vectors
  ℹ Building BM25 index từ segments...
  ✓ BM25 built: 812 documents
  ✓ MultiIndexRetriever: ✓
  ℹ AutoTrack: Khởi tạo (reranker sẽ lazy-load khi cần)
  ✓ AutoTrack: ✓

▶ [EvaluationEngine] Khởi tạo module đánh giá hiệu năng
  ✓ EvaluationEngine: ✓
  ✓ Pipeline sẵn sàng trong 1.0s
  ℹ Track: auto | Device: cuda
  ℹ VRAM sau khởi tạo: 0MB / 8188MB allocated

▶ [OFFLINE PREPROCESSING] ═══ Bắt đầu tiền xử lý dữ liệu ═══
  ℹ Tìm thấy 1 video cần xử lý

▶ [Progress] [1/1] thoi_su.mp4

▶ [ASR] Transcribe: thoi_su.mp4
  ✓ Loaded cached transcript: 14 segments
  ℹ VRAM sau ASR: 0MB / 8188MB allocated

▶ [Audio] Extract audio events: thoi_su.mp4
  ℹ AudioEventEngine khởi tạo (lazy — chưa load model)

▶ [AudioEvent] Phân tích audio: thoi_su.mp4
  ℹ Dùng lại audio 48kHz: D:\VER\data\processed\tmp_audio\thoi_su_audio_48k.wav

▶ [AudioEvent] Đang load model laion/larger_clap_music_and_speech...
  ℹ VRAM trước khi load AudioEvent: 0MB / 8188MB allocated
  ℹ Đã cache 10 event label embeddings
  ✓ CLAP loaded trên cuda (dtype=fp32, embedding dim=512)
  ℹ VRAM sau khi load AudioEvent: 750MB / 8188MB allocated
  ℹ Audio: 822.3s → 329 windows × 5.0s (overlap 2.5s)
  ℹ   Đã xử lý 20/329 windows
  ℹ   Đã xử lý 40/329 windows
  ℹ   Đã xử lý 60/329 windows
  ℹ   Đã xử lý 80/329 windows
  ℹ   Đã xử lý 100/329 windows
  ℹ   Đã xử lý 120/329 windows
  ℹ   Đã xử lý 140/329 windows
  ℹ   Đã xử lý 160/329 windows
  ℹ   Đã xử lý 180/329 windows
  ℹ   Đã xử lý 200/329 windows
  ℹ   Đã xử lý 220/329 windows
  ℹ   Đã xử lý 240/329 windows
  ℹ   Đã xử lý 260/329 windows
  ℹ   Đã xử lý 280/329 windows
  ℹ   Đã xử lý 300/329 windows
  ℹ   Đã xử lý 320/329 windows
  ✓ Audio analysis hoàn thành: 329 windows, 1 events phát hiện
  ℹ extract_audio_events hoàn thành trong 21.43s
  ✓ Audio: extracted 329 events
  ℹ VRAM sau Audio: 8MB / 8188MB allocated

▶ [OCR] Extract text from frames: thoi_su.mp4
  ℹ OCREngine khởi tạo (lazy — chưa load model)

▶ [OCR] Trích xuất text: thoi_su.mp4

▶ [OCR] Đang load EasyOCR models...
  ✓ EasyOCR loaded thành công (GPU: True)!
  ℹ Video: 822.2s @ 30fps → ~411 frames (sample_rate=0.5fps)
  ℹ   Đã xử lý 20/411 frames, tìm thấy 17 frames có text
  ℹ   Đã xử lý 40/411 frames, tìm thấy 35 frames có text
  ℹ   Đã xử lý 60/411 frames, tìm thấy 55 frames có text
  ℹ   Đã xử lý 80/411 frames, tìm thấy 72 frames có text
  ℹ   Đã xử lý 100/411 frames, tìm thấy 89 frames có text
  ℹ   Đã xử lý 120/411 frames, tìm thấy 105 frames có text
  ℹ   Đã xử lý 140/411 frames, tìm thấy 124 frames có text
  ℹ   Đã xử lý 160/411 frames, tìm thấy 142 frames có text
  ℹ   Đã xử lý 180/411 frames, tìm thấy 159 frames có text
  ℹ   Đã xử lý 200/411 frames, tìm thấy 179 frames có text
  ℹ   Đã xử lý 220/411 frames, tìm thấy 199 frames có text
  ℹ   Đã xử lý 240/411 frames, tìm thấy 219 frames có text
  ℹ   Đã xử lý 260/411 frames, tìm thấy 239 frames có text
  ℹ   Đã xử lý 280/411 frames, tìm thấy 259 frames có text
  ℹ   Đã xử lý 300/411 frames, tìm thấy 278 frames có text
  ℹ   Đã xử lý 320/411 frames, tìm thấy 298 frames có text
  ℹ   Đã xử lý 340/411 frames, tìm thấy 318 frames có text
  ℹ   Đã xử lý 360/411 frames, tìm thấy 338 frames có text
  ℹ   Đã xử lý 380/411 frames, tìm thấy 358 frames có text
  ℹ   Đã xử lý 400/411 frames, tìm thấy 378 frames có text
  ✓ OCR hoàn thành: 412 frames xử lý, 389 frames có text, 1592 đoạn text tổng cộng
  ℹ extract_text_from_frames hoàn thành trong 249.98s
  ✓ OCR: extracted text from 389 frames
  ℹ VRAM sau OCR: 8MB / 8188MB allocated

▶ [Video Encoder] Encode clips: thoi_su.mp4

▶ [VideoEncoder] Đang load InternVideo2...
  ℹ VRAM trước khi load InternVideo2: 8MB / 8188MB allocated
  ⚠ Không thể load InternVideo2: Unrecognized model in OpenGVLab/InternVideo2-Stage2_1B-224p-f4. Should have a `model_type` key in its config.json, or contain one of the following strings in its name: aimv2, aimv2_vision_model, albert, align, altclip, apertus, arcee, aria, aria_text, audio-spectrogram-transformer, autoformer, aya_vision, bamba, bark, bart, beit, bert, bert-generation, big_bird, bigbird_pegasus, biogpt, bit, bitnet, blenderbot, blenderbot-small, blip, blip-2, blip_2_qformer, bloom, blt, bridgetower, bros, camembert, canine, chameleon, chinese_clip, chinese_clip_vision_model, clap, clip, clip_text_model, clip_vision_model, clipseg, clvp, code_llama, codegen, cohere, cohere2, cohere2_vision, colpali, colqwen2, conditional_detr, convbert, convnext, convnextv2, cpmant, csm, ctrl, cvt, d_fine, dab-detr, dac, data2vec-audio, data2vec-text, data2vec-vision, dbrx, deberta, deberta-v2, decision_transformer, deepseek_v2, deepseek_v3, deepseek_vl, deepseek_vl_hybrid, deformable_detr, deit, depth_anything, depth_pro, deta, detr, dia, diffllama, dinat, dinov2, dinov2_with_registers, dinov3_convnext, dinov3_vit, distilbert, doge, donut-swin, dots1, dpr, dpt, edgetam, edgetam_video, edgetam_vision_model, efficientformer, efficientloftr, efficientnet, electra, emu3, encodec, encoder-decoder, eomt, ernie, ernie4_5, ernie4_5_moe, ernie_m, esm, evolla, exaone4, falcon, falcon_h1, falcon_mamba, fastspeech2_conformer, fastspeech2_conformer_with_hifigan, flaubert, flava, flex_olmo, florence2, fnet, focalnet, fsmt, funnel, fuyu, gemma, gemma2, gemma3, gemma3_text, gemma3n, gemma3n_audio, gemma3n_text, gemma3n_vision, git, glm, glm4, glm4_moe, glm4v, glm4v_moe, glm4v_moe_text, glm4v_text, glpn, got_ocr2, gpt-sw3, gpt2, gpt_bigcode, gpt_neo, gpt_neox, gpt_neox_japanese, gpt_oss, gptj, gptsan-japanese, granite, granite_speech, granitemoe, granitemoehybrid, granitemoeshared, granitevision, graphormer, grounding-dino, groupvit, helium, hgnet_v2, hiera, hubert, hunyuan_v1_dense, hunyuan_v1_moe, ibert, idefics, idefics2, idefics3, idefics3_vision, ijepa, imagegpt, informer, instructblip, instructblipvideo, internvl, internvl_vision, jamba, janus, jetmoe, jukebox, kosmos-2, kosmos-2.5, kyutai_speech_to_text, layoutlm, layoutlmv2, layoutlmv3, led, levit, lfm2, lfm2_vl, lightglue, lilt, llama, llama4, llama4_text, llava, llava_next, llava_next_video, llava_onevision, longcat_flash, longformer, longt5, luke, lxmert, m2m_100, mamba, mamba2, marian, markuplm, mask2former, maskformer, maskformer-swin, mbart, mctct, mega, megatron-bert, metaclip_2, mgp-str, mimi, minimax, ministral, mistral, mistral3, mixtral, mlcd, mllama, mm-grounding-dino, mobilebert, mobilenet_v1, mobilenet_v2, mobilevit, mobilevitv2, modernbert, modernbert-decoder, moonshine, moshi, mpnet, mpt, mra, mt5, musicgen, musicgen_melody, mvp, nat, nemotron, nezha, nllb-moe, nougat, nystromformer, olmo, olmo2, olmo3, olmoe, omdet-turbo, oneformer, open-llama, openai-gpt, opt, ovis2, owlv2, owlvit, paligemma, parakeet_ctc, parakeet_encoder, patchtsmixer, patchtst, pegasus, pegasus_x, perceiver, perception_encoder, perception_lm, persimmon, phi, phi3, phi4_multimodal, phimoe, pix2struct, pixtral, plbart, poolformer, pop2piano, prompt_depth_anything, prophetnet, pvt, pvt_v2, qdqbert, qwen2, qwen2_5_omni, qwen2_5_vl, qwen2_5_vl_text, qwen2_audio, qwen2_audio_encoder, qwen2_moe, qwen2_vl, qwen2_vl_text, qwen3, qwen3_moe, qwen3_next, qwen3_omni_moe, qwen3_vl, qwen3_vl_moe, qwen3_vl_moe_text, qwen3_vl_text, rag, realm, recurrent_gemma, reformer, regnet, rembert, resnet, retribert, roberta, roberta-prelayernorm, roc_bert, roformer, rt_detr, rt_detr_resnet, rt_detr_v2, rwkv, sam, sam2, sam2_hiera_det_model, sam2_video, sam2_vision_model, sam_hq, sam_hq_vision_model, sam_vision_model, seamless_m4t, seamless_m4t_v2, seed_oss, segformer, seggpt, sew, sew-d, shieldgemma2, siglip, siglip2, siglip2_vision_model, siglip_vision_model, smollm3, smolvlm, smolvlm_vision, speech-encoder-decoder, speech_to_text, speech_to_text_2, speecht5, splinter, squeezebert, stablelm, starcoder2, superglue, superpoint, swiftformer, swin, swin2sr, swinv2, switch_transformers, t5, t5gemma, table-transformer, tapas, textnet, time_series_transformer, timesfm, timesformer, timm_backbone, timm_wrapper, trajectory_transformer, transfo-xl, trocr, tvlt, tvp, udop, umt5, unispeech, unispeech-sat, univnet, upernet, van, vaultgemma, video_llava, videomae, vilt, vipllava, vision-encoder-decoder, vision-text-dual-encoder, visual_bert, vit, vit_hybrid, vit_mae, vit_msn, vitdet, vitmatte, vitpose, vitpose_backbone, vits, vivit, vjepa2, voxtral, voxtral_encoder, wav2vec2, wav2vec2-bert, wav2vec2-conformer, wavlm, whisper, xclip, xcodec, xglm, xlm, xlm-prophetnet, xlm-roberta, xlm-roberta-xl, xlnet, xlstm, xmod, yolos, yoso, zamba, zamba2, zoedepth
  ℹ Chuyển sang fallback SigLIP2 (encode frame giữa mỗi clip)
  ℹ FrameEncoder khởi tạo (lazy — chưa load model)
  ✓ Fallback FrameEncoder (SigLIP2) sẵn sàng
  ℹ Đang trích xuất clips từ thoi_su.mp4...
  ℹ Trích xuất được 410 clips

▶ [FrameEncoder] Đang load model google/siglip2-base-patch16-224...
  ℹ VRAM trước khi load FrameEncoder: 8MB / 8188MB allocated
  ✓ SigLIP2 loaded trên cuda (embedding dim=768)
  ℹ VRAM sau khi load FrameEncoder: 739MB / 8188MB allocated
  ✓ Encode xong 410/410 clips → 768d vectors
  ℹ encode_clips hoàn thành trong 168.90s
  ✓ Video Encoder: encoded 410 clips
  ℹ VRAM sau Video Encoder: 8MB / 8188MB allocated

▶ [Frame Encoder] Encode frames: thoi_su.mp4
  ℹ FrameEncoder khởi tạo (lazy — chưa load model)

▶ [FrameEncoder] Encoding frames: thoi_su.mp4

▶ [FrameEncoder] Đang load model google/siglip2-base-patch16-224...
  ℹ VRAM trước khi load FrameEncoder: 8MB / 8188MB allocated
  ✓ SigLIP2 loaded trên cuda (embedding dim=768)
  ℹ VRAM sau khi load FrameEncoder: 739MB / 8188MB allocated
  ℹ Đã trích xuất 823 frames @ 1fps
  ℹ   Encoded 80/823 frames
  ℹ   Encoded 160/823 frames
  ℹ   Encoded 240/823 frames
  ℹ   Encoded 320/823 frames
  ℹ   Encoded 400/823 frames
  ℹ   Encoded 480/823 frames
  ℹ   Encoded 560/823 frames
  ℹ   Encoded 640/823 frames
  ℹ   Encoded 720/823 frames
  ℹ   Encoded 800/823 frames
  ✓ Frame encoding hoàn thành: 823 embeddings × 768d
  ℹ encode_frames hoàn thành trong 116.87s
  ✓ Frame Encoder: encoded 823 frames
  ℹ VRAM sau Frame Encoder: 8MB / 8188MB allocated

▶ [Temporal Alignment] Đồng bộ hóa các luồng cho thoi_su.mp4

▶ [TemporalAligner] Chia thoi_su.mp4 (13:42) thành 823 segments × 1.0s
  ℹ Input: ASR=14 | Audio=329 | OCR=389 | Video=410 clips | Frame=823 frames
  ✓ Tạo xong 823 segments: ASR=803 | Audio=5 | OCR=389 | Video=822 | Frame=823
  ℹ align hoàn thành trong 0.32s
  ✓ thoi_su.mp4: 823 segments, duration=13:42

▶ [Build Indexes] Xây dựng chỉ mục đa phương thức

▶ [Indexer] Build indexes cho 823 segments

▶ [Indexer] Building Sparse Text Index (BM25)...
  ✓ BM25 index: 823 entries (812 có text), saved to D:\VER\data\processed\indexes\text_sparse
  ℹ _build_sparse_text_index hoàn thành trong 0.12s

▶ [Indexer] Building Dense Text Index (BGE-M3 + FAISS)...

▶ [Indexer] Đang load BGE-M3 text encoder...
  ℹ VRAM trước khi load BGE-M3: 8MB / 8188MB allocated
  ✓ BGE-M3 loaded trên cuda
  ℹ VRAM sau khi load BGE-M3: 1091MB / 8188MB allocated
  ℹ Encoding 812 texts bằng BGE-M3...
Batches: 100%|███████████████████| 7/7 [00:15<00:00,  2.15s/it]
  ℹ BGE-M3 đã được giải phóng
  ℹ VRAM sau khi unload BGE-M3: 8MB / 8188MB allocated
  ✓ Dense text index: 812 vectors × 1024d → D:\VER\data\processed\indexes\text_dense.index
  ℹ _build_dense_text_index hoàn thành trong 23.81s

▶ [Indexer] Building Visual Index (SigLIP2 + FAISS)...
  ✓ Visual index: 823 vectors × 768d → D:\VER\data\processed\indexes\visual.index
  ℹ _build_visual_index hoàn thành trong 0.01s

▶ [Indexer] Building Audio Index (CLAP + FAISS)...
  ✓ Audio index: 823 vectors × 512d → D:\VER\data\processed\indexes\audio.index
  ℹ _build_audio_index hoàn thành trong 0.01s

▶ [Indexer] Building Temporal Index (InternVideo2 + FAISS)...
  ✓ Temporal index: 822 vectors × 768d → D:\VER\data\processed\indexes\temporal.index
  ℹ _build_temporal_index hoàn thành trong 0.02s
  ✓ ✅ Build tất cả indexes hoàn tất!
  ℹ build_all_indexes hoàn thành trong 23.97s
  ✓ Đã build tất cả indexes
  ✓ Đã lưu 823 segments → D:\VER\data\processed\unified_segments.json

▶ [HOÀN TẤT] ═══ Tiền xử lý xong ═══
  ℹ Videos xử lý: 1/1
  ℹ Tổng segments: 823
  ℹ Tổng thời lượng video: 13:42
  ℹ Thời gian xử lý: 582.6s
  ℹ preprocess hoàn thành trong 582.63s

══════════════════════════════════════════════════
  THỐNG KÊ TIỀN XỬ LÝ
══════════════════════════════════════════════════
  total_videos             : 1
  processed_videos         : 1
  total_segments           : 823
  total_duration_sec       : 822.2
  total_time_sec           : 582.6
══════════════════════════════════════════════════

PS D:\VER> uv run python src/main.py server --port 8000       


╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   ██╗   ██╗███████╗██████╗                                   ║
║   ██║   ██║██╔════╝██╔══██╗                                  ║
║   ██║   ██║█████╗  ██████╔╝                                  ║
║   ╚██╗ ██╔╝██╔══╝  ██╔══██╗                                  ║
║    ╚████╔╝ ███████╗██║  ██║                                  ║
║     ╚═══╝  ╚══════╝╚═╝  ╚═╝                                  ║
║                                                              ║
║   VIDEO EVIDENCE RETRIEVAL — AI Challenge 2026               ║
║   Hybrid Multi-Modal Pipeline for Vietnamese News Video      ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝


▶ [WEB SERVER] Khởi chạy tại http://localhost:8000

▶ [SERVER] Starting FastAPI server at http://localhost:8000
INFO:     Started server process [28872]
INFO:     Waiting for application startup.
  ℹ Khởi tạo VERPipeline cho Web Backend...

▶ [VER Pipeline] ═══ Khởi tạo hệ thống (track=auto) ═══
  ⚠ QueryAnalyzer: GEMINI_API_KEY chưa cấu hình, sẽ dùng fallback
  ✓ QueryAnalyzer: ✓

▶ [MultiIndexRetriever] Khởi tạo retriever...
  ✓ Loaded 823 segments
  ✓ text_dense index loaded: 812 vectors
  ✓ visual index loaded: 823 vectors
  ✓ audio index loaded: 823 vectors
  ✓ temporal index loaded: 822 vectors
  ℹ Building BM25 index từ segments...
  ✓ BM25 built: 812 documents
  ✓ MultiIndexRetriever: ✓
  ℹ AutoTrack: Khởi tạo (reranker sẽ lazy-load khi cần)
  ✓ AutoTrack: ✓

▶ [EvaluationEngine] Khởi tạo module đánh giá hiệu năng
  ✓ EvaluationEngine: ✓
  ✓ Pipeline sẵn sàng trong 1.0s
  ℹ Track: auto | Device: cuda
  ℹ VRAM sau khởi tạo: 0MB / 8188MB allocated
INFO:     Application startup complete.
INFO:     Uvicorn running on http://localhost:8000 (Press CTRL+C to quit)
INFO:     ::1:62010 - "GET / HTTP/1.1" 200 OK
INFO:     ::1:62010 - "GET /api/status HTTP/1.1" 200 OK

▶ [╔══ VER SEARCH] Query: "người dẫn chương trình mặc áo màu trắng, phông nền phía sau có hình thành phố ban đêm" | Track: auto

▶ [Tầng 1 — Query Analysis] "người dẫn chương trình mặc áo màu trắng, phông nền phía sau có hình thành phố ban đêm"

▶ [Query Analyzer] Phân rã query: 'người dẫn chương trình mặc áo màu trắng, phông nền phía sau có hình thành phố ban đêm'
  ⚠ Không có Gemini → dùng fallback (query gốc cho mọi modality)
  ℹ Sử dụng fallback: query gốc → tất cả modalities
  ℹ analyze hoàn thành trong 0.00s
  ✓ Phân tích xong trong 0.00s
  ℹ Query type: general
  ℹ Entities: []

▶ [Tầng 2 — Multi-Index Retrieval] Top 100 candidates

▶ [Multi-Index Retrieval] Truy xuất top-100
  ℹ BM25: 100 kết quả
  ℹ Loading BGE-M3: BAAI/bge-m3...
  ℹ VRAM Trước load BGE-M3: 0MB / 8188MB allocated
  ✓ BGE-M3 loaded
  ℹ VRAM Sau load BGE-M3: 1083MB / 8188MB allocated
  ℹ Dense text: 100 kết quả
  ℹ Loading SigLIP2: google/siglip2-base-patch16-224...
  ℹ VRAM Trước load SigLIP2: 1091MB / 8188MB allocated
  ✓ SigLIP2 loaded
  ℹ VRAM Sau load SigLIP2: 1814MB / 8188MB allocated
  ℹ Visual: 100 kết quả
  ℹ Loading CLAP: laion/larger_clap_music_and_speech...
  ℹ VRAM Trước load CLAP: 1814MB / 8188MB allocated
  ✓ CLAP loaded
  ℹ VRAM Sau load CLAP: 2189MB / 8188MB allocated
  ℹ Audio: 100 kết quả
  ℹ Temporal: 100 kết quả
  ✓ RRF Fusion: 100 kết quả (từ 5 indexes)
  ℹ retrieve hoàn thành trong 25.03s
  ✓ Truy xuất 100 candidates trong 25.03s

▶ [Tầng 3 — Auto Track] Budget: 2.0s

▶ [Auto Track] Rerank 100 candidates
  ℹ Xử lý top-20 candidates
  ℹ Loading reranker: BAAI/bge-reranker-v2-m3...
  ℹ VRAM Trước load reranker: 2189MB / 8188MB allocated
  ✓ Reranker loaded: BAAI/bge-reranker-v2-m3
  ℹ VRAM Sau load reranker: 3272MB / 8188MB allocated
  ℹ Reranked: top score=0.5000, bottom score=0.5000
  ℹ CRAG: multi-source → nâng lên CORRECT
  ℹ Fast CRAG: verdict=CORRECT, top_score=0.5000
  ✓ Auto Track hoàn thành: 5 kết quả, verdict=CORRECT
  ℹ process hoàn thành trong 6.12s
  ✓ Auto rerank: 5 kết quả
  ⚠ Auto track vượt budget: 6.12s > 2.0s

▶ [╚══ KẾT QUẢ] 5 kết quả trong 31.15s
  ℹ   #1 [05:02] score=0.5000 (fused) — Với hơn 1,2 triệu thí sinh đăng ký dự thi, cả nước bố trí khoảng 2.500 điểm thi và gần 50.000 phòng ...
  ℹ   #2 [09:40] score=0.5000 (fused) — Thưa quý vị, không chỉ là lực lượng nòng cốt trong bảo đảm an ninh trật tự giữ gìn cuộc sống bình yê...
  ℹ   #3 [04:44] score=0.5000 (fused) — Với hơn 1,2 triệu thí sinh đăng ký dự thi, cả nước bố trí khoảng 2.500 điểm thi và gần 50.000 phòng ...
  ℹ   #4 [13:38] score=0.5000 (fused) — AIV TRUYỂN HÌNH CÔNG AN MHÂN DÂN Đã đăng ký
  ℹ   #5 [04:43] score=0.5000 (fused) — Với hơn 1,2 triệu thí sinh đăng ký dự thi, cả nước bố trí khoảng 2.500 điểm thi và gần 50.000 phòng ...

▶ [Latency Breakdown] 
  ℹ   query_analysis           : 0.000s
  ℹ   retrieval                : 25.034s
  ℹ   auto_track               : 6.117s
  ℹ   total_pipeline           : 31.152s
  ℹ search hoàn thành trong 31.15s
INFO:     ::1:63526 - "POST /api/search HTTP/1.1" 200 OK
INFO:     ::1:58719 - "GET /api/status HTTP/1.1" 200 OK
  ℹ Đang tìm ảnh tại: D:\VER\data\processed\keyframes\thoi_su_00302.jpg
  ℹ Kiểm tra tồn tại: False
INFO:     ::1:63526 - "GET /api/keyframe/thoi_su_00302 HTTP/1.1" 404 Not Found
  ℹ Đang tìm ảnh tại: D:\VER\data\processed\keyframes\thoi_su_00580.jpg
  ℹ Kiểm tra tồn tại: False
INFO:     ::1:52663 - "GET /api/keyframe/thoi_su_00580 HTTP/1.1" 404 Not Found
  ℹ Đang tìm ảnh tại: D:\VER\data\processed\keyframes\thoi_su_00284.jpg
  ℹ Kiểm tra tồn tại: False
INFO:     ::1:63324 - "GET /api/keyframe/thoi_su_00284 HTTP/1.1" 404 Not Found
  ℹ Đang tìm ảnh tại: D:\VER\data\processed\keyframes\thoi_su_00283.jpg
  ℹ Kiểm tra tồn tại: False
INFO:     ::1:58990 - "GET /api/keyframe/thoi_su_00283 HTTP/1.1" 404 Not Found
  ℹ Đang tìm ảnh tại: D:\VER\data\processed\keyframes\thoi_su_00818.jpg
  ℹ Kiểm tra tồn tại: False
INFO:     ::1:53090 - "GET /api/keyframe/thoi_su_00818 HTTP/1.1" 404 Not Found
INFO:     ::1:53090 - "GET /api/status HTTP/1.1" 200 OK
