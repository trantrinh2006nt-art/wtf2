Dùng sam3 và các vision grounding model để làm thêm data

anh có đề xuất clip, sigclip, calibrate, típ, dinov3, sam3 các thứ thì các model này bỏ vô phần nào thì ổn

Cái quan trọng là output để đánh giá và sẵn sàng đập đi xây lại từ đầu. Chỉ cần cách evaluate tốt là oke

nghịch sơ sơ dockerfile với cuda programming

anh muốn chúng ta impliment thêm mấy cái score mà mình có thảo luận như aspect recall, temporal IOU, rough, bleu, ter, chrF

một số model NLI, entirt extractionm, keyword extraction (BERTopic, KeyBERT) rồi detection check vị trí/class (sam3, yoloworld)

về phần retrival cơ bản có thể xem qua bm25

query language thì xem qua 2 loại là elastic search và json query language: ([https://github.com/sanity-io/GROQ])

xem thêm mấy cái literature review để làm bên cạnh mấy cái anh đã gợi ý

phải nghĩ ra bộ test này là mình test cái gì, đó cái gì, độ ưu tiên của bộ test. 
Nếu là test ranking: thử synthesize và cherry pick nhanh coi sao. Ví dụ mỗi ảnh gen câu caption rồi từ câu caption tách ra các entity để đo độ khó của ảnh. Nếu đọ unique của entity càng cao (tức là chỉ query mỗi entiry đó nhưng ranking kéo lên cao) thì thử tạo ra các query đơn giản bằng cách ghép query + thêm entity dần vào. Mỗi lần thì mô tả đặc điểm và quan hệ của entity mới với các entity cũ. Rồi manual check sau, có thể sửa hoăc bỏ luôn 

Anh có đề xuất thêm một số bộ dataset và muốn tụi mình đọc qua vì nó có thể mang lại nhiều thứ có ích:  ![[Pasted image 20260615190434.png]]

Anh có thêm một hypothesis là trong một video, các action cùng layer of details được VLM sinh ra có thể khá gần đúng với các đoạn bằng nhau (uniform). Bạn nào đang làm event segmentation/alignment có thể thử xem sao.


Anh có gửi cho chúng mình một cái API đến cái server anh đang chạy để làm data và lưu ý rằng nó chỉ có thể sống một tuần thôi

Anh gửi cho một cái nhật ký mà anh đã từng dùng để làm việc để ta có thể tham khảo cách làm việc nhóm chuẩn là thế nào 