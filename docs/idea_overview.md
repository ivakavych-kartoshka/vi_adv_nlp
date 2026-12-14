# Idea Overview: Beyond Text Normalization (ViAdv-NLP)

## 1. Tên đề tài
**Tiếng Anh:** *Beyond Text Normalization: Robust and Evidence-Grounded Vietnamese Language Models under Adversarial Linguistic Transformations*  
**Tiếng Việt:** *Nâng cao độ bền vững và khả năng giải thích của mô hình NLP tiếng Việt trước các biến thể ngôn ngữ có chủ đích*

## 2. Động lực & Khoảng trống nghiên cứu
Trên mạng xã hội và sàn thương mại điện tử tại Việt Nam, người dùng thường xuyên sử dụng các biến thể ngôn ngữ có chủ đích (*adversarial linguistic transformations*) như bỏ dấu, đổi dấu thanh, teencode, viết lái, chèn ký tự (`c.h.ế.t`), hoặc leetspeak (`ch3t`, `ng00`) để lách các hệ thống kiểm duyệt nội dung (hate speech, toxic comment, lừa đảo).

Các hướng tiếp cận truyền thống dựa vào **Text Normalization** (chuẩn hóa văn bản về tiếng Việt chuẩn trước khi phân loại) bộc lộ 3 điểm yếu:
1. **Dễ gãy trước từ mới (OOV) và biến thể kết hợp đa tầng.**
2. **Mơ hồ ngữ cảnh khi mất dấu:** Cùng một chuỗi không dấu có thể mang nhiều nghĩa khác nhau tùy ngữ cảnh.
3. **Thiếu giải thích dựa trên bằng chứng (Evidence Grounding):** Khi mô hình đưa ra nhãn độc hại, người kiểm duyệt cần biết *chính xác cụm từ biến thể nào* gây ra quyết định đó để tránh khóa nhầm (false positive).

## 3. Đóng góp cốt lõi
1. **ViAdv-Transform Suite:** Bộ phân loại (taxonomy) và công cụ sinh 5 nhóm biến thể đối kháng đặc thù tiếng Việt kèm cơ chế theo dõi căn chỉnh span bằng chứng (`src/transforms/vi_adversarial.py`).
2. **Evidence-Grounded Contrastive Robustness:** Huấn luyện đồng thời bộ phân loại và bộ trích xuất bằng chứng (rationale head) bằng hàm mất mát kết hợp $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cls}} + \alpha \mathcal{L}_{\text{cons}} + \beta \mathcal{L}_{\text{evid}} + \gamma \mathcal{L}_{\text{sparse}}$, buộc mô hình dựa vào đúng bằng chứng ngữ nghĩa bất biến trước biến thể bề mặt.
3. **Đánh giá toàn diện (SLM vs. LLM):** So sánh cả các mô hình encoder nhẹ (`PhoBERT-v2`, `ViDeBERTa`, `XLM-R`) lẫn LLM hiện đại (`Qwen2.5-7B`, `Llama-3-8B`) trên ViHSD, ViCTSD và UIT-VSFC về cả độ bền vững ($\Delta F1$) lẫn độ trung thực giải thích (*Comprehensiveness, Sufficiency, Span IoU*).

## 4. Bản PDF gửi GVHD
Xem bản đề xuất chi tiết tại `docs/proposal.tex` và file PDF biên dịch sẵn `docs/proposal.pdf`.
