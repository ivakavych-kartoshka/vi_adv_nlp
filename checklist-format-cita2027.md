# Checklist định dạng: CITA 2027

Nguồn: [trang Call for Papers của CITA](https://cita-conf.org/menu/3).

**[CITA]** là yêu cầu ghi trong CFP. **[LNCS]** là chuẩn chung của template Springer, hãy đối chiếu với file hướng dẫn đi kèm template.

> **Hạn nộp: 31/12/2026** (CFP ghi là mốc dự kiến, không nêu múi giờ).

## 1. Yêu cầu của CITA (sai là bị desk reject)

- [x] [CITA] Dùng template **Springer LNCS/LNAI** (`paper_cita2027/llncs.cls` v2.25)
- [x] [CITA] Độ dài **10–12 trang** (`paper_cita2027/main.pdf`: **12 trang**, phần thân trước References dài ~10,3 trang)
- [x] [CITA] Viết bằng tiếng Anh

CFP không nói 10–12 trang có tính References hay không. Cách an toàn: tổng không quá 12 trang, và phần chưa kể References đã đủ 10 trang.

## 2. Template và bố cục

- [x] [LNCS] LaTeX dùng `\documentclass[runningheads]{llncs}`, Word dùng template của Springer
- [x] [LNCS] **Một cột** (không dùng mẫu hai cột kiểu IEEE)
- [x] [LNCS] Vùng chữ 12,2 × 19,3 cm, giữ nguyên lề
- [x] [LNCS] Giữ font và cỡ chữ mặc định, thân bài 10pt (đã bỏ `newtxtext`/`newtxmath`, dùng Computer Modern / Latin Modern mặc định + nhánh T5 cho chữ tiếng Việt)
- [x] [LNCS] Không ép hoặc giãn trang (`\vspace` âm, `\linespread`, `geometry`, đổi font)

## 3. Phần đầu bài

- [x] [LNCS] Tiêu đề viết hoa kiểu Title Case
- [ ] [LNCS] Khối tác giả và đơn vị theo đúng lệnh hoặc style của template *(hiện đang để `Anonymous Author(s)` / `Anonymous Affiliation`; cập nhật thông tin tác giả thật nếu đợt nộp/track trên EasyChair là single-blind hoặc lúc nộp camera-ready)*
- [x] [LNCS] Abstract khoảng 150–250 từ (đạt `201` từ)
- [x] [LNCS] Có Keywords ngay sau abstract
- [x] [LNCS] Running head không bị tràn (đã đặt `\titlerunning`, `\authorrunning`)

## 4. Đề mục, hình, bảng, công thức

- [x] [LNCS] Chỉ đánh số hai cấp đề mục (1 và 1.1; cấp nhỏ hơn dùng `\paragraph{}` không đánh số)
- [x] [LNCS] Chú thích **bảng ở trên**, chú thích **hình ở dưới**
- [x] [LNCS] Mọi hình, bảng đều được nhắc trong bài (`Fig. 1–4`, `Table 1–4`)
- [x] [LNCS] Hình rõ nét, chữ trong hình đọc được, không tràn lề
- [x] [LNCS] Công thức được đánh số ở bên phải khi cần tham chiếu (`Eq. (1)`)

## 5. References

- [x] [LNCS] Trích dẫn bằng số trong ngoặc vuông, ví dụ [1]
- [x] [LNCS] LaTeX dùng `\bibliographystyle{splncs04}`
- [x] [LNCS] Mỗi reference đủ thông tin, có DOI nếu có (đã bổ sung DOI cho toàn bộ bài ACL/EMNLP/EACL/NAACL/AAAI/NDSS/Springer/IEEE/arXiv; 2 bài kỷ yếu cũ không có DOI giữ URL chính thức ACL Anthology / OpenReview)
- [x] [LNCS] Mọi reference đều được trích trong bài và ngược lại (`19/19` khớp 100%)

## 6. Kiểm tra PDF trước khi nộp

- [x] Đếm lại số trang trên file PDF cuối (`12` trang, `paper_cita2027/main.pdf`)
- [x] Không còn `??`, `[?]`, `TODO` (`UNDEF=0`, `FONT_WARN=0`)
- [x] Không có dòng tràn lề (`OVERFULL=0` ở lần chạy cuối `main.log`)
- [x] Font đã được nhúng (`50/50` font object trong `paper_cita2027/main.pdf` có `emb = yes`)
- [ ] Upload đúng file lên [EasyChair](https://easychair.org/conferences/?conf=cita2027), rồi tải về mở kiểm tra
