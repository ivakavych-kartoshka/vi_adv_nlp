# Checklist định dạng: SCI-2027

**SCI-2027**: 9th International Conference on Smart Computing and Informatics, Hà Nội (Swinburne Vietnam), 26–27/04/2027.

Nguồn: [Call for Papers](https://sciconf.co/call-for-papers) · [Submission Guidelines](https://sciconf.co/submission-guidelines) · [Important Dates](https://sciconf.co/important-dates)

**[SCI]** là yêu cầu ghi trên trang hội nghị. **[Springer]** là chuẩn chung, hãy đối chiếu với hướng dẫn trong template.

> **Hạn nộp full paper: 30/12/2026** (trang hội nghị không nêu múi giờ).

## Tải template

- [LaTeX](https://sciconf.co/public/assets/doc/Springer-Template-latex.zip)
- [Microsoft Word](https://sciconf.co/public/assets/doc/Springer-Template-word.zip)

## 1. Yêu cầu của SCI

- [x] [SCI] Đúng format **Springer LNNS** (Lecture Notes in Networks and Systems) (`paper_sci2027/svmult.cls` v5.5)
- [x] [SCI] Độ dài **10–12 trang** (`paper_sci2027/main.pdf`: **12 trang**, thân bài ~10,45 trang trước References)
- [ ] [SCI] Bài chưa công bố và **không đang được xét ở nơi khác** _(tác giả tự xác nhận khi nộp)_
- [ ] [SCI] Nộp qua [Microsoft CMT](https://cmt3.research.microsoft.com/SCI2027)

## 2. Template và bố cục

- [x] [Springer] Dùng đúng file class/style trong template của SCI, không dùng lại `llncs.cls` khi chưa đối chiếu (`svmult.cls` v5.5 + `spmpsci.bst` trích từ `Springer-Template-latex.zip`)
- [x] [Springer] Giữ nguyên lề, font, cỡ chữ; không dùng `\vspace` âm, `\linespread`, `geometry` (117 × 191 mm mặc định `svmult`, `newtxtext`/`newtxmath`)
- [x] [Springer] Abstract và Keywords đúng độ dài, đúng lệnh như file mẫu (`\abstract*{...}`, `\abstract{...}`, `\keywords{...}`; **140 từ** $\le 200$ từ, kèm link GitHub)
- [x] [Springer] Khối tác giả, đơn vị, running head theo file mẫu (`\title*`, `\titlerunning`, 4 tác giả `Nguyen Tien Thuan*`, `Pham Kha Vy`, `Cao Hong Nga`, `Jia-Ching Wang*` + `Corresponding authors.`, 2 đơn vị FPT University & NCU Taiwan + ORCID, `\authorrunning{\kern0pt}` (ẩn tên tác giả khỏi running head trang chẵn theo yêu cầu tác giả)

## 3. Hình, bảng, references

- [x] [Springer] Chú thích bảng ở trên, chú thích hình ở dưới (Table 1–4 ở trên, Fig. 1–4 ở dưới)
- [x] [Springer] Mọi hình, bảng đều được nhắc trong bài (8/8 nhãn được `\ref`)
- [x] [Springer] Kiểu trích dẫn và `\bibliographystyle` theo file mẫu (`\bibliographystyle{spmpsci}`, đánh số `[1]` chuẩn Computer Science trong `authorinst.tex`)
- [x] [Springer] Mọi reference đều được trích và ngược lại, có DOI nếu có (`19/19` khớp 100%; `17/19` có DOI, 2 bài cũ không có DOI đã kèm URL chính thức)

## 4. Kiểm tra trước khi nộp

- [x] Không còn `??`, `[?]`, `TODO`, không tràn lề (`OVERFULL=0`, `UNDEF=0`, 0 ký tự thiếu trên `paper_sci2027/main.pdf`)
- [ ] Font đã được nhúng trong PDF _(Tectonic nhúng font `newtx`/OTF khi xuất PDF; khuyến nghị mở Properties -> Fonts hoặc chạy `pdffonts` lần cuối trước khi submit)_
- [x] Đếm lại số trang trên PDF cuối (`12` trang trên `paper_sci2027/main.pdf` và `overleaf_sci2027.zip`)
- [ ] Upload lên CMT, tải về mở kiểm tra

Trang Submission Guidelines không nói có phản biện ẩn danh hay không. Hỏi ban tổ chức nếu cần: editor.sciconf@gmail.com, conference@fe.edu.vn
