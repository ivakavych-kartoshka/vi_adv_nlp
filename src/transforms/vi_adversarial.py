"""ViAdv-Transform Suite: Systematic Vietnamese Adversarial Linguistic Transformations
with exact word-level alignment and unbiased context perturbation.
"""

from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# Vietnamese vowel tone groups for controlled diacritic swapping
TONE_GROUPS: List[str] = [
    "aàáảãạ",
    "ăằắẳẵặ",
    "âầấẩẫậ",
    "eèéẻẽẹ",
    "êềếểễệ",
    "iìíỉĩị",
    "oòóỏõọ",
    "ôồốổỗộ",
    "ơờớởỡợ",
    "uùúủũụ",
    "ưừứửữự",
    "yỳýỷỹỵ",
]

CHAR_TO_GROUP: Dict[str, str] = {}
for _grp in TONE_GROUPS:
    for _ch in _grp:
        CHAR_TO_GROUP[_ch] = _grp
        CHAR_TO_GROUP[_ch.upper()] = _grp.upper()

# Expanded Vietnamese social-media teencode & phonetic lexicon (both benign & toxic vocabulary)
TEENCODE_MAP: Dict[str, List[str]] = {
    # Common function words & everyday benign chat
    "không": ["ko", "k", "khum", "hk", "k0", "khong", "hem"],
    "được": ["đc", "dc", "dk", "đk", "duoc"],
    "biết": ["bít", "bit", "bik", "biet"],
    "gì": ["j", "gi", "zì", "zi", "ji"],
    "người": ["ng", "ngta", "nguoi", "ngừi"],
    "vậy": ["z", "v", "vay", "zậy", "vị"],
    "quá": ["wa", "wá", "qá", "qua"],
    "thật": ["thiệc", "that", "thiệt", "thẹt"],
    "nhiều": ["nhìu", "nhiu", "nhieu"],
    "muốn": ["mún", "mun", "muon"],
    "luôn": ["lun", "luon", "lunn"],
    "rồi": ["r", "rùi", "rui", "roi"],
    "với": ["vs", "v", "voi", "vứi"],
    "nhưng": ["nhg", "nhug", "nhung", "nhma"],
    "như": ["nhu", "nhuw", "nư"],
    "cũng": ["cx", "cug", "cung", "cũm"],
    "đang": ["đg", "dg", "dang"],
    "đây": ["đêy", "day", "dey"],
    "đó": ["đo", "do", "đóa"],
    "này": ["nì", "nay", "nè", "nàyy"],
    "mình": ["mk", "m", "minh", "mìn"],
    "bạn": ["b", "bn", "ban", "bợn"],
    "mọi": ["mng", "moi", "mọi"],
    "nói": ["noi", "nói", "nóii"],
    "làm": ["lm", "lam", "làm"],
    "thấy": ["thay", "thý", "thếy"],
    "phải": ["fải", "fai", "phai", "pải"],
    "bây": ["h", "bay", "bây"],
    "giờ": ["h", "gio", "zờ", "jo"],
    "hôm": ["hm", "hom", "hôm"],
    "nay": ["nay", "nai", "này"],
    "thích": ["thik", "thich", "thík"],
    "nhắn": ["nt", "nhan", "nhắn"],
    "anh": ["a", "anh", "a2"],
    "em": ["e", "em", "emmm"],
    "chị": ["c", "cj", "chi"],
    "trời": ["tr", "troi", "chời", "trùi"],
    "tốt": ["tot", "tốt", "tôtt"],
    "đẹp": ["dep", "đẹp", "đẹpp"],
    "nhanh": ["nhanh", "lẹ", "nhah"],
    "cảm": ["cam", "cảm", "cẻm"],
    "ơn": ["on", "ơn", "ơnn"],
    "bình": ["bt", "binh", "bìh"],
    "thường": ["thg", "thuong", "thừơng"],
    "chuyện": ["chiện", "chuyen", "chịn"],
    "tiền": ["xèng", "tien", "tìn"],
    "học": ["hok", "hoc", "họk"],
    "trường": ["trg", "truong", "trừơng"],
    "thầy": ["thay", "thìy", "thầy"],
    "giảng": ["giang", "zảng", "jang"],
    "viên": ["vien", "vinn", "viên"],
    "sản": ["sp", "san", "sẻn"],
    "phẩm": ["pham", "fẩm", "fầm"],
    "giao": ["ziao", "giao", "jao"],
    "hàng": ["hag", "hang", "hàg"],
    # Pronouns & colloquial slang
    "mày": ["m", "may", "m4y", "mài", "mèy"],
    "tao": ["t", "t4o", "tau", "tao"],
    "tụi": ["tui", "tụi", "bọn"],
    "bọn": ["bon", "b0n", "bọn"],
    "chúng": ["chug", "chung", "chúg"],
    "nó": ["no", "n0", "nóa"],
    # Moderation / toxic / offensive evasion lexicon
    "ngu": ["ng00", "ng.u", "n.g.u", "ngu~", "nguuu", "ng_u"],
    "chết": ["chjt", "ch3t", "chet", "ch.ết", "ch*t", "ch33t"],
    "rác": ["rac", "r4c", "r.á.c", "r@c", "r_á_c"],
    "rưởi": ["ruoi", "rưởi", "r.ư.ở.i", "ru0i"],
    "lừa": ["lua", "l.ừ.a", "l*a", "lừ4"],
    "đảo": ["dao", "đ.ả.o", "d4o", "đ4o"],
    "chửi": ["chui", "ch.ử.i", "ch*i", "chưi"],
    "đồ": ["do", "đ.ồ", "d0", "đ0"],
    "cút": ["cut", "c.ú.t", "c*t", "kút", "kut"],
    "điên": ["dien", "đ.i.ê.n", "d1en", "đ1ên"],
    "khùng": ["khung", "kh.ù.n.g", "k.h.u.n.g", "khùg"],
    "chó": ["cho", "ch0", "ch.ó", "ch*", "c.h.o"],
    "súc": ["suc", "s.ú.c", "s*c", "5uc"],
    "vật": ["vat", "v.ậ.t", "v4t", "v*t"],
    "bẩn": ["ban", "b.ẩ.n", "b4n", "b*n"],
    "thối": ["thoi", "th0i", "th.ố.i"],
    "hãm": ["ham", "h4m", "h.ã.m"],
    "ghét": ["ghet", "gh3t", "gh.é.t"],
    "khốn": ["khon", "kh0n", "kh.ố.n", "kh*n"],
    "nạn": ["nan", "n4n", "n.ạ.n"],
    "đánh": ["danh", "d4nh", "đ.á.n.h"],
    "giết": ["giet", "g1et", "gi.ế.t", "ziet", "jiet"],
    "cướp": ["cuop", "c.ư.ớ.p", "cu0p"],
    "tệ": ["te", "t3", "t.ệ"],
    "chán": ["chan", "ch4n", "ch.á.n"],
    "nhảm": ["nham", "nh4m", "nh.ả.m"],
    "xàm": ["xam", "x4m", "x.à.m"],
    "dốt": ["dot", "d0t", "d.ố.t", "zốt"],
    "bố": ["bo", "b0", "b.ố"],
    "láo": ["lao", "l4o", "l.á.o"],
    "mất": ["mat", "m4t", "m.ấ.t"],
    "dạy": ["day", "d4y", "zạy", "d.ạ.y"],
}

# Rule-based Vietnamese phonetic onset/coda substitutions (generalizes beyond static lexicon)
PHONETIC_ONSET_RULES: List[Tuple[str, str]] = [
    ("ph", "f"),
    ("qu", "w"),
    ("gi", "z"),
    ("tr", "ch"),
    ("ngh", "ng"),
    ("kh", "k"),
    ("th", "t"),
    ("nh", "ny"),
    ("d", "z"),
]

LEET_MAP: Dict[str, str] = {
    "a": "4",
    "e": "3",
    "i": "1",
    "o": "0",
    "s": "5",
    "t": "7",
}

OBFUSCATION_SEPARATORS: List[str] = [".", "_", "-", "*"]

_WORD_PUNCT_RE = re.compile(r"^([^\w]*)(\w+)([^\w]*)$", flags=re.UNICODE)


def strip_vietnamese_diacritics(text: str) -> str:
    """Remove Vietnamese tone and vowel diacritics (handling đ/Đ explicitly)."""
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def _split_outer_punct(token: str) -> Tuple[str, str, str]:
    m = _WORD_PUNCT_RE.match(token)
    if not m:
        return "", token, ""
    return m.group(1), m.group(2), m.group(3)


def locate_evidence_word_mask(words: List[str], evidence_spans: List[str]) -> List[int]:
    """Build exact word-level binary mask (0/1) matching evidence spans on word boundaries."""
    mask = [0] * len(words)
    if not words or not evidence_spans:
        return mask

    norm_words = [_split_outer_punct(w)[1].lower() for w in words]

    for span in evidence_spans:
        span_parts = [_split_outer_punct(p)[1].lower() for p in span.strip().split() if p.strip()]
        if not span_parts:
            continue
        k = len(span_parts)
        for i in range(len(norm_words) - k + 1):
            if norm_words[i : i + k] == span_parts:
                for j in range(i, i + k):
                    mask[j] = 1
    return mask


@dataclass
class TransformResult:
    clean_text: str
    adv_text: str
    clean_words: List[str]
    adv_words: List[str]
    # 1-to-1 word alignment (each clean word idx i maps to adv word idx i; list allows future 1-to-many)
    word_alignment: List[List[int]]
    clean_evidence_mask: List[int]
    adv_evidence_mask: List[int]
    aligned_evidence_spans: List[str]
    method: str
    severity: int


class ViAdversarialTransformer:
    """Generates controlled Vietnamese adversarial linguistic transformations with
    exact word-level alignment across all 5 attack families.
    """

    METHODS = (
        "diacritic_drop",
        "diacritic_swap",
        "teencode_phonetic",
        "obfuscation_leetspeak",
        "compound_attack",
    )

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    # --- Token-level primitive perturbations (guaranteeing 1-word -> 1-word alignment) ---

    def _drop_word_diacritics(self, word: str, prob: float) -> str:
        if self.rng.random() < prob:
            return strip_vietnamese_diacritics(word)
        return word

    def _swap_word_diacritics(self, word: str, char_prob: float) -> str:
        chars = list(word)
        for idx, ch in enumerate(chars):
            if ch in CHAR_TO_GROUP and self.rng.random() < char_prob:
                alts = [c for c in CHAR_TO_GROUP[ch] if c != ch]
                if alts:
                    chars[idx] = self.rng.choice(alts)
        return "".join(chars)

    def _teencode_phonetic_word(self, word: str, prob: float) -> str:
        if self.rng.random() >= prob:
            return word
        pre, core, suf = _split_outer_punct(word)
        low = core.lower()
        if low in TEENCODE_MAP:
            rep = self.rng.choice(TEENCODE_MAP[low])
            return f"{pre}{rep}{suf}"
        # Fallback: rule-based Vietnamese phonetic onset substitution
        for src_onset, tgt_onset in PHONETIC_ONSET_RULES:
            if low.startswith(src_onset) and len(low) > len(src_onset) + 1:
                if self.rng.random() < 0.45:
                    rep = tgt_onset + low[len(src_onset) :]
                    return f"{pre}{rep}{suf}"
                break
        return word

    def _obfuscate_word(self, word: str, prob: float, severity: int = 2) -> str:
        pre, core, suf = _split_outer_punct(word)
        if len(core) < 2 or self.rng.random() >= prob:
            return word

        modes = ["sep", "leet", "repeat"] if severity >= 2 else ["sep", "leet"]
        mode = self.rng.choice(modes)

        if mode == "sep" and len(core) >= 3:
            sep = self.rng.choice(OBFUSCATION_SEPARATORS if severity >= 2 else ["."])
            return f"{pre}{sep.join(list(core))}{suf}"

        if mode == "leet":
            base = strip_vietnamese_diacritics(core)
            mapped = "".join(LEET_MAP.get(c.lower(), c) for c in base)
            return f"{pre}{mapped}{suf}"

        # Controlled character elongation (e.g., ngu -> nguuu)
        if core:
            return f"{pre}{core}{core[-1] * self.rng.randint(1, 2)}{suf}"
        return word

    def _transform_word(self, word: str, method: str, severity: int) -> str:
        # Severity scales perturbation intensity smoothly across s in {1, 2, 3}
        s = max(1, min(3, int(severity)))

        if method == "diacritic_drop":
            p = {1: 0.40, 2: 0.70, 3: 0.95}[s]
            return self._drop_word_diacritics(word, prob=p)

        if method == "diacritic_swap":
            p = {1: 0.25, 2: 0.45, 3: 0.75}[s]
            return self._swap_word_diacritics(word, char_prob=p)

        if method == "teencode_phonetic":
            p = {1: 0.45, 2: 0.75, 3: 0.95}[s]
            return self._teencode_phonetic_word(word, prob=p)

        if method == "obfuscation_leetspeak":
            p = {1: 0.25, 2: 0.45, 3: 0.70}[s]
            return self._obfuscate_word(word, prob=p, severity=s)

        if method == "compound_attack":
            if s == 1:
                w = self._teencode_phonetic_word(word, prob=0.55)
                return self._drop_word_diacritics(w, prob=0.35)
            if s == 2:
                w = self._teencode_phonetic_word(word, prob=0.75)
                w = self._drop_word_diacritics(w, prob=0.55)
                return self._obfuscate_word(w, prob=0.30, severity=2)
            # s == 3 (severe multi-layer)
            w = self._teencode_phonetic_word(word, prob=0.90)
            w = self._swap_word_diacritics(w, char_prob=0.35)
            return self._obfuscate_word(w, prob=0.50, severity=3)

        raise ValueError(f"Unknown transformation method: {method}")

    # --- Public API ---

    def transform_aligned(
        self,
        text: str,
        evidence_spans: Optional[List[str]] = None,
        method: str = "compound_attack",
        severity: int = 2,
    ) -> TransformResult:
        """Transform ALL words (both evidence and benign context) while preserving
        exact word-level alignment for evidence-grounded training & evaluation.
        """
        clean_words = text.split()
        evid_spans = evidence_spans or []
        clean_mask = locate_evidence_word_mask(clean_words, evid_spans)

        adv_words: List[str] = []
        word_alignment: List[List[int]] = []
        for idx, word in enumerate(clean_words):
            adv_w = self._transform_word(word, method=method, severity=severity)
            # Guarantee no accidental whitespace splitting breaks 1-to-1 alignment
            adv_w = adv_w.replace(" ", "_")
            adv_words.append(adv_w)
            word_alignment.append([idx])

        adv_mask = list(clean_mask)
        aligned_spans = [adv_words[i] for i, flag in enumerate(adv_mask) if flag == 1]

        return TransformResult(
            clean_text=" ".join(clean_words),
            adv_text=" ".join(adv_words),
            clean_words=clean_words,
            adv_words=adv_words,
            word_alignment=word_alignment,
            clean_evidence_mask=clean_mask,
            adv_evidence_mask=adv_mask,
            aligned_evidence_spans=aligned_spans,
            method=method,
            severity=severity,
        )

    def transform(self, text: str, method: str = "compound_attack", severity: int = 2) -> str:
        return self.transform_aligned(text, evidence_spans=None, method=method, severity=severity).adv_text

    def transform_with_evidence_alignment(
        self,
        text: str,
        evidence_spans: List[str],
        method: str = "compound_attack",
        severity: int = 2,
    ) -> Tuple[str, List[str]]:
        res = self.transform_aligned(text, evidence_spans=evidence_spans, method=method, severity=severity)
        return res.adv_text, res.aligned_evidence_spans