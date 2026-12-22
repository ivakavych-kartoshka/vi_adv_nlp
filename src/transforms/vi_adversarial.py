"""ViAdv-Transform Suite: Systematic Vietnamese Adversarial Linguistic Transformations
with exact word-level alignment and strictly disjoint Train/Test perturbation profiles.
"""

from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# Vietnamese vowel tone groups: index 0=ngang, 1=huyền, 2=sắc, 3=hỏi, 4=ngã, 5=nặng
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

# Every word has >= 2 distinct variants so even/odd slicing creates strictly disjoint train/test lexicons
TEENCODE_MAP: Dict[str, List[str]] = {
    # Common function words & everyday benign chat
    "không": ["ko", "khum", "k", "hk", "k0", "hem"],
    "được": ["đc", "dk", "dc", "đk"],
    "biết": ["bít", "bik", "bit", "biet"],
    "gì": ["j", "zì", "zi", "ji"],
    "người": ["ng", "ngta", "ngừi", "nguoi"],
    "vậy": ["z", "v", "zậy", "vị"],
    "quá": ["wa", "qá", "wá", "qua"],
    "thật": ["thiệc", "thiệt", "thẹt", "that"],
    "nhiều": ["nhìu", "nhiu"],
    "muốn": ["mún", "mun"],
    "luôn": ["lun", "lunn"],
    "rồi": ["r", "rùi", "rui", "roi"],
    "với": ["vs", "vứi", "voi", "v"],
    "nhưng": ["nhg", "nhma", "nhug", "nhung"],
    "như": ["nhu", "nhuw", "nư", "như"],
    "cũng": ["cx", "cũm", "cug", "cung"],
    "đang": ["đg", "dg"],
    "đây": ["đêy", "dey", "day", "đâyy"],
    "đó": ["đo", "đóa", "do", "đóo"],
    "này": ["nì", "nè", "nay", "nàyy"],
    "mình": ["mk", "mìn", "minh", "m"],
    "bạn": ["bn", "bợn", "b", "ban"],
    "mọi": ["mng", "moi"],
    "nói": ["noi", "nóii"],
    "làm": ["lm", "lam"],
    "thấy": ["thay", "thý", "thếy", "thây"],
    "phải": ["fải", "pải", "fai", "phai"],
    "bây": ["h", "bay"],
    "giờ": ["h", "zờ", "jo", "gio"],
    "hôm": ["hm", "hom"],
    "nay": ["nai", "nayy"],
    "thích": ["thik", "thík", "thich", "thíck"],
    "nhắn": ["nt", "nhan"],
    "anh": ["a", "a2"],
    "em": ["e", "emmm"],
    "chị": ["cj", "c"],
    "trời": ["tr", "chời", "trùi", "troi"],
    "tốt": ["tot", "tôtt"],
    "đẹp": ["dep", "đẹpp"],
    "nhanh": ["lẹ", "nhah"],
    "cảm": ["cam", "cẻm"],
    "ơn": ["on", "ơnn"],
    "bình": ["bt", "bìh"],
    "thường": ["thg", "thuong"],
    "chuyện": ["chiện", "chịn", "chuyen", "chiệnn"],
    "tiền": ["xèng", "tìn", "tien", "tiềnn"],
    "học": ["hok", "họk"],
    "trường": ["trg", "truong"],
    "thầy": ["thay", "thìy"],
    "giảng": ["giang", "zảng", "jang", "giảg"],
    "viên": ["vien", "vinn"],
    "sản": ["sp", "sẻn"],
    "phẩm": ["fẩm", "fầm", "pham", "phầm"],
    "giao": ["ziao", "jao"],
    "hàng": ["hag", "hàg"],
    # Pronouns & colloquial slang
    "mày": ["m", "m4y", "mài", "mèy"],
    "tao": ["t", "t4o", "tau", "taoo"],
    "tụi": ["tui", "bọn"],
    "bọn": ["bon", "b0n"],
    "chúng": ["chug", "chúg"],
    "nó": ["no", "n0", "nóa", "nóo"],
    # Moderation / toxic / offensive evasion lexicon
    "ngu": ["ng00", "n.g.u", "nguuu", "ng_u", "ngu~", "n-g-u"],
    "chết": ["chjt", "ch3t", "ch.ết", "ch*t", "ch33t", "chet"],
    "rác": ["r4c", "r@c", "r.á.c", "r_á_c", "rac", "r-á-c"],
    "rưởi": ["ruoi", "ru0i", "r.ư.ở.i", "r-ư-ở-i"],
    "lừa": ["lua", "l*a", "l.ừ.a", "lừ4"],
    "đảo": ["dao", "d4o", "đ.ả.o", "đ4o"],
    "chửi": ["chui", "ch*i", "ch.ử.i", "chưi"],
    "đồ": ["do", "d0", "đ.ồ", "đ0"],
    "cút": ["cut", "c*t", "c.ú.t", "kut"],
    "điên": ["dien", "d1en", "đ.i.ê.n", "đ1ên"],
    "khùng": ["khung", "khùg", "kh.ù.n.g", "k-h-u-n-g"],
    "chó": ["cho", "ch0", "ch.ó", "ch*"],
    "súc": ["suc", "5uc", "s.ú.c", "s*c"],
    "vật": ["vat", "v4t", "v.ậ.t", "v*t"],
    "bẩn": ["ban", "b4n", "b.ẩ.n", "b*n"],
    "thối": ["thoi", "th0i", "th.ố.i", "th*i"],
    "hãm": ["ham", "h4m", "h.ã.m", "h@m"],
    "ghét": ["ghet", "gh3t", "gh.é.t", "gh*t"],
    "khốn": ["khon", "kh0n", "kh.ố.n", "kh*n"],
    "nạn": ["nan", "n4n", "n.ạ.n", "n@n"],
    "đánh": ["danh", "d4nh", "đ.á.n.h", "đ@nh"],
    "giết": ["giet", "g1et", "ziet", "jiet"],
    "cướp": ["cuop", "cu0p", "c.ư.ớ.p", "c*ớp"],
    "tệ": ["te", "t3", "t.ệ", "t*e"],
    "chán": ["chan", "ch4n", "ch.á.n", "ch@n"],
    "nhảm": ["nham", "nh4m", "nh.ả.m", "nh@m"],
    "xàm": ["xam", "x4m", "x.à.m", "x@m"],
    "dốt": ["dot", "d0t", "zốt", "d.ố.t"],
    "bố": ["bo", "b0", "b.ố", "b*ố"],
    "láo": ["lao", "l4o", "l.á.o", "l@o"],
    "mất": ["mat", "m4t", "m.ấ.t", "m@t"],
    "dạy": ["day", "d4y", "zạy", "d.ạ.y"],
}

# Disjoint phonetic onset rules between train and test profiles
PHONETIC_ONSET_RULES_TRAIN: List[Tuple[str, str]] = [
    ("ph", "f"),
    ("qu", "w"),
    ("gi", "z"),
    ("kh", "k"),
    ("nh", "ny"),
]
PHONETIC_ONSET_RULES_TEST: List[Tuple[str, str]] = [
    ("tr", "ch"),
    ("ngh", "ng"),
    ("th", "t"),
    ("d", "z"),
    ("c", "k"),
]

# Disjoint leetspeak & obfuscation separator sets between train and test profiles
LEET_MAP_TRAIN: Dict[str, str] = {"a": "4", "e": "3", "o": "0"}
LEET_MAP_TEST: Dict[str, str] = {"a": "@", "i": "1", "s": "5", "t": "7"}
LEET_MAP_ALL: Dict[str, str] = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}

SEPARATORS_TRAIN: List[str] = [".", "_"]
SEPARATORS_TEST: List[str] = ["-", "*", "/"]
SEPARATORS_ALL: List[str] = [".", "_", "-", "*"]

# Disjoint target tone indices inside 6-char TONE_GROUPS
TONE_TARGETS_TRAIN = (1, 2, 5)  # huyền, sắc, nặng
TONE_TARGETS_TEST = (0, 3, 4)   # ngang, hỏi, ngã
TONE_TARGETS_ALL = (0, 1, 2, 3, 4, 5)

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
    joined = " ".join(words)
    word_spans: List[Tuple[int, int]] = []
    pos = 0
    for w in words:
        word_spans.append((pos, pos + len(w)))
        pos += len(w) + 1

    for span in evidence_spans:
        span_clean = " ".join(span.strip().split())
        if not span_clean:
            continue

        span_parts = [_split_outer_punct(p)[1].lower() for p in span_clean.split() if p.strip()]
        if span_parts:
            k = len(span_parts)
            for i in range(len(norm_words) - k + 1):
                if norm_words[i : i + k] == span_parts:
                    for j in range(i, i + k):
                        mask[j] = 1

        pattern = re.compile(rf"(?<!\w){re.escape(span_clean)}(?!\w)", flags=re.UNICODE | re.IGNORECASE)
        for match in pattern.finditer(joined):
            m_start, m_end = match.span()
            for i, (w_start, w_end) in enumerate(word_spans):
                if w_start < m_end and w_end > m_start:
                    mask[i] = 1

    return mask


@dataclass
class TransformResult:
    clean_text: str
    adv_text: str
    clean_words: List[str]
    adv_words: List[str]
    word_alignment: List[List[int]]
    clean_evidence_mask: List[int]
    adv_evidence_mask: List[int]
    aligned_evidence_spans: List[str]
    method: str
    severity: int


class ViAdversarialTransformer:
    """Generates controlled Vietnamese adversarial linguistic transformations with
    exact word-level alignment and optional disjoint train/test perturbation splits.
    """

    METHODS = (
        "diacritic_drop",
        "diacritic_swap",
        "teencode_phonetic",
        "obfuscation_leetspeak",
        "compound_attack",
    )

    def __init__(
        self,
        seed: int = 42,
        profile: str = "all",
        excluded_transforms: Optional[Sequence[str]] = None,
    ) -> None:
        if profile not in ("all", "train", "test"):
            raise ValueError(f"profile must be 'all', 'train', or 'test', got '{profile}'")
        self.rng = random.Random(seed)
        self.profile = profile
        self.excluded_transforms = set(excluded_transforms or ())

        if profile == "train":
            self.teencode_map = {k: v[0::2] for k, v in TEENCODE_MAP.items()}
            self.phonetic_rules = PHONETIC_ONSET_RULES_TRAIN
            self.leet_map = LEET_MAP_TRAIN
            self.separators = SEPARATORS_TRAIN
            self.tone_targets = TONE_TARGETS_TRAIN
        elif profile == "test":
            self.teencode_map = {k: (v[1::2] if len(v) > 1 else v) for k, v in TEENCODE_MAP.items()}
            self.phonetic_rules = PHONETIC_ONSET_RULES_TEST
            self.leet_map = LEET_MAP_TEST
            self.separators = SEPARATORS_TEST
            self.tone_targets = TONE_TARGETS_TEST
        else:
            self.teencode_map = TEENCODE_MAP
            self.phonetic_rules = PHONETIC_ONSET_RULES_TRAIN + PHONETIC_ONSET_RULES_TEST
            self.leet_map = LEET_MAP_ALL
            self.separators = SEPARATORS_ALL
            self.tone_targets = TONE_TARGETS_ALL

    def _drop_word_diacritics(self, word: str, prob: float) -> str:
        if self.rng.random() < prob:
            return strip_vietnamese_diacritics(word)
        return word

    def _swap_word_diacritics(self, word: str, char_prob: float) -> str:
        chars = list(word)
        for idx, ch in enumerate(chars):
            if ch in CHAR_TO_GROUP and self.rng.random() < char_prob:
                grp = CHAR_TO_GROUP[ch]
                alts = [grp[t_idx] for t_idx in self.tone_targets if t_idx < len(grp) and grp[t_idx] != ch]
                if alts:
                    chars[idx] = self.rng.choice(alts)
        return "".join(chars)

    def _teencode_phonetic_word(self, word: str, prob: float) -> str:
        if self.rng.random() >= prob:
            return word
        pre, core, suf = _split_outer_punct(word)
        low = core.lower()
        if low in self.teencode_map:
            rep = self.rng.choice(self.teencode_map[low])
            return f"{pre}{rep}{suf}"
        for src_onset, tgt_onset in self.phonetic_rules:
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
            sep = self.rng.choice(self.separators if severity >= 2 else [self.separators[0]])
            return f"{pre}{sep.join(list(core))}{suf}"

        if mode == "leet":
            base = strip_vietnamese_diacritics(core)
            mapped = "".join(self.leet_map.get(c.lower(), c) for c in base)
            return f"{pre}{mapped}{suf}"

        if core:
            return f"{pre}{core}{core[-1] * self.rng.randint(1, 2)}{suf}"
        return word

    def _transform_word(self, word: str, method: str, severity: int) -> str:
        if method in self.excluded_transforms:
            raise ValueError(f"Transformation '{method}' is excluded by strict holdout.")
        s = max(1, min(3, int(severity)))
        if method == "diacritic_drop":
            return self._drop_word_diacritics(word, prob={1: 0.40, 2: 0.70, 3: 0.95}[s])
        if method == "diacritic_swap":
            return self._swap_word_diacritics(word, char_prob={1: 0.25, 2: 0.45, 3: 0.75}[s])
        if method == "teencode_phonetic":
            return self._teencode_phonetic_word(word, prob={1: 0.45, 2: 0.75, 3: 0.95}[s])
        if method == "obfuscation_leetspeak":
            return self._obfuscate_word(word, prob={1: 0.25, 2: 0.45, 3: 0.70}[s], severity=s)
        if method == "compound_attack":
            w = word
            if s == 1:
                if "teencode_phonetic" not in self.excluded_transforms:
                    w = self._teencode_phonetic_word(w, prob=0.55)
                if "diacritic_drop" not in self.excluded_transforms:
                    w = self._drop_word_diacritics(w, prob=0.35)
                return w
            if s == 2:
                if "teencode_phonetic" not in self.excluded_transforms:
                    w = self._teencode_phonetic_word(w, prob=0.75)
                if "diacritic_drop" not in self.excluded_transforms:
                    w = self._drop_word_diacritics(w, prob=0.55)
                if "obfuscation_leetspeak" not in self.excluded_transforms:
                    w = self._obfuscate_word(w, prob=0.30, severity=2)
                return w
            if "teencode_phonetic" not in self.excluded_transforms:
                w = self._teencode_phonetic_word(w, prob=0.90)
            if "diacritic_swap" not in self.excluded_transforms:
                w = self._swap_word_diacritics(w, char_prob=0.35)
            if "obfuscation_leetspeak" not in self.excluded_transforms:
                w = self._obfuscate_word(w, prob=0.50, severity=3)
            return w
        raise ValueError(f"Unknown transformation method: {method}")

    def transform_aligned(
        self,
        text: str,
        evidence_spans: Optional[List[str]] = None,
        method: str = "compound_attack",
        severity: int = 2,
    ) -> TransformResult:
        clean_words = text.split()
        evid_spans = evidence_spans or []
        clean_mask = locate_evidence_word_mask(clean_words, evid_spans)

        adv_words: List[str] = []
        word_alignment: List[List[int]] = []
        for idx, word in enumerate(clean_words):
            adv_w = self._transform_word(word, method=method, severity=severity).replace(" ", "_")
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