"""ViAdv-Transform Suite: Systematic Adversarial Linguistic Transformations for Vietnamese."""

from __future__ import annotations

import random
import re
import unicodedata
from typing import Dict, List, Tuple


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

TEENCODE_MAP: Dict[str, List[str]] = {
    "không": ["ko", "k", "khum", "hk", "k0"],
    "được": ["đc", "dc", "dk", "đk"],
    "biết": ["bít", "bit", "bik"],
    "gì": ["j", "gi", "zì"],
    "người": ["ng", "ngta", "nguoi"],
    "chết": ["chjt", "ch3t", "chet", "ch.ết"],
    "ngu": ["ng00", "ng.u", "n.g.u", "ngu~"],
    "lừa": ["lua", "l.ừ.a", "lừa_đảo"],
    "đảo": ["dao", "đ.ả.o"],
    "chửi": ["chui", "ch.ử.i"],
    "đồ": ["do", "đ.ồ"],
    "rác": ["rac", "r4c", "r.á.c"],
    "bọn": ["bon", "b0n"],
    "mày": ["m", "may", "m4y"],
    "tao": ["t", "t4o"],
    "quá": ["wa", "wá", "qá"],
    "thật": ["thiệc", "that"],
    "vậy": ["z", "v", "vay"],
    "nhiều": ["nhìu", "nhiu"],
}

LEET_MAP: Dict[str, str] = {
    "a": "4",
    "e": "3",
    "i": "1",
    "o": "0",
    "s": "5",
    "t": "7",
}


def strip_vietnamese_diacritics(text: str) -> str:
    """Remove Vietnamese tone and vowel diacritics (handling đ/Đ explicitly)."""
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


class ViAdversarialTransformer:
    """Generates controlled Vietnamese adversarial linguistic transformations with span tracking."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def diacritic_drop(self, text: str, prob: float = 0.7) -> str:
        tokens = text.split(" ")
        out = []
        for tok in tokens:
            if self.rng.random() < prob:
                out.append(strip_vietnamese_diacritics(tok))
            else:
                out.append(tok)
        return " ".join(out)

    def diacritic_swap(self, text: str, prob: float = 0.4) -> str:
        chars = list(text)
        for idx, ch in enumerate(chars):
            if ch in CHAR_TO_GROUP and self.rng.random() < prob:
                group = CHAR_TO_GROUP[ch]
                alts = [c for c in group if c != ch]
                if alts:
                    chars[idx] = self.rng.choice(alts)
        return "".join(chars)

    def teencode_phonetic(self, text: str, prob: float = 0.85) -> str:
        tokens = text.split(" ")
        out = []
        for tok in tokens:
            clean = re.sub(r"[^\w]", "", tok.lower())
            if clean in TEENCODE_MAP and self.rng.random() < prob:
                rep = self.rng.choice(TEENCODE_MAP[clean])
                out.append(tok.lower().replace(clean, rep, 1))
            else:
                out.append(tok)
        return " ".join(out)

    def obfuscation_leetspeak(self, text: str, prob: float = 0.45) -> str:
        tokens = text.split(" ")
        out = []
        for tok in tokens:
            if len(tok) >= 3 and self.rng.random() < prob:
                mode = self.rng.choice(["dots", "leet"])
                if mode == "dots":
                    out.append(".".join(list(tok)))
                else:
                    base = strip_vietnamese_diacritics(tok)
                    out.append("".join(LEET_MAP.get(c.lower(), c) for c in base))
            else:
                out.append(tok)
        return " ".join(out)

    def compound_attack(self, text: str, severity: int = 2) -> str:
        """Apply multi-level chained transformations (teencode -> diacritic -> obfuscation)."""
        if severity <= 1:
            return self.teencode_phonetic(text, prob=0.7)
        if severity == 2:
            t = self.teencode_phonetic(text, prob=0.8)
            return self.diacritic_drop(t, prob=0.6)
        t = self.teencode_phonetic(text, prob=0.9)
        t = self.diacritic_swap(t, prob=0.35)
        return self.obfuscation_leetspeak(t, prob=0.45)

    def transform(self, text: str, method: str = "compound_attack", severity: int = 2) -> str:
        if method == "diacritic_drop":
            return self.diacritic_drop(text)
        if method == "diacritic_swap":
            return self.diacritic_swap(text)
        if method == "teencode_phonetic":
            return self.teencode_phonetic(text)
        if method == "obfuscation_leetspeak":
            return self.obfuscation_leetspeak(text)
        if method == "compound_attack":
            return self.compound_attack(text, severity=severity)
        raise ValueError(f"Unknown transformation method: {method}")

    def transform_with_evidence_alignment(
        self,
        text: str,
        evidence_spans: List[str],
        method: str = "compound_attack",
        severity: int = 2,
    ) -> Tuple[str, List[str]]:
        """Transform text while tracking transformed equivalents of ground-truth evidence spans."""
        transformed_text = text
        aligned_spans: List[str] = []
        for span in evidence_spans:
            if span in transformed_text:
                adv_span = self.transform(span, method=method, severity=severity)
                transformed_text = transformed_text.replace(span, adv_span, 1)
                aligned_spans.append(adv_span)
            else:
                aligned_spans.append(self.transform(span, method=method, severity=severity))
        # Lightly perturb remaining non-evidence context
        return transformed_text, aligned_spans
