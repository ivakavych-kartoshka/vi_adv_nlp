"""Classical Vietnamese Text Normalization Baseline (Baseline #2).
Provides a fair, realistic rule + dictionary normalization pipeline to benchmark against
Evidence-Grounded Contrastive Robustness (RQ1 & RQ2).
"""

from __future__ import annotations

import re
from typing import Dict, List


# Reverse teencode / social-media lexicon (realistic static normalization coverage)
NORMALIZE_LEXICON: Dict[str, str] = {
    "ko": "không",
    "k": "không",
    "khum": "không",
    "hk": "không",
    "k0": "không",
    "hem": "không",
    "khong": "không",
    "đc": "được",
    "dc": "được",
    "dk": "được",
    "đk": "được",
    "duoc": "được",
    "bít": "biết",
    "bit": "biết",
    "bik": "biết",
    "j": "gì",
    "zì": "gì",
    "ng": "người",
    "ngta": "người ta",
    "nguoi": "người",
    "z": "vậy",
    "v": "vậy",
    "zậy": "vậy",
    "wa": "quá",
    "wá": "quá",
    "qá": "quá",
    "thiệc": "thật",
    "thiệt": "thật",
    "nhìu": "nhiều",
    "nhiu": "nhiều",
    "mún": "muốn",
    "lun": "luôn",
    "r": "rồi",
    "rùi": "rồi",
    "rui": "rồi",
    "vs": "với",
    "nhg": "nhưng",
    "nhma": "nhưng mà",
    "cx": "cũng",
    "cug": "cũng",
    "đg": "đang",
    "dg": "đang",
    "mk": "mình",
    "bn": "bạn",
    "mng": "mọi người",
    "lm": "làm",
    "fải": "phải",
    "fai": "phải",
    "thik": "thích",
    "nt": "nhắn tin",
    "bt": "bình thường",
    "thg": "thường",
    "hok": "học",
    "trg": "trường",
    "sp": "sản phẩm",
    "m": "mày",
    "t": "tao",
    "ng00": "ngu",
    "chjt": "chết",
    "ch3t": "chết",
    "chet": "chết",
    "rac": "rác",
    "r4c": "rác",
    "chui": "chửi",
    "cut": "cút",
    "kut": "cút",
}

_LEET_REVERSE = str.maketrans("431057@", "aeiosta")
_INNER_SEP_RE = re.compile(r"(?<=\w)[\._\-\*]+(?=\w)", flags=re.UNICODE)
_ELONGATED_RE = re.compile(r"(.)\1{2,}", flags=re.UNICODE)
_HAS_ALPHA_RE = re.compile(r"[a-zA-ZÀ-ỹ]", flags=re.UNICODE)
_HAS_LEET_RE = re.compile(r"[431057@]")
_OUTER_PUNCT_RE = re.compile(r"^([^\w]*)([\w\.\-\_\*@]+)([^\w]*)$", flags=re.UNICODE)


class BaseTextNormalizer:
    def normalize(self, text: str) -> str:
        raise NotImplementedError


class ClassicalVietnameseNormalizer(BaseTextNormalizer):
    """Multi-stage static normalizer:
    1) Strip obfuscation separators inside tokens (e.g., r.á.c -> rác)
    2) Collapse character elongation (e.g., nguuu -> ngu)
    3) Reverse leetspeak only on mixed alphanumeric tokens (avoids corrupting pure numbers)
    4) Dictionary lookup for Vietnamese teencode
    """

    def __init__(self, extra_lexicon: Dict[str, str] | None = None) -> None:
        self.lexicon = dict(NORMALIZE_LEXICON)
        if extra_lexicon:
            self.lexicon.update({k.lower(): v for k, v in extra_lexicon.items()})

    def normalize_token(self, token: str) -> str:
        m = _OUTER_PUNCT_RE.match(token)
        if not m:
            return token
        pre, core, suf = m.group(1), m.group(2), m.group(3)
        low = core.lower()

        # Direct dictionary hit before structural edits
        if low in self.lexicon:
            return f"{pre}{self.lexicon[low]}{suf}"

        # Stage 1: remove internal obfuscation separators (r.á.c -> rác, n_g_u -> ngu)
        cleaned = _INNER_SEP_RE.sub("", low)

        # Stage 2: collapse repeated characters (nguuu -> ngu, ch33t -> ch3t)
        cleaned = _ELONGATED_RE.sub(r"\1", cleaned)
        if cleaned in self.lexicon:
            return f"{pre}{self.lexicon[cleaned]}{suf}"

        # Stage 3: reverse leetspeak only if token contains at least one letter
        if _HAS_ALPHA_RE.search(cleaned) and _HAS_LEET_RE.search(cleaned):
            deleet = cleaned.translate(_LEET_REVERSE)
            if deleet in self.lexicon:
                return f"{pre}{self.lexicon[deleet]}{suf}"
            cleaned = deleet

        return f"{pre}{cleaned}{suf}"

    def normalize(self, text: str) -> str:
        tokens = text.split()
        norm_tokens: List[str] = [self.normalize_token(tok) for tok in tokens]
        return " ".join(norm_tokens)