"""Morphological & surface-feature unknown-word (<UNK>) classes and Amharic homophone folding."""

from __future__ import annotations

import collections
import re
import unicodedata
from dataclasses import dataclass


# Amharic homophone families (all 7 orders + labiovelars where applicable)
_HOMOPHONE_GROUPS = [
    ("ሀሁሂሃሄህሆ", "ሐሑሒሓሔሕሖ"),
    ("ሀሁሂሃሄህሆ", "ኀኁኂኃኄኅኆ"),
    ("ሰሱሲሳሴስሶ", "ሠሡሢሣሤሥሦ"),
    ("አኡኢኣኤእኦ", "ዐዑዒዓዔዕዖ"),
    ("ጸጹጺጻጼጽጾ", "ፀፁፂፃፄፅፆ"),
]

_HOMOPHONE_TABLE = str.maketrans(
    {src: dst for dst_grp, src_grp in _HOMOPHONE_GROUPS for src, dst in zip(src_grp, dst_grp)}
)

_ETHIOPIC_NUM_RE = re.compile(r"[\u1369-\u137c]")


def fold_homophones(word: str) -> str:
    """Normalise Amharic orthographic homophones (ሐ/ኀ->ሀ, ሠ->ሰ, ዐ->አ, ፀ->ጸ)."""
    return word.translate(_HOMOPHONE_TABLE)


def _is_punct_only(word: str) -> bool:
    return bool(word) and all(unicodedata.category(ch).startswith(("P", "S")) for ch in word)


def _has_digit(word: str) -> bool:
    return any(ch.isdigit() for ch in word) or bool(_ETHIOPIC_NUM_RE.search(word))


def _has_latin(word: str) -> bool:
    return any(("a" <= ch.lower() <= "z") for ch in word)


@dataclass
class UnkMapper:
    """Maps unseen words to surface-feature / affix <UNK> class tokens learned from training data."""

    prefixes: list[str]
    suffixes: list[str]
    use_punc_num_latin: bool = True
    use_prefixes: bool = True
    use_suffixes: bool = True
    use_homophone_folding: bool = True

    @classmethod
    def fit(
        cls,
        train_words: list[str],
        top_n_prefixes: int = 120,
        top_n_suffixes: int = 60,
        use_punc_num_latin: bool = True,
        use_prefixes: bool = True,
        use_suffixes: bool = True,
        use_homophone_folding: bool = True,
    ) -> "UnkMapper":
        pref_counts: collections.Counter[str] = collections.Counter()
        suff_counts: collections.Counter[str] = collections.Counter()

        for raw_w in train_words:
            w = fold_homophones(raw_w) if use_homophone_folding else raw_w
            if len(w) < 3 or _is_punct_only(w) or _has_digit(w) or _has_latin(w):
                continue
            for plen in (2, 1):
                if len(w) > plen + 1:
                    pref_counts[w[:plen]] += 1
            for slen in (2, 1):
                if len(w) > slen + 1:
                    suff_counts[w[-slen:]] += 1

        # Sort longest-first within top-N so 2-char affixes take priority over 1-char
        top_prefs = sorted([p for p, _ in pref_counts.most_common(top_n_prefixes)], key=lambda x: (-len(x), x))
        top_suffs = sorted([s for s, _ in suff_counts.most_common(top_n_suffixes)], key=lambda x: (-len(x), x))
        return cls(
            prefixes=top_prefs,
            suffixes=top_suffs,
            use_punc_num_latin=use_punc_num_latin,
            use_prefixes=use_prefixes,
            use_suffixes=use_suffixes,
            use_homophone_folding=use_homophone_folding,
        )

    def normalize(self, word: str) -> str:
        return fold_homophones(word) if self.use_homophone_folding else word

    def map_unk(self, word: str) -> str:
        w = self.normalize(word)
        if self.use_punc_num_latin:
            if _is_punct_only(w):
                return "<U_PUNC>"
            if _has_digit(w):
                return "<U_NUM>"
            if _has_latin(w):
                return "<U_LATIN>"
        if self.use_prefixes and len(w) >= 3:
            for p in self.prefixes:
                if w.startswith(p) and len(w) > len(p) + 1:
                    return f"<U_P{p}>"
        if self.use_suffixes and len(w) >= 3:
            for s in self.suffixes:
                if w.endswith(s) and len(w) > len(s) + 1:
                    return f"<U_S{s}>"
        return "<UNK>"

    def all_unk_tokens(self) -> list[str]:
        tokens = ["<UNK>"]
        if self.use_punc_num_latin:
            tokens.extend(["<U_PUNC>", "<U_NUM>", "<U_LATIN>"])
        if self.use_prefixes:
            tokens.extend(f"<U_P{p}>" for p in self.prefixes)
        if self.use_suffixes:
            tokens.extend(f"<U_S{s}>" for s in self.suffixes)
        return tokens
