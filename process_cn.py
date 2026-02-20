#!/usr/bin/env python3
"""
process_cn.py

Process English-Chinese document pairs from the 'new' subfolder.
Uses the same content-similarity alignment as pair_map.py.
Outputs dataset_cn.json with bidirectional EN<->CN translation pairs.

Usage:
  python process_cn.py
"""
import json
import re
import sys
from pathlib import Path

try:
    from langdetect import detect_langs, DetectorFactory
    DetectorFactory.seed = 0
except Exception:
    print("Missing dependency 'langdetect'.", file=sys.stderr)
    raise

try:
    from docx import Document
except Exception:
    Document = None


# ---------------------------------------------------------------------------
# File reading
# ---------------------------------------------------------------------------

def read_lines(path: Path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    suffix = p.suffix.lower()
    lines = []
    if suffix == ".docx":
        if Document is None:
            raise RuntimeError("python-docx not installed. Install with: pip install python-docx")
        doc = Document(str(p))
        for para in doc.paragraphs:
            text = para.text.strip()
            lines.append(text)
    else:
        text = p.read_text(encoding="utf-8", errors="surrogateescape")
        lines = [line.rstrip() for line in text.splitlines()]
    return lines


# ---------------------------------------------------------------------------
# Token extraction and similarity scoring (same as pair_map.py)
# ---------------------------------------------------------------------------

_NUM_PATTERN = re.compile(r'\d+(?:[.,]\d+)*')
_FORMULA_PATTERN = re.compile(r'[A-Z][a-z]?\d*(?:[₂₃₄₅₆₇₈₉₀]|\d)+')
_UNIT_PATTERN = re.compile(r'(?:°C|°F|wt%|mol%|vol%|mg|kg|g/eq|cPs|rpm|ppm|nm|mm|cm|µm|microns?|Daltons?|KOH|MHz|kHz|GHz)')
_REF_PATTERN = re.compile(r'ASTM\s*[A-Z]?\d+[-–]?\d*')
_PARENS_PATTERN = re.compile(r'\([^)]{1,30}\)')


def extract_tokens(text: str) -> set:
    tokens = set()
    for m in _NUM_PATTERN.finditer(text):
        tokens.add(('num', m.group()))
    for m in _FORMULA_PATTERN.finditer(text):
        tokens.add(('formula', m.group()))
    for m in _UNIT_PATTERN.finditer(text):
        tokens.add(('unit', m.group()))
    for m in _REF_PATTERN.finditer(text):
        tokens.add(('ref', m.group().strip()))
    for m in _PARENS_PATTERN.finditer(text):
        content = m.group()
        if re.search(r'[0-9A-Z]', content):
            tokens.add(('paren', content))
    return tokens


def similarity_score(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0

    score = 0.0

    # Shared tokens
    tokens_a = extract_tokens(text_a)
    tokens_b = extract_tokens(text_b)
    if tokens_a and tokens_b:
        shared = tokens_a & tokens_b
        total = tokens_a | tokens_b
        if total:
            jaccard = len(shared) / len(total)
            score += jaccard * 5.0
            if len(shared) >= 3:
                score += 1.0
            if len(shared) >= 5:
                score += 1.0

    # Length ratio — Chinese text is typically much shorter than English
    # (Chinese characters carry more information per character)
    len_a = len(text_a)
    len_b = len(text_b)
    if len_a > 0 and len_b > 0:
        ratio = min(len_a, len_b) / max(len_a, len_b)
        # For EN-CN, ratio can be as low as 0.3 (Chinese is very compact)
        if ratio >= 0.2:
            score += ratio * 2.0
        else:
            score -= 1.0

    # Sentence count
    sent_a = max(1, len(re.findall(r'[.!?。！？]\s?', text_a)) + 1)
    sent_b = max(1, len(re.findall(r'[.!?。！？]\s?', text_b)) + 1)
    sent_ratio = min(sent_a, sent_b) / max(sent_a, sent_b)
    score += sent_ratio * 1.0

    # Shared special characters
    special_a = set(re.findall(r'[;:§©®™]', text_a))
    special_b = set(re.findall(r'[;:§©®™]', text_b))
    if special_a and special_a == special_b:
        score += 0.5

    # Numbered list items
    list_a = set(re.findall(r'(?:^|\s)(\d+\.|\([a-z]\)|\([ivx]+\))', text_a))
    list_b = set(re.findall(r'(?:^|\s)(\d+\.|\([a-z]\)|\([ivx]+\))', text_b))
    if list_a and list_a == list_b:
        score += 0.5

    return score


# ---------------------------------------------------------------------------
# DP paragraph alignment (same as pair_map.py)
# ---------------------------------------------------------------------------

def align_paragraphs(lines_en: list, lines_cn: list, band_width: int = 50):
    en_items = [(i, lines_en[i]) for i in range(len(lines_en)) if lines_en[i].strip()]
    cn_items = [(j, lines_cn[j]) for j in range(len(lines_cn)) if lines_cn[j].strip()]

    n = len(en_items)
    m = len(cn_items)

    if n == 0 or m == 0:
        return []

    SKIP_PENALTY = -0.5
    MIN_MATCH_SCORE = 0.5

    dp = {}
    backtrack = {}

    dp[(0, 0)] = 0.0
    backtrack[(0, 0)] = None

    for j in range(1, m + 1):
        if j <= band_width:
            dp[(0, j)] = dp[(0, j - 1)] + SKIP_PENALTY
            backtrack[(0, j)] = (0, j - 1, 'skip_cn')

    for i in range(1, n + 1):
        if i <= band_width:
            dp[(i, 0)] = dp[(i - 1, 0)] + SKIP_PENALTY
            backtrack[(i, 0)] = (i - 1, 0, 'skip_en')

    for i in range(1, n + 1):
        expected_j = int(i * m / n) if n > 0 else i
        j_start = max(1, expected_j - band_width)
        j_end = min(m, expected_j + band_width)

        for j in range(j_start, j_end + 1):
            candidates = []

            prev = (i - 1, j - 1)
            if prev in dp:
                sim = similarity_score(en_items[i - 1][1], cn_items[j - 1][1])
                match_score = sim if sim >= MIN_MATCH_SCORE else (sim + SKIP_PENALTY)
                candidates.append((dp[prev] + match_score, prev, 'match'))

            prev = (i - 1, j)
            if prev in dp:
                candidates.append((dp[prev] + SKIP_PENALTY, prev, 'skip_en'))

            prev = (i, j - 1)
            if prev in dp:
                candidates.append((dp[prev] + SKIP_PENALTY, prev, 'skip_cn'))

            if candidates:
                best = max(candidates, key=lambda x: x[0])
                dp[(i, j)] = best[0]
                backtrack[(i, j)] = (best[1][0], best[1][1], best[2])

    aligned_pairs = []
    i, j = n, m

    if (n, m) not in dp:
        best_end = None
        best_score = float('-inf')
        for (ci, cj), s in dp.items():
            if ci == n or cj == m:
                if s > best_score:
                    best_score = s
                    best_end = (ci, cj)
        if best_end:
            i, j = best_end
        else:
            return []

    while (i, j) in backtrack and backtrack[(i, j)] is not None:
        prev_i, prev_j, action = backtrack[(i, j)]
        if action == 'match':
            en_orig_idx = en_items[i - 1][0]
            cn_orig_idx = cn_items[j - 1][0]
            sim = similarity_score(en_items[i - 1][1], cn_items[j - 1][1])
            if sim >= MIN_MATCH_SCORE:
                aligned_pairs.append((en_orig_idx, cn_orig_idx, sim))
        i, j = prev_i, prev_j

    aligned_pairs.reverse()
    return aligned_pairs


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------

def make_entry(src_lang: str, tgt_lang: str, src_text: str, tgt_text: str):
    instruction = f"Translate the following text from {src_lang} to {tgt_lang}."
    return {"instruction": instruction, "input": src_text, "output": tgt_text}


def process_pair(en_file: Path, cn_file: Path, pair_name: str, bidirectional: bool = True):
    lines_en = read_lines(en_file)
    lines_cn = read_lines(cn_file)

    n_en = len(lines_en)
    n_cn = len(lines_cn)
    non_empty_en = sum(1 for l in lines_en if l.strip())
    non_empty_cn = sum(1 for l in lines_cn if l.strip())

    aligned = align_paragraphs(lines_en, lines_cn)

    print(f"  [{pair_name}]")
    print(f"    EN: {en_file.name}")
    print(f"    CN: {cn_file.name}")
    print(f"    Paragraphs: {n_en} vs {n_cn} (non-empty: {non_empty_en} vs {non_empty_cn})")
    print(f"    Aligned pairs: {len(aligned)} (coverage: {len(aligned)}/{max(non_empty_en, non_empty_cn)})")

    dataset = []
    for en_idx, cn_idx, sim_score in aligned:
        a = lines_en[en_idx]
        b = lines_cn[cn_idx]

        if not a.strip() or not b.strip():
            continue

        dataset.append(make_entry("English", "Chinese", a, b))
        if bidirectional:
            dataset.append(make_entry("Chinese", "English", b, a))

    return dataset


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    new_dir = Path("Axalta/new")

    if not new_dir.exists():
        print(f"Error: directory '{new_dir}' not found.", file=sys.stderr)
        sys.exit(1)

    # Define the 3 pairs manually based on document numbers
    pairs = [
        {
            "name": "176.0552 - Coating Compositions Including Binder Components",
            "en": "176.0552US Application_English.docx",
            "cn": "176.0552US_CN App Translated_includes Description_Claims_Abstract.docx",
        },
        {
            "name": "176.0702 - Method of Applying a Coating Composition",
            "en": "176.0702PC_Application_English.docx",
            "cn": "176.0702CN_CN App Translated_includes Descr_Claims_Abstract.docx",
        },
        {
            "name": "176.0745 - Two-Part (2K) Water-Borne Coating Composition",
            "en": "176.0745USP_Application_English.docx",
            "cn": "176.0745CN_Translated_Includes Descr_Claims_Abstract.docx",
        },
    ]

    dataset = []

    print("=" * 70)
    print("Processing English-Chinese Document Pairs")
    print("=" * 70)

    for pair in pairs:
        en_path = new_dir / pair["en"]
        cn_path = new_dir / pair["cn"]

        if not en_path.exists():
            print(f"  WARNING: EN file not found: {en_path}")
            continue
        if not cn_path.exists():
            print(f"  WARNING: CN file not found: {cn_path}")
            continue

        entries = process_pair(en_path, cn_path, pair["name"])
        dataset.extend(entries)
        print()

    out_path = Path("dataset_cn.json")
    out_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 70)
    en_cn = sum(1 for e in dataset if "English to Chinese" in e["instruction"])
    cn_en = sum(1 for e in dataset if "Chinese to English" in e["instruction"])
    print(f"Total entries: {len(dataset)} (EN->CN: {en_cn}, CN->EN: {cn_en})")
    print(f"Written to: {out_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
