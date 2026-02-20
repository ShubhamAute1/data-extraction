#!/usr/bin/env python3
"""
pair_map.py

Read two documents (plain text or .docx), align paragraphs using
content-similarity scoring (not positional matching), detect languages
per-file, and produce a JSON dataset mapping each source paragraph to
its translation. Produces bidirectional examples for fine-tuning.

Uses dynamic programming (Needleman-Wunsch style) to find the optimal
alignment between EN and DE paragraphs based on shared numbers, formulas,
length ratio, and other language-independent features.

Usage:
  python pair_map.py --file1 path/to/a.docx --file2 path/to/b.docx --out dataset.json
  python pair_map.py --dir path/to/axalta --out dataset.json

Dependencies: langdetect, python-docx
  pip install -r requirements.txt
"""
import argparse
import json
import re
import sys
from pathlib import Path

try:
    from langdetect import detect_langs, DetectorFactory
    DetectorFactory.seed = 0
except Exception:
    print("Missing dependency 'langdetect'. Install with: pip install langdetect", file=sys.stderr)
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
# Language detection
# ---------------------------------------------------------------------------

def detect_language(text: str):
    """Return language code and a confidence score (0..1)."""
    text = text.strip()
    if not text:
        return None, 0.0
    try:
        langs = detect_langs(text)
        if not langs:
            return None, 0.0
        top = langs[0]
        return top.lang, float(top.prob)
    except Exception:
        return None, 0.0


def detect_file_language(filepath: Path, sample_size: int = 10):
    """Detect the dominant language of a file by sampling its content."""
    try:
        lines = read_lines(filepath)
    except Exception as e:
        print(f"Warning: could not read {filepath.name} for language detection: {e}")
        return None
    sample_lines = [l.strip() for l in lines if l.strip()][:sample_size]
    if not sample_lines:
        return None
    combined = " ".join(sample_lines)
    lang, conf = detect_language(combined)
    return lang


# ---------------------------------------------------------------------------
# Token extraction for similarity scoring
# ---------------------------------------------------------------------------

# Regex patterns for language-independent tokens
_NUM_PATTERN = re.compile(r'\d+(?:[.,]\d+)*')  # numbers like 12, 3.14, 1,000
_FORMULA_PATTERN = re.compile(r'[A-Z][a-z]?\d*(?:[₂₃₄₅₆₇₈₉₀]|\d)+')  # SiO2, TiO2, CaCO3
_UNIT_PATTERN = re.compile(r'(?:°C|°F|wt%|mol%|vol%|mg|kg|g/eq|cPs|rpm|ppm|nm|mm|cm|µm|microns?|Daltons?|KOH|MHz|kHz|GHz)')
_REF_PATTERN = re.compile(r'ASTM\s*[A-Z]?\d+[-–]?\d*')  # ASTM references
_PARENS_PATTERN = re.compile(r'\([^)]{1,30}\)')  # short parenthetical content


def extract_tokens(text: str) -> set:
    """Extract language-independent tokens from text for similarity comparison."""
    tokens = set()

    # Numbers
    for m in _NUM_PATTERN.finditer(text):
        tokens.add(('num', m.group()))

    # Chemical formulas
    for m in _FORMULA_PATTERN.finditer(text):
        tokens.add(('formula', m.group()))

    # Units
    for m in _UNIT_PATTERN.finditer(text):
        tokens.add(('unit', m.group()))

    # ASTM references
    for m in _REF_PATTERN.finditer(text):
        tokens.add(('ref', m.group().strip()))

    # Short parenthetical content (often identical across languages)
    for m in _PARENS_PATTERN.finditer(text):
        content = m.group()
        # Only keep if it contains numbers or uppercase (likely a reference)
        if re.search(r'[0-9A-Z]', content):
            tokens.add(('paren', content))

    return tokens


def similarity_score(text_a: str, text_b: str) -> float:
    """Compute similarity between two paragraphs using language-independent features.

    Returns a score from 0.0 (no similarity) to 1.0+ (high similarity).
    Higher scores indicate better alignment candidates.
    """
    if not text_a.strip() or not text_b.strip():
        return 0.0

    score = 0.0

    # --- 1. Shared tokens (most important signal) ---
    tokens_a = extract_tokens(text_a)
    tokens_b = extract_tokens(text_b)

    if tokens_a and tokens_b:
        shared = tokens_a & tokens_b
        total = tokens_a | tokens_b
        if total:
            jaccard = len(shared) / len(total)
            score += jaccard * 5.0  # heavily weight shared tokens

            # Bonus for many shared tokens
            if len(shared) >= 3:
                score += 1.0
            if len(shared) >= 5:
                score += 1.0

    # --- 2. Length ratio ---
    len_a = len(text_a)
    len_b = len(text_b)
    if len_a > 0 and len_b > 0:
        ratio = min(len_a, len_b) / max(len_a, len_b)
        # German is typically 10-30% longer than English
        # Good translations have ratio 0.6 - 1.0
        if ratio >= 0.5:
            score += ratio * 2.0  # up to 2.0 for perfect length match
        else:
            score -= 1.0  # penalty for very different lengths

    # --- 3. Sentence count similarity ---
    # Count sentences by periods followed by space or end
    sent_a = max(1, len(re.findall(r'[.!?]\s', text_a)) + 1)
    sent_b = max(1, len(re.findall(r'[.!?]\s', text_b)) + 1)
    sent_ratio = min(sent_a, sent_b) / max(sent_a, sent_b)
    score += sent_ratio * 1.0  # up to 1.0 for matching sentence count

    # --- 4. Shared special characters / structure ---
    # Semicolons, colons, numbered list items
    special_a = set(re.findall(r'[;:§©®™]', text_a))
    special_b = set(re.findall(r'[;:§©®™]', text_b))
    if special_a and special_a == special_b:
        score += 0.5

    # Numbered list items (e.g., "1.", "2.", "(a)", "(i)")
    list_a = set(re.findall(r'(?:^|\s)(\d+\.|\([a-z]\)|\([ivx]+\))', text_a))
    list_b = set(re.findall(r'(?:^|\s)(\d+\.|\([a-z]\)|\([ivx]+\))', text_b))
    if list_a and list_a == list_b:
        score += 0.5

    return score


# ---------------------------------------------------------------------------
# Dynamic programming paragraph alignment
# ---------------------------------------------------------------------------

def align_paragraphs(lines_en: list, lines_de: list, band_width: int = 50):
    """Align EN and DE paragraphs using dynamic programming.

    Uses banded Needleman-Wunsch alignment to find optimal matching.
    Returns a list of (en_idx, de_idx) tuples for matched paragraphs.

    Args:
        lines_en: List of English paragraph strings
        lines_de: List of German paragraph strings
        band_width: Only consider alignments within this many positions of the diagonal
    """
    # Filter to non-empty paragraphs but keep track of original indices
    en_items = [(i, lines_en[i]) for i in range(len(lines_en)) if lines_en[i].strip()]
    de_items = [(j, lines_de[j]) for j in range(len(lines_de)) if lines_de[j].strip()]

    n = len(en_items)
    m = len(de_items)

    if n == 0 or m == 0:
        return []

    # Skip penalty for unmatched paragraphs
    SKIP_PENALTY = -0.5
    # Minimum score threshold for a pair to be considered a valid match
    MIN_MATCH_SCORE = 0.5

    # DP table: dp[i][j] = best score aligning en_items[:i] with de_items[:j]
    # Use dictionary for banded implementation to save memory
    dp = {}
    backtrack = {}

    dp[(0, 0)] = 0.0
    backtrack[(0, 0)] = None

    # Initialize first row (skip all DE)
    for j in range(1, m + 1):
        if j <= band_width:
            dp[(0, j)] = dp[(0, j - 1)] + SKIP_PENALTY
            backtrack[(0, j)] = (0, j - 1, 'skip_de')

    # Initialize first column (skip all EN)
    for i in range(1, n + 1):
        if i <= band_width:
            dp[(i, 0)] = dp[(i - 1, 0)] + SKIP_PENALTY
            backtrack[(i, 0)] = (i - 1, 0, 'skip_en')

    # Fill DP table with banding
    for i in range(1, n + 1):
        # Compute the expected j position on the diagonal
        expected_j = int(i * m / n) if n > 0 else i
        j_start = max(1, expected_j - band_width)
        j_end = min(m, expected_j + band_width)

        for j in range(j_start, j_end + 1):
            candidates = []

            # Option 1: Match en_items[i-1] with de_items[j-1]
            prev = (i - 1, j - 1)
            if prev in dp:
                sim = similarity_score(en_items[i - 1][1], de_items[j - 1][1])
                match_score = sim if sim >= MIN_MATCH_SCORE else (sim + SKIP_PENALTY)
                candidates.append((dp[prev] + match_score, prev, 'match'))

            # Option 2: Skip EN paragraph
            prev = (i - 1, j)
            if prev in dp:
                candidates.append((dp[prev] + SKIP_PENALTY, prev, 'skip_en'))

            # Option 3: Skip DE paragraph
            prev = (i, j - 1)
            if prev in dp:
                candidates.append((dp[prev] + SKIP_PENALTY, prev, 'skip_de'))

            if candidates:
                best = max(candidates, key=lambda x: x[0])
                dp[(i, j)] = best[0]
                backtrack[(i, j)] = (best[1][0], best[1][1], best[2])

    # Backtrack to recover alignment
    aligned_pairs = []
    i, j = n, m

    # Find the endpoint (should be (n, m) if it exists)
    if (n, m) not in dp:
        # Find the closest valid endpoint
        best_end = None
        best_score = float('-inf')
        for (ci, cj), score in dp.items():
            if ci == n or cj == m:
                if score > best_score:
                    best_score = score
                    best_end = (ci, cj)
        if best_end:
            i, j = best_end
        else:
            # Fallback: no valid alignment found
            return []

    while (i, j) in backtrack and backtrack[(i, j)] is not None:
        prev_i, prev_j, action = backtrack[(i, j)]
        if action == 'match':
            en_orig_idx = en_items[i - 1][0]
            de_orig_idx = de_items[j - 1][0]
            sim = similarity_score(en_items[i - 1][1], de_items[j - 1][1])
            if sim >= MIN_MATCH_SCORE:
                aligned_pairs.append((en_orig_idx, de_orig_idx, sim))
        i, j = prev_i, prev_j

    aligned_pairs.reverse()
    return aligned_pairs


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------

def make_entry(src_lang: str, tgt_lang: str, src_text: str, tgt_text: str):
    instruction = f"Translate the following text from {src_lang} to {tgt_lang}."
    return {"instruction": instruction, "input": src_text, "output": tgt_text}


def process_pair(file1: Path, file2: Path, bidirectional: bool = True):
    """Process a single pair of files using content-similarity alignment."""
    lines1 = read_lines(file1)
    lines2 = read_lines(file2)

    n1 = len(lines1)
    n2 = len(lines2)
    non_empty_1 = sum(1 for l in lines1 if l.strip())
    non_empty_2 = sum(1 for l in lines2 if l.strip())

    # Align paragraphs using content similarity
    aligned = align_paragraphs(lines1, lines2)

    print(f"    Paragraphs: {n1} vs {n2} (non-empty: {non_empty_1} vs {non_empty_2})")
    print(f"    Aligned pairs: {len(aligned)} (coverage: {len(aligned)}/{max(non_empty_1, non_empty_2)})")

    dataset = []

    for en_idx, de_idx, sim_score in aligned:
        a = lines1[en_idx]
        b = lines2[de_idx]

        if not a.strip() or not b.strip():
            continue

        # Use file-level language detection (already determined by find_pairs_in_dir)
        # file1 = EN, file2 = DE
        dataset.append(make_entry("English", "German", a, b))
        if bidirectional:
            dataset.append(make_entry("German", "English", b, a))

    return dataset


# ---------------------------------------------------------------------------
# Pair discovery
# ---------------------------------------------------------------------------

def find_pairs_in_dir(root_dir: Path):
    """Find pairs in subfolders: each subfolder should have exactly 2 .docx files.

    Language is determined by reading file content (not filenames).
    """
    pairs = []
    for subdir in sorted(root_dir.iterdir()):
        if not subdir.is_dir():
            continue
        docx_files = list(subdir.glob("*.docx"))
        if len(docx_files) != 2:
            print(f"Skipping {subdir.name}: found {len(docx_files)} .docx files, expected 2.")
            continue

        f1, f2 = docx_files

        # Detect language from file content
        lang1 = detect_file_language(f1)
        lang2 = detect_file_language(f2)

        if lang1 == "en" and lang2 == "de":
            en_file, de_file = f1, f2
        elif lang1 == "de" and lang2 == "en":
            en_file, de_file = f2, f1
        elif lang1 == "en":
            en_file, de_file = f1, f2
        elif lang2 == "en":
            en_file, de_file = f2, f1
        elif lang1 == "de":
            en_file, de_file = f2, f1
        elif lang2 == "de":
            en_file, de_file = f1, f2
        else:
            print(f"Warning: could not detect languages for {subdir.name}, assuming first=EN, second=DE.")
            en_file, de_file = f1, f2

        print(f"  {subdir.name}: EN={en_file.name}, DE={de_file.name}")
        pairs.append((en_file, de_file))
    return pairs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Map parallel docs into a JSON dataset for fine-tuning.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file1", help="First file (txt or docx)")
    group.add_argument("--dir", help="Directory containing subfolders with pairs of .docx files")
    parser.add_argument("--file2", help="Second file (txt or docx, required if --file1)")
    parser.add_argument("--out", default="dataset.json", help="Output JSON file (array)")
    parser.add_argument("--no-bidirectional", dest="bidirectional", action="store_false", help="Do not emit the reverse examples")
    args = parser.parse_args()

    dataset = []

    if args.file1:
        if not args.file2:
            parser.error("--file2 is required when --file1 is used")
        f1 = Path(args.file1)
        f2 = Path(args.file2)
        dataset.extend(process_pair(f1, f2, args.bidirectional))
    elif args.dir:
        root = Path(args.dir)
        pairs = find_pairs_in_dir(root)
        for en_file, de_file in pairs:
            print(f"Processing pair: {en_file.name} (EN) and {de_file.name} (DE)")
            dataset.extend(process_pair(en_file, de_file, args.bidirectional))

    outp = Path(args.out)
    outp.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nWrote {len(dataset)} examples to {outp}")


if __name__ == "__main__":
    main()
