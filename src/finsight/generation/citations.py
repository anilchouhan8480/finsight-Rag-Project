"""Citation parsing, validation and repair.

Markers like ``[2]``, ``[1][3]`` or ``[1, 3]`` are mapped back to the numbered sources. References
that point outside the source list are stripped and reported, so the UI never shows a citation
that cannot be traced to a retrieved passage. Bracketed numbers above 99 (e.g. "[2023]") are not
treated as citations. When a model leaves sentences uncited, ``attribute_citations`` links them
to the source that contains the same figures.
"""

from __future__ import annotations

import re

from finsight.index.bm25 import tokenize
from finsight.models import Citation, ScoredChunk

_REF = r"(?:(?:source|src|ref|s|n)\s*)?\d{1,2}"
# "[2]", "[1, 3]", and the variants small models produce: "[S1]", "[N1]", "[Source 2]".
CITATION_RE = re.compile(rf"\[({_REF}(?:\s*[,;]\s*{_REF})*)\]", re.I)


def parse_citations(
    answer: str, contexts: list[ScoredChunk]
) -> tuple[str, list[Citation], list[int]]:
    """Return ``(normalized_answer, citations_in_first_use_order, invalid_refs)``."""
    used: list[int] = []
    invalid: list[int] = []

    def replace(match: re.Match[str]) -> str:
        refs = [int(x) for x in re.findall(r"\d{1,2}", match.group(1))]
        valid = []
        for ref in refs:
            if 1 <= ref <= len(contexts):
                valid.append(ref)
                if ref not in used:
                    used.append(ref)
            elif ref not in invalid:
                invalid.append(ref)
        return "".join(f"[{ref}]" for ref in valid)

    normalized = CITATION_RE.sub(replace, answer)
    if invalid:
        normalized = re.sub(r"[ \t]+([.,;:])", r"\1", normalized)
    citations = [Citation.from_chunk(ref, contexts[ref - 1].chunk) for ref in used]
    return normalized, citations, invalid


_NUMBER_RE = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?")
# Numbers that are not figures: form names ("10-K") and page references ("p. 44").
_NOT_FIGURES_RE = re.compile(r"\b\d+-[KQ]\b|\bpp?\.\s*\d+(?:\s*-\s*\d+)?", re.I)
_SEGMENT_RE = re.compile(r"((?<=[.!?])\s+|\n+)")
_ABBREVIATION_RE = re.compile(r"\b(p|pp|no|inc|corp|co|ltd|vs|approx|e\.g|i\.e|u\.s)\.$", re.I)


def _figures(text: str) -> set[str]:
    """Distinctive numbers in a text, normalized ("$18,497" -> "18497"); years are ignored."""
    figures = set()
    for match in _NUMBER_RE.finditer(_NOT_FIGURES_RE.sub(" ", text)):
        raw = match.group(0).replace(",", "")
        if "." in raw:
            raw = raw.rstrip("0").rstrip(".")
        if re.fullmatch(r"(19|20)\d\d", raw) or len(raw.replace(".", "")) < 2:
            continue
        figures.add(raw)
    return figures


def _segments(answer: str) -> list[str]:
    """Split into alternating [sentence, separator, sentence, ...] without breaking "p. 44"."""
    parts = _SEGMENT_RE.split(answer)
    merged = [parts[0]]
    for i in range(1, len(parts) - 1, 2):
        separator, following = parts[i], parts[i + 1]
        if "\n" not in separator and _ABBREVIATION_RE.search(merged[-1]):
            merged[-1] += separator + following
        else:
            merged.extend([separator, following])
    return merged


def _label_citations(answer: str, contexts: list[ScoredChunk]) -> str:
    """Models sometimes cite by copying a source's header; turn "[<label>]" into "[n]"."""
    for ref, hit in enumerate(contexts, start=1):
        answer = answer.replace(f"[{hit.chunk.source_label}]", f"[{ref}]")
    return answer


def _best_source(sentence: str, figures: list[set[str]], vocab: list[set[str]]) -> int | None:
    wanted = _figures(sentence)
    if wanted:
        scores = [len(wanted & found) for found in figures]
        best = max(range(len(scores)), key=lambda i: (scores[i], -i))
        if scores[best]:
            return best + 1
    terms = set(tokenize(sentence))
    if len(terms) >= 4:
        overlaps = [len(terms & words) / len(terms) for words in vocab]
        best = max(range(len(overlaps)), key=lambda i: (overlaps[i], -i))
        if overlaps[best] >= 0.5:
            return best + 1
    return None


def attribute_citations(answer: str, contexts: list[ScoredChunk]) -> tuple[str, bool]:
    """Add ``[n]`` to uncited sentences whose figures (or wording) match a source.

    Smaller LLMs often ignore citation instructions; this keeps their answers verifiable.
    Sentences the model already cited are left untouched.
    """
    figures = [_figures(hit.chunk.text) for hit in contexts]
    vocab = [set(tokenize(hit.chunk.text)) for hit in contexts]
    labelled = _label_citations(answer, contexts)
    parts = _segments(labelled)
    changed = labelled != answer
    for i, part in enumerate(parts):
        if i % 2 or not part.strip() or CITATION_RE.search(part):
            continue
        ref = _best_source(part, figures, vocab)
        if ref is None:
            continue
        stripped = part.rstrip()
        if stripped[-1:] in ".!?":
            parts[i] = f"{stripped[:-1]} [{ref}]{stripped[-1]}{part[len(stripped) :]}"
        else:
            parts[i] = f"{stripped} [{ref}]{part[len(stripped) :]}"
        changed = True
    return "".join(parts), changed
