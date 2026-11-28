"""Fit a prompt into the CLIP 77-token window without cutting words at random.

CLIP (the text encoder of Stable Diffusion) reads at most 77 tokens, 2 of which
are the start/end markers, so 75 are usable. Anything longer is silently cut
off at the tail by the pipeline. compress_prompt() does the cutting on purpose:

1. drop exact duplicate sentences;
2. drop meta-instructions that describe the pipeline, not the picture
   ("keyframe 8 of 8", "keep the same characters throughout the sequence");
3. drop filler words (articles, "this", "that", ...);
4. keep whole comma-separated phrases in their original order while they fit,
   skipping the ones that do not (a shorter later phrase may still fit).

The result reports what was removed so nothing disappears silently.
"""
import re
from typing import Callable, Dict, List

CLIP_USABLE_TOKENS = 75

# Sentences that talk about the generation pipeline rather than the image.
META_PATTERNS = [
    r"^\s*(sequential\s+)?(animation\s+)?(key\s*frame|frame|shot|scene|panel)\s+\d+\s*(of|/)\s*\d+\b",
    r"^\s*this\s+is\s+(one|a)\s+(frame|shot|panel|keyframe)\b",
    r"^\s*keep\s+the\s+same\b",
    r"^\s*(maintain|preserve|ensure)\s+(the\s+same|consistent|consistency)\b",
    r"\bthroughout\s+the\s+(sequence|animation|video|story)\b",
]
META_RE = [re.compile(p, re.I) for p in META_PATTERNS]

FILLER_WORDS = {
    "the", "a", "an", "of", "this", "that", "these", "those", "is", "are", "was",
    "were", "be", "been", "being", "one", "same", "very", "really", "just",
}


def _clean_spaces(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text.strip(" ,.;:")


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"[.!?\n]+", text) if s.strip(" ,;:")]


def _split_phrases(sentence: str) -> List[str]:
    return [p.strip() for p in re.split(r"[,;:]", sentence) if p.strip()]


def _drop_filler(phrase: str) -> str:
    words = [w for w in phrase.split() if w.lower() not in FILLER_WORDS]
    return " ".join(words)


def compress_prompt(
    prompt: str,
    count_tokens: Callable[[str], int],
    budget: int = CLIP_USABLE_TOKENS,
) -> Dict:
    """Return {"prompt", "original_tokens", "final_tokens", "changed", "dropped", "truncated"}."""
    original = _clean_spaces(prompt)
    original_tokens = count_tokens(original)
    info = {
        "prompt": original,
        "original_tokens": original_tokens,
        "final_tokens": original_tokens,
        "changed": False,
        "dropped": [],
        "truncated": False,
    }
    if original_tokens <= budget:
        return info

    dropped: List[str] = []

    # 1 + 2: dedupe sentences, drop meta-instructions.
    seen = set()
    sentences: List[str] = []
    for sentence in _split_sentences(prompt):
        key = _clean_spaces(sentence).lower()
        if key in seen:
            dropped.append(sentence)
            continue
        seen.add(key)
        if any(r.search(sentence) for r in META_RE):
            dropped.append(sentence)
            continue
        sentences.append(sentence)

    def join(sents: List[str]) -> str:
        return _clean_spaces(", ".join(_clean_spaces(s) for s in sents))

    text = join(sentences)
    if text and count_tokens(text) <= budget:
        return _finish(info, text, dropped, False, count_tokens)

    # 3: split into phrases, dedupe phrases, drop filler words.
    phrases: List[str] = []
    seen_phrases = set()
    for sentence in sentences:
        for phrase in _split_phrases(sentence):
            slim = _drop_filler(phrase)
            key = slim.lower()
            if not slim or key in seen_phrases:
                if phrase:
                    dropped.append(phrase)
                continue
            seen_phrases.add(key)
            phrases.append(slim)

    text = ", ".join(phrases)
    if text and count_tokens(text) <= budget:
        return _finish(info, text, dropped, False, count_tokens)

    # 4: keep whole phrases in order while they fit; skip those that do not.
    kept: List[str] = []
    for phrase in phrases:
        candidate = ", ".join(kept + [phrase])
        if count_tokens(candidate) <= budget:
            kept.append(phrase)
        else:
            dropped.append(phrase)

    truncated = False
    if not kept:
        # The very first phrase alone is too long: cut it by words, and say so.
        words = phrases[0].split() if phrases else original.split()
        while words and count_tokens(" ".join(words)) > budget:
            words.pop()
        kept = [" ".join(words)]
        truncated = True
    return _finish(info, ", ".join(kept), dropped, truncated, count_tokens)


def _finish(info, text, dropped, truncated, count_tokens):
    info.update(
        prompt=text,
        final_tokens=count_tokens(text),
        changed=True,
        dropped=[_clean_spaces(d) for d in dropped if _clean_spaces(d)],
        truncated=truncated,
    )
    return info
