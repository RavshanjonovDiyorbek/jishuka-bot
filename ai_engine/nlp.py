"""Pure-Python Uzbek NLP utilities: normalization, stemming, TF-IDF + fuzzy matching, sentiment, and fact extraction."""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter

_APOSTROPHE_RE = re.compile(r"[’‘`ʻʹʼ´]")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_NON_WORD_RE = re.compile(r"[^\w\s']", re.UNICODE)
_MULTI_SPACE_RE = re.compile(r"\s+")

_UZ_SUFFIXES = (
    "larimiz",
    "laringiz",
    "dagi",
    "ning",
    "lar",
    "dan",
    "miz",
    "siz",
    "man",
    "san",
    "ing",
    "ga",
    "da",
    "ni",
    "mi",
    "ku",
    "im",
)

_NAME_STOPLIST = {
    "yaxshi",
    "zo'r",
    "zor",
    "charchagan",
    "xafa",
    "band",
    "bo'sh",
    "bosh",
    "tayyor",
    "xursand",
    "o'zbek",
    "ozbek",
    "talaba",
    "bola",
    "qiz",
    "yigit",
    "odam",
    "muxlis",
    "baxtli",
    "kasal",
    "och",
    "uyqusiragan",
    "shogird",
    "jangchi",
    "kamonchi",
    "yomon",
    "ajoyib",
    "tayyorgar",
    "qiziq",
    "zerikkan",
    "kim",
    "nima",
    "shunday",
    "bunday",
    "hali",
    "juda",
    "ancha",
}

_SENTIMENT_LEXICON: dict[str, set[str]] = {
    "flirty": {
        "chiroyli",
        "go'zal",
        "gozal",
        "sevaman",
        "sevgim",
        "asalim",
        "jonim",
        "yoqasan",
        "yoqasiz",
        "sog'indim",
        "sogindim",
        "maftun",
        "dilbar",
        "malika",
        "shirin",
        "romantik",
        "o'pib",
        "quchoq",
        "севаман",
        "жоним",
        "асалим",
        "гўзал",
        "соғиндим",
        "чиройли",
    },
    "positive": {
        "zo'r",
        "zor",
        "zo'rku",
        "zorku",
        "bomba",
        "chotki",
        "ajoyib",
        "yaxshi",
        "super",
        "klass",
        "rahmat",
        "raxmat",
        "tashakkur",
        "qoyil",
        "barakalla",
        "xursand",
        "baxtli",
        "kuchli",
        "eng",
        "dahshat",
        "muvaffaqiyat",
        "tabrik",
        "malades",
        "molodes",
        "gap yo'q",
        "gap yoq",
        "haha",
        "xaxa",
        "kulgi",
        "зўр",
        "ажойиб",
        "яхши",
        "раҳмат",
        "рахмат",
        "баракалла",
        "хурсанд",
        "бахтли",
        "қойил",
        "молодец",
    },
    "sad": {
        "xafa",
        "g'amgin",
        "gamgin",
        "yig'layapman",
        "yiglayapman",
        "zerikdim",
        "zerikarli",
        "charchadim",
        "charchab",
        "ezildim",
        "ko'nglim yo'q",
        "konglim yoq",
        "yolgi'z",
        "yolg'iz",
        "yolgiz",
        "og'ir",
        "ogir",
        "afsus",
        "tushkun",
        "siqildim",
        "alam",
        "хафа",
        "чарчадим",
        "сиқилдим",
        "зерикдим",
        "ёлғиз",
        "ғамгин",
        "тушкун",
        "афсус",
    },
    "negative": {
        "ahmoq",
        "jinni",
        "yaramas",
        "yomon",
        "bezor",
        "yo'qol",
        "yoqol",
        "tentak",
        "axmoq",
        "bema'ni",
        "bemani",
        "kuchsiz",
        "nafrat",
        "yolg'on",
        "yolg'onchi",
        "asab",
        "jonga tegdi",
        "poqi",
        "poq",
        "po'q",
        "yepsan",
        "yeding",
        "ахмоқ",
        "аҳмоқ",
        "жинни",
        "ёмон",
        "безор",
        "йўқол",
        "тентак",
        "нафрат",
        "ёлғон",
        "асаб",
    },
}

_NEGATED_POSITIVE_RE = re.compile(
    r"\b(?:yaxshi|zo'r|zor|chiroyli|ajoyib|xursand|baxtli|яхши|зўр|чиройли|хурсанд)\s+(?:emas|emasman|emassan|эмас|эмасман|эмассан)\b"
    r"|\b(?:yoqmaydi|yoqmadi|yoqmayapti|ёқмайди|ёқмади|ёқмаяпти)\b",
    re.IGNORECASE,
)

_NEGATED_NEGATIVE_OR_SAD_RE = re.compile(
    r"\b(?:yomon|xafa|g'amgin|gamgin|charchagan|siqilgan|ёмон|хафа|чарчаган)\s+(?:emas|emasman|emassan|эмас|эмасман|эмассан)\b"
    r"|\b(?:charchamadim|siqilmadim|xafa bo'lmadim|xafa bolmadim|чарчамадим|сиқилмадим)\b",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Lowercase, unify apostrophes, collapse 3+ repeated chars, and strip punctuation."""
    cleaned = _APOSTROPHE_RE.sub("'", text.lower())
    cleaned = _REPEAT_CHAR_RE.sub(r"\1\1", cleaned)
    cleaned = _NON_WORD_RE.sub(" ", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def light_stem_uz(word: str) -> str:
    """Strip common Uzbek suffixes from the end of a word if stem stays >= 3 chars."""
    stem = word
    for suffix in _UZ_SUFFIXES:
        if stem.endswith(suffix) and len(stem) - len(suffix) >= 3:
            stem = stem[: -len(suffix)]
            break
    return stem


def deep_stem_uz(word: str, max_passes: int = 2) -> str:
    """Iteratively strip up to max_passes Uzbek suffixes for agglutinative memory recall."""
    stem = word
    for _ in range(max_passes):
        next_stem = light_stem_uz(stem)
        if next_stem == stem:
            break
        stem = next_stem
    return stem


def tokenize(text: str) -> list[str]:
    """Return normalized word tokens."""
    norm = normalize_text(text)
    if not norm:
        return []
    return [tok for tok in norm.split(" ") if tok]


def char_ngrams(text: str, n: int = 3) -> list[str]:
    """Generate character n-grams over normalized text (with word boundary padding)."""
    norm = normalize_text(text)
    if not norm:
        return []
    padded = f" {norm} "
    if len(padded) < n:
        return [padded]
    return [padded[i : i + n] for i in range(len(padded) - n + 1)]


def _extract_features(text: str) -> list[str]:
    """Combine word tokens, light stems, and character 3-grams for robust matching."""
    words = tokenize(text)
    stems = [light_stem_uz(w) for w in words]
    grams = [f"g:{g}" for g in char_ngrams(text, 3)]
    return words + [f"s:{s}" for s in stems] + grams


class TfidfIndex:
    """Pure-Python TF-IDF cosine similarity index with fuzzy short-query boost."""

    def __init__(self) -> None:
        self._docs: list[tuple[str, str]] = []
        self._doc_norms: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}

    def fit(self, docs: list[tuple[str, str]]) -> None:
        """Build TF-IDF vectors from (label, pattern_text) pairs."""
        self._docs = [(label, normalize_text(text)) for label, text in docs if normalize_text(text)]
        n_docs = len(self._docs)
        if n_docs == 0:
            self._doc_norms = []
            self._idf = {}
            return

        doc_freqs: Counter[str] = Counter()
        term_counts: list[Counter[str]] = []

        for _, norm_text in self._docs:
            feats = _extract_features(norm_text)
            counts = Counter(feats)
            term_counts.append(counts)
            for term in counts:
                doc_freqs[term] += 1

        self._idf = {
            term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for term, df in doc_freqs.items()
        }

        self._doc_norms = []
        for counts in term_counts:
            total = sum(counts.values()) or 1
            vec: dict[str, float] = {}
            norm_sq = 0.0
            for term, count in counts.items():
                weight = (count / total) * self._idf[term]
                vec[term] = weight
                norm_sq += weight * weight
            norm = math.sqrt(norm_sq) or 1.0
            self._doc_norms.append({term: w / norm for term, w in vec.items()})

    def query(self, text: str) -> list[tuple[str, float]]:
        """Score labels against query text, returning sorted (label, best_score) pairs."""
        norm_query = normalize_text(text)
        if not norm_query or not self._docs:
            return []

        feats = _extract_features(norm_query)
        counts = Counter(feats)
        total = sum(counts.values()) or 1
        q_vec: dict[str, float] = {}
        q_norm_sq = 0.0
        for term, count in counts.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            weight = (count / total) * idf
            q_vec[term] = weight
            q_norm_sq += weight * weight

        q_norm = math.sqrt(q_norm_sq) or 1.0
        q_unit = {term: w / q_norm for term, w in q_vec.items()}

        is_short = len(norm_query) <= 32
        best_by_label: dict[str, float] = {}

        for (label, doc_text), d_unit in zip(self._docs, self._doc_norms):
            cosine = 0.0
            for term, qw in q_unit.items():
                dw = d_unit.get(term)
                if dw is not None:
                    cosine += qw * dw

            score = cosine
            if is_short and abs(len(norm_query) - len(doc_text)) <= 12:
                ratio = difflib.SequenceMatcher(None, norm_query, doc_text).ratio()
                if ratio >= 0.72:
                    score = max(score, 0.55 * cosine + 0.45 * ratio)

            prev = best_by_label.get(label, 0.0)
            if score > prev:
                best_by_label[label] = score

        return sorted(best_by_label.items(), key=lambda item: item[1], reverse=True)


def analyze_sentiment(text: str) -> tuple[str, float]:
    """Classify Uzbek text sentiment (Latin/Cyrillic, slang, negation-aware)."""
    norm = normalize_text(text)
    if not norm:
        return "neutral", 0.0

    neg_pos_hits = len(_NEGATED_POSITIVE_RE.findall(norm))
    neg_neg_hits = len(_NEGATED_NEGATIVE_OR_SAD_RE.findall(norm))
    # Remove negated phrases before counting raw positive/sad/negative lexicon hits
    stripped = _NEGATED_NEGATIVE_OR_SAD_RE.sub(" ", norm)
    stripped = _NEGATED_POSITIVE_RE.sub(" ", stripped)

    words = set(tokenize(stripped))
    stems = {light_stem_uz(w) for w in words}
    vocab = words | stems

    scores: dict[str, int] = {}
    for category, lexicon in _SENTIMENT_LEXICON.items():
        hits = 0
        for kw in lexicon:
            if " " in kw:
                if kw in stripped:
                    hits += 1
            elif kw in vocab:
                hits += 1
        scores[category] = hits

    if neg_pos_hits:
        scores["negative"] += neg_pos_hits
    if neg_neg_hits and scores["negative"] == 0 and scores["sad"] == 0 and scores["positive"] == 0:
        return "neutral", 0.3

    # Prioritize explicit emotional signals cleanly
    best_cat = "neutral"
    best_hits = 0
    for cat in ("flirty", "negative", "sad", "positive"):
        if scores[cat] > best_hits:
            best_hits = scores[cat]
            best_cat = cat

    if best_hits == 0:
        return "neutral", 0.0

    confidence = min(1.0, 0.4 + 0.2 * best_hits)
    return best_cat, confidence


_RE_NAME_EXPLICIT = re.compile(
    r"(?:mening\s+ismim|mani\s+ismim|ismim|менинг\s+исмим|мани\s+исмим|исмим)\s+([a-zA-Zа-яА-ЯёЁўқғҳЎҚҒҲo'g'O'G'ʻʼ`\-]{2,20})\b",
    re.IGNORECASE,
)
_RE_NAME_CALL = re.compile(
    r"(?:meni|мани|мени)\s+([a-zA-Zа-яА-ЯёЁўқғҳЎҚҒҲo'g'O'G'ʻʼ`\-]{2,20})\s+(?:deb|деб)\s+(?:chaqir|чақир)",
    re.IGNORECASE,
)
_RE_NAME_MEN_MAN = re.compile(
    r"\b(?:men|man|мен|ман)\s+([a-zA-Zа-яА-ЯёЁўқғҳЎҚҒҲ'ʻʼ`\-]{2,20})(?:man|ман)\b",
    re.IGNORECASE,
)
_RE_AGE = re.compile(
    r"(?:(?:yoshim|ёшим)\s+(\d{1,2})\b|\b(\d{1,2})\s+(?:yoshdaman|ёшдаман)\b)",
    re.IGNORECASE,
)
_RE_FAV_LOVE = re.compile(
    r"\b(?:men|man|мен|ман)\s+([a-zA-Zа-яА-ЯёЁўқғҳЎҚҒҲ0-9'\-\s]{2,30}?)(?:ni|ning|ни|нинг)\s+(?:juda\s+|жуда\s+)?(?:yaxshi\s+ko'raman|яхши\s+кўраман)\b",
    re.IGNORECASE,
)
_RE_FAV_LIKE = re.compile(
    r"\b([a-zA-Zа-яА-ЯёЁўқғҳЎҚҒҲ0-9'\-\s]{2,30}?)\s+(?:menga|manga|менга|манга)\s+(?:juda\s+|жуда\s+)?(?:yoqadi|ёқади)\b",
    re.IGNORECASE,
)


def _clean_candidate_name(raw: str) -> str | None:
    cleaned = normalize_text(raw).strip("'")
    if not cleaned or cleaned in _NAME_STOPLIST:
        return None
    if len(cleaned) < 2 or len(cleaned) > 20 or cleaned.isdigit():
        return None
    return cleaned.capitalize()


def extract_facts(text: str) -> dict[str, str]:
    """Extract user facts (name, age, favorite) from Uzbek text safely."""
    facts: dict[str, str] = {}
    unified = _APOSTROPHE_RE.sub("'", text)

    # 1. Name extraction
    name_val: str | None = None
    for regex in (_RE_NAME_EXPLICIT, _RE_NAME_CALL):
        m = regex.search(unified)
        if m:
            name_val = _clean_candidate_name(m.group(1))
            if name_val:
                break

    if not name_val:
        m = _RE_NAME_MEN_MAN.search(unified)
        if m:
            candidate = _clean_candidate_name(m.group(1))
            if candidate:
                name_val = candidate

    if name_val:
        facts["name"] = name_val

    # 2. Age extraction
    m_age = _RE_AGE.search(unified)
    if m_age:
        age_str = m_age.group(1) or m_age.group(2)
        if age_str:
            age_num = int(age_str)
            if 7 <= age_num <= 99:
                facts["age"] = str(age_num)

    # 3. Favorite topic/thing extraction
    fav_val: str | None = None
    m_fav = _RE_FAV_LOVE.search(unified) or _RE_FAV_LIKE.search(unified)
    if m_fav:
        raw_fav = normalize_text(m_fav.group(1)).strip()
        if raw_fav and raw_fav not in {"seni", "sizni", "o'zimni", "bu", "shu", "u", "o'yin", "сени", "сизни", "ўзимни", "бу", "шу", "у"}:
            fav_val = raw_fav
    if fav_val:
        facts["favorite"] = fav_val

    return facts
