"""Stage 5: Retrieve — Query persisted ChromaDB (vector search with local model, or smart BM25+intent retrieval without model)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .stage3_embedder import Embedder
from .stage4_indexer import ChromaIndexer


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    similarity: float
    metadata: dict[str, Any]


COLLEGE_HINTS: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("طب الأسنان", "طب اسنان", "الفم والأسنان", "الفم والاسنان", "الأسنان", "الاسنان", "أسنان", "اسنان", "dental", "oral"), ("oral and dental", "الفم والأسنان", "الفم والاسنان")),
    (("العلاج الطبيعي", "علاج طبيعي", "physical therapy"), ("physical therapy", "العلاج الطبيعي")),
    (("الطب البيطري", "طب بيطري", "بيطري", "veterinary"), ("veterinary medicine", "الطب البيطري")),
    (("كلية الطب", "الطب البشري", "طب بشري", "الطب", "طب", "medicine"), ("faculty of medicine", "كلية الطب")),
    (("الصيدلة", "صيدلة", "pharmacy"), ("pharmacy", "الصيدلة")),
    (("المعهد الفني للتمريض", "فني تمريض", "technical institute of nursing"), ("technical institute of nursing", "المعهد الفني للتمريض")),
    (("المعهد الفني الصحي", "فني صحي", "معهد صحي", "technical health"), ("technical health institute", "المعهد الفني الصحي")),
    (("التمريض", "تمريض", "nursing"), ("faculty of nursing", "technical institute of nursing", "كلية التمريض", "المعهد الفني للتمريض")),
    (("الحاسبات", "حاسبات", "الذكاء الاصطناعي", "ذكاء اصطناعي", "معلومات", "computers", "artificial intelligence"), ("computers and artificial intelligence", "computers and information", "الحاسبات والذكاء الاصطناعي", "الحاسبات والمعلومات")),
    (("الهندسة", "هندسة", "engineering"), ("engineering", "الهندسة")),
    (("الألسن", "الالسن", "ألسن", "السن", "ترجمة", "al-alsun", "alsun", "french", "english language"), ("al-alsun", "الألسن")),
    (("العلوم الإدارية", "العلوم الادارية", "إدارية ومالية", "ادارية ومالية", "administrative", "financial"), ("administrative and financial", "العلوم الإدارية والمالية")),
    (("التجارة", "تجارة", "commerce"), ("commerce", "التجارة")),
    (("الحقوق", "حقوق", "قانون", "law"), ("faculty of law", "كلية الحقوق")),
    (("الآثار", "الاثار", "آثار", "اثار", "archaeology"), ("archaeology", "الآثار")),
    (("الآداب", "الاداب", "آداب", "اداب", "arts"), ("faculty of arts", "كلية الآداب")),
    (("الإعلام", "الاعلام", "إعلام", "اعلام", "تكنولوجيا الاتصال", "mass communication"), ("mass communication", "الإعلام وتكنولوجيا الاتصال")),
    (("التربية الرياضية", "تربية رياضية", "physical education"), ("physical education", "التربية الرياضية")),
    (("التربية النوعية", "تربية نوعية", "specific education"), ("specific education", "التربية النوعية")),
    (("التربية", "تربية", "education"), ("faculty of education", "كلية التربية")),
    (("الزراعة", "زراعة", "agriculture"), ("agriculture", "الزراعة")),
    (("العلوم", "علوم", "science"), ("faculty of science", "كلية العلوم")),
    (("ادرس في مصر", "study in egypt", "منحة", "منح", "تحويل من الخارج", "دراسات عليا", "postgraduate", "scholarship", "transfer from abroad"), ("study in egypt", "ادرس في مصر")),
]

DOMAIN_HINTS: tuple[str, ...] = (
    "جنوب الوادي", "قنا", "الأهلية", "الاهلية", "الأهليه", "الاهليه", "الحكومية", "الحكوميه",
    "تقديم", "أقدم", "اقدم", "تسجيل", "أسجل", "اسجل", "قبول", "شروط", "متطلبات", "أوراق", "اوراق",
    "مستندات", "مصاريف", "رسوم", "تنسيق", "تنسق", "كشف طبي", "مقابلة", "اختبار قدرات", "قدرات",
    "ثانوية عامة", "أزهر", "معادلة", "وافد", "وافدين", "أجنبي", "اجنبي", "أجانب", "اجانب", "مصري", "مصريين",
    "كلية", "معهد", "بكالوريوس", "ماجستير", "دكتوراه", "دبلومة", "دبلوم", "دراسات عليا", "منحة", "تحويل", "ادرس في مصر",
    "مقاصة", "تجسير", "انتساب", "امتياز", "جند",
    "svu", "svnu", "south valley", "tansik", "wafedeen", "study in egypt", "apply", "admission",
    "requirements", "documents", "tuition", "fee", "fees", "faculty", "institute", "college",
    "international", "regular", "national", "public", "postgraduate", "undergraduate", "scholarship",
)

STOPWORDS = {
    "في", "من", "على", "الى", "إلى", "عن", "مع", "ما", "هي", "هو", "هم", "كيف", "ازاي", "هل", "كم",
    "و", "او", "أو", "ان", "أن", "إن", "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "اللى", "اللي",
    "انا", "أنا", "لو", "عايز", "عايزة", "اريد", "أريد", "ممكن", "ايه", "إيه", "عشان", "ل", "ب", "ك",
    "the", "a", "an", "is", "are", "was", "were", "do", "does", "how", "what", "when", "where", "who",
    "to", "in", "on", "at", "for", "of", "as", "and", "or", "with", "i", "my", "can", "you",
}

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
WORD_RE = re.compile(r"[\u0600-\u06FFa-z0-9]{2,}")

UNIV_FILTER_MAP = {
    "National": ["National", "أهلية"],
    "Public": ["Public", "حكومية"],
    "Public / National": ["Public / National", "حكومية / أهلية"],
}

STUDENT_FILTER_MAP = {
    "International": ["International", "وافد / أجنبي"],
    "Regular": ["Regular", "مصري / انتظام"],
}


def _normalize_arabic(text: str) -> str:
    text = TASHKEEL_RE.sub("", text.lower())
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ة", "ه").replace("ى", "ي")
    return text


def _stem_token(tok: str) -> str:
    if ARABIC_CHAR_RE.search(tok):
        for prefix in ("وال", "بال", "كال", "فال", "لل", "ال"):
            if tok.startswith(prefix) and len(tok) - len(prefix) >= 3:
                tok = tok[len(prefix):]
                break
        if len(tok) >= 5 and tok[0] in ("و", "ب", "ل", "ك", "ف"):
            # Strip single-letter clitic only if remainder looks meaningful
            if tok[:2] not in ("كل", "ال"):
                pass
    return tok


def _tokenize(text: str) -> list[str]:
    norm = _normalize_arabic(text)
    tokens: list[str] = []
    for raw in WORD_RE.findall(norm):
        if raw in STOPWORDS:
            continue
        stemmed = _stem_token(raw)
        if stemmed not in STOPWORDS and len(stemmed) >= 2:
            tokens.append(stemmed)
    return tokens


def _build_where_filter(
    university_type: str | None = None,
    student_type: str | None = None,
) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = []
    if university_type:
        mapped = UNIV_FILTER_MAP.get(university_type, [university_type])
        clauses.append({"university_type": {"$in": mapped}})
    if student_type:
        mapped = STUDENT_FILTER_MAP.get(student_type, [student_type])
        clauses.append({"student_type": {"$in": mapped}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _intent_flags(query: str) -> tuple[bool, bool, bool, bool]:
    q = _normalize_arabic(query)
    wants_national = any(k in q for k in ("الاهليه", "اهليه", "الاهلي", "اهلي", "svnu", "national"))
    wants_public = any(k in q for k in ("الحكوميه", "حكوميه", "حكومي", "عامه", "public")) or (
        "svu" in q and "svnu" not in q
    )
    wants_intl = any(
        k in q
        for k in (
            "وافد", "وافدين", "الوافدين", "الوافد", "اجنبي", "اجانب", "الاجانب",
            "غير مصري", "international", "foreign", "study in egypt", "ادرس في مصر",
        )
    )
    wants_regular = any(
        k in q
        for k in (
            "مصري", "المصري", "المصريين", "من البلد", "محلي", "عادي", "انتظام",
            "تنسيق", "تنسق", "tansik", "regular", "egyptian",
        )
    )
    return wants_national, wants_public, wants_intl, wants_regular


def _is_national_meta(univ_type: str) -> bool:
    u = _normalize_arabic(univ_type)
    return u == "national" or u == "اهليه"


def _is_public_meta(univ_type: str) -> bool:
    u = _normalize_arabic(univ_type)
    return u == "public" or u == "حكوميه"


def _is_intl_meta(student_type: str) -> bool:
    s = _normalize_arabic(student_type)
    return "international" in s or "وافد" in s or "اجنبي" in s


def _is_regular_meta(student_type: str) -> bool:
    s = _normalize_arabic(student_type)
    return "regular" in s or "مصري" in s or "انتظام" in s


def _compute_rerank_boost(query: str, meta: dict[str, Any], prefer_lang: str | None = None) -> float:
    """Compute deterministic boost when query explicitly names university/student/college/language."""
    q_norm = _normalize_arabic(query)
    boost = 0.0

    univ_type = str(meta.get("university_type", ""))
    student_type = str(meta.get("student_type", ""))
    college = _normalize_arabic(str(meta.get("college", "")))
    doc_lang = str(meta.get("language", ""))
    wants_national, wants_public, wants_intl, wants_regular = _intent_flags(query)

    if wants_national and not wants_public:
        if _is_national_meta(univ_type):
            boost += 0.14
        elif "national" in univ_type.lower() or "اهليه" in _normalize_arabic(univ_type):
            boost += 0.08
    elif wants_public and not wants_national:
        if _is_public_meta(univ_type):
            boost += 0.14
        elif "public" in univ_type.lower() or "حكوميه" in _normalize_arabic(univ_type):
            boost += 0.08

    if wants_intl and not wants_regular:
        if _is_intl_meta(student_type):
            boost += 0.12
    elif wants_regular and not wants_intl:
        if _is_regular_meta(student_type):
            boost += 0.12

    for query_terms, college_targets in COLLEGE_HINTS:
        if any(_normalize_arabic(term) in q_norm for term in query_terms):
            if any(_normalize_arabic(target) in college for target in college_targets):
                boost += 0.18
            break

    if prefer_lang and doc_lang == prefer_lang:
        boost += 0.04

    return boost


FACET_LABELS: dict[str, dict[str, str]] = {
    "National": {"ar": "الجامعة الأهلية", "en": "National university"},
    "Public": {"ar": "الجامعة الحكومية", "en": "Public university"},
    "International": {"ar": "الطلاب الوافدين", "en": "International students"},
    "Regular": {"ar": "الطلاب المصريين / الانتظام", "en": "Regular students"},
}


@dataclass(frozen=True)
class QueryIntent:
    """Facets explicitly requested by the user's question."""

    college_targets: tuple[str, ...] = ()
    university: str | None = None
    student: str | None = None

    @property
    def requested_facets(self) -> tuple[str, ...]:
        return tuple(facet for facet in (self.university, self.student) if facet)


def _college_targets(query: str) -> tuple[str, ...]:
    q_norm = _normalize_arabic(query)
    for query_terms, college_targets in COLLEGE_HINTS:
        if any(_normalize_arabic(term) in q_norm for term in query_terms):
            return tuple(college_targets)
    return ()


def _university_facet(value: str | None) -> str | None:
    if not value:
        return None
    normalized = _normalize_arabic(value)
    if "national" in normalized or "اهلي" in normalized:
        return "National"
    if "public" in normalized or "حكوم" in normalized:
        return "Public"
    return None


def _student_facet(value: str | None) -> str | None:
    if not value:
        return None
    normalized = _normalize_arabic(value)
    if "international" in normalized or "وافد" in normalized or "اجنبي" in normalized:
        return "International"
    if "regular" in normalized or "مصري" in normalized or "انتظام" in normalized:
        return "Regular"
    return None


def parse_query_intent(
    query: str,
    university_type: str | None = None,
    student_type: str | None = None,
) -> QueryIntent:
    """Extract college + university/student facets from a natural-language query."""
    wants_national, wants_public, wants_intl, wants_regular = _intent_flags(query)

    university = _university_facet(university_type)
    if university is None:
        if wants_national and not wants_public:
            university = "National"
        elif wants_public and not wants_national:
            university = "Public"

    student = _student_facet(student_type)
    if student is None:
        if wants_intl and not wants_regular:
            student = "International"
        elif wants_regular and not wants_intl:
            student = "Regular"

    return QueryIntent(
        college_targets=_college_targets(query),
        university=university,
        student=student,
    )


def _matches_college_metadata(metadata: dict[str, Any], targets: tuple[str, ...]) -> bool:
    college = _normalize_arabic(str(metadata.get("college", "")))
    return any(_normalize_arabic(target) in college for target in targets)


def _matches_college(chunk: RetrievedChunk, targets: tuple[str, ...]) -> bool:
    return _matches_college_metadata(chunk.metadata or {}, targets)


def _matches_facet(metadata: dict[str, Any], facet: str) -> bool:
    if facet == "National":
        return _is_national_meta(str(metadata.get("university_type", "")))
    if facet == "Public":
        return _is_public_meta(str(metadata.get("university_type", "")))
    if facet == "International":
        return _is_intl_meta(str(metadata.get("student_type", "")))
    if facet == "Regular":
        return _is_regular_meta(str(metadata.get("student_type", "")))
    return False


def _matches_any_facet(metadata: dict[str, Any], intent: QueryIntent) -> bool:
    return any(_matches_facet(metadata, facet) for facet in intent.requested_facets)


def _matches_all_facets(chunk: RetrievedChunk, intent: QueryIntent) -> bool:
    return all(_matches_facet(chunk.metadata or {}, facet) for facet in intent.requested_facets)


def missing_facets(chunks: list[RetrievedChunk], intent: QueryIntent) -> list[str]:
    """Requested facets (e.g. International) that have no chunk in the results."""
    return [
        facet
        for facet in intent.requested_facets
        if not any(_matches_facet(chunk.metadata or {}, facet) for chunk in chunks)
    ]


def facet_label(facet: str, lang: str) -> str:
    labels = FACET_LABELS.get(facet, {})
    return labels.get(lang) or labels.get("en") or facet


def canonical_facet_group(metadata: dict[str, Any]) -> tuple[str, str]:
    """Collapse English/Arabic metadata variants into one canonical facet group."""
    university = str(metadata.get("university_type", ""))
    student = str(metadata.get("student_type", ""))
    if _is_national_meta(university):
        university_key = "National"
    elif _is_public_meta(university):
        university_key = "Public"
    else:
        university_key = _normalize_arabic(university)

    if _is_intl_meta(student):
        student_key = "International"
    elif _is_regular_meta(student):
        student_key = "Regular"
    else:
        student_key = _normalize_arabic(student)
    return university_key, student_key


def _diversify_by_facet(chunks: list[RetrievedChunk], limit: int) -> list[RetrievedChunk]:
    """Round-robin across (university, student) groups so a broad college query
    shows public, national, regular and international results together."""
    groups: dict[tuple[str, str], list[RetrievedChunk]] = {}
    order: list[tuple[str, str]] = []
    for chunk in chunks:
        metadata = chunk.metadata or {}
        key = canonical_facet_group(metadata)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(chunk)

    order.sort(key=lambda key: groups[key][0].similarity, reverse=True)
    result: list[RetrievedChunk] = []
    while len(result) < limit and any(groups[key] for key in order):
        for key in order:
            if groups[key]:
                result.append(groups[key].pop(0))
                if len(result) >= limit:
                    break
    return result


def canonical_college_key(college: str) -> str:
    """Stable key for a college name across Arabic/English metadata variants."""
    college_norm = _normalize_arabic(college)
    if not college_norm:
        return ""
    for _, targets in COLLEGE_HINTS:
        if any(_normalize_arabic(target) in college_norm for target in targets):
            return _normalize_arabic(targets[0])
    return college_norm


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _dedupe_chunks(chunks: list[RetrievedChunk], threshold: float = 0.82) -> list[RetrievedChunk]:
    """Drop near-identical chunks (overlapping windows from the same source)."""
    kept: list[RetrievedChunk] = []
    kept_tokens: list[set[str]] = []
    kept_prefix: list[str] = []

    for chunk in chunks:
        tokens = set(_tokenize(chunk.text))
        prefix = _normalize_arabic(chunk.text)[:180]
        duplicate = False
        for other_tokens, other_prefix in zip(kept_tokens, kept_prefix):
            if _jaccard(tokens, other_tokens) >= threshold:
                duplicate = True
                break
            if (
                prefix
                and other_prefix
                and (prefix in other_prefix or other_prefix in prefix)
                and abs(len(prefix) - len(other_prefix)) < 120
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(chunk)
            kept_tokens.append(tokens)
            kept_prefix.append(prefix)
    return kept


class Retriever:
    """Retrieves top-k matching chunks from ChromaDB (vector search or smart BM25+intent fallback)."""

    def __init__(
        self,
        embedder: Embedder,
        indexer: ChromaIndexer,
        default_top_k: int = 6,
        min_similarity: float = 0.69,
    ) -> None:
        self.embedder = embedder
        self.indexer = indexer
        self.default_top_k = default_top_k
        self.min_similarity = min_similarity

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        university_type: str | None = None,
        student_type: str | None = None,
    ) -> list[RetrievedChunk]:
        collection = self.indexer.get_collection()
        total = collection.count()
        if total == 0:
            return []

        final_k = min(top_k or self.default_top_k, total)
        threshold = self.min_similarity if min_similarity is None else min_similarity
        where_filter = _build_where_filter(university_type, student_type)
        query_lang = "ar" if ARABIC_CHAR_RE.search(query or "") else "en"
        intent = parse_query_intent(query, university_type, student_type)

        if self.embedder.available:
            candidates = self._retrieve_vector(
                collection=collection,
                total=total,
                query=query,
                query_lang=query_lang,
                final_k=final_k,
                threshold=threshold,
                where_filter=where_filter,
                intent=intent,
            )
        else:
            candidates = self._retrieve_bm25_from_chromadb(
                collection=collection,
                query=query,
                query_lang=query_lang,
                final_k=final_k,
                threshold=threshold,
                where_filter=where_filter,
                intent=intent,
            )

        return self._select_smart(candidates, intent, final_k)

    @staticmethod
    def _select_smart(
        candidates: list[RetrievedChunk],
        intent: QueryIntent,
        final_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        pool = candidates
        college_matched = False
        if intent.college_targets:
            college_pool = [c for c in pool if _matches_college(c, intent.college_targets)]
            if not college_pool:
                return []
            pool = college_pool
            college_matched = True

        facet_pool = [c for c in pool if _matches_all_facets(c, intent)]
        if facet_pool:
            pool = facet_pool
        # If a requested facet has no match, keep the college-related pool as
        # fallback; the caller reports which facet is missing.

        pool = _dedupe_chunks(pool)

        if not intent.requested_facets and college_matched:
            return _diversify_by_facet(pool, final_k)
        return pool[:final_k]

    def _retrieve_vector(
        self,
        collection: Any,
        total: int,
        query: str,
        query_lang: str,
        final_k: int,
        threshold: float,
        where_filter: dict[str, Any] | None,
        intent: QueryIntent,
    ) -> list[RetrievedChunk]:
        candidate_k = min(max(final_k * 10, 60), total)
        query_vec = self.embedder.embed_query(query)

        result = collection.query(
            query_embeddings=[query_vec],
            n_results=candidate_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        scored: list[tuple[float, RetrievedChunk]] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            similarity = round(1.0 - float(dist), 4)
            meta_dict = meta or {}
            if (
                similarity >= threshold
                or _matches_any_facet(meta_dict, intent)
                or _matches_college_metadata(meta_dict, intent.college_targets)
            ):
                rerank_score = similarity + _compute_rerank_boost(query, meta_dict, prefer_lang=query_lang)
                scored.append(
                    (
                        rerank_score,
                        RetrievedChunk(
                            chunk_id=cid,
                            text=doc,
                            similarity=similarity,
                            metadata=meta_dict,
                        ),
                    )
                )

        scored.sort(key=lambda pair: (pair[0], pair[1].similarity), reverse=True)
        return [item[1] for item in scored]

    def _retrieve_bm25_from_chromadb(
        self,
        collection: Any,
        query: str,
        query_lang: str,
        final_k: int,
        threshold: float,
        where_filter: dict[str, Any] | None,
        intent: QueryIntent,
    ) -> list[RetrievedChunk]:
        """Smart bilingual BM25 + intent retrieval directly over persisted ChromaDB chunks."""
        data = collection.get(where=where_filter, include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        if not docs:
            return []

        q_norm = _normalize_arabic(query)
        q_tokens = _tokenize(query)
        doc_tokens_list = [_tokenize(d) for d in docs]
        n_docs = len(docs)
        avg_dl = sum(len(dt) for dt in doc_tokens_list) / max(n_docs, 1)

        # Document frequency for query tokens across persisted ChromaDB chunks
        df: Counter[str] = Counter()
        for dt in doc_tokens_list:
            dt_set = set(dt)
            for qt in set(q_tokens):
                if qt in dt_set:
                    df[qt] += 1

        k1 = 1.5
        b = 0.75
        raw_bm25: list[float] = []
        max_bm25 = 0.0
        for dt in doc_tokens_list:
            tf = Counter(dt)
            dl = len(dt)
            score_val = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                denom = freq + k1 * (1.0 - b + b * dl / max(avg_dl, 1.0))
                score_val += idf * (freq * (k1 + 1.0)) / max(denom, 1e-6)
            raw_bm25.append(score_val)
            if score_val > max_bm25:
                max_bm25 = score_val

        wants_national, wants_public, wants_intl, wants_regular = _intent_flags(query)
        has_domain_hint = any(_normalize_arabic(h) in q_norm for h in DOMAIN_HINTS)
        has_college_hint = any(
            any(_normalize_arabic(term) in q_norm for term in terms)
            for terms, _ in COLLEGE_HINTS
        )

        # Require either explicit domain/college signal or meaningful BM25 term hits
        if not has_domain_hint and not has_college_hint and max_bm25 < 2.0:
            return []

        scored: list[RetrievedChunk] = []
        for cid, doc, meta, bm25 in zip(ids, docs, metas, raw_bm25):
            meta_dict = meta or {}
            college = _normalize_arabic(str(meta_dict.get("college", "")))
            univ_type = str(meta_dict.get("university_type", ""))
            student_type = str(meta_dict.get("student_type", ""))
            doc_lang = str(meta_dict.get("language", ""))

            college_match = False
            for query_terms, college_targets in COLLEGE_HINTS:
                if any(_normalize_arabic(term) in q_norm for term in query_terms):
                    if any(_normalize_arabic(target) in college for target in college_targets):
                        college_match = True
                    break

            bm25_norm = (bm25 / max_bm25) if max_bm25 > 0 else 0.0

            # Base domain score + normalized BM25 + bilingual intent alignment
            sim = 0.54 + (0.20 * bm25_norm)
            if college_match:
                sim += 0.14
            if doc_lang == query_lang:
                sim += 0.04

            if wants_national and not wants_public:
                sim += 0.06 if _is_national_meta(univ_type) else (0.03 if "national" in univ_type.lower() or "اهليه" in _normalize_arabic(univ_type) else -0.05)
            elif wants_public and not wants_national:
                sim += 0.06 if _is_public_meta(univ_type) else (0.03 if "public" in univ_type.lower() or "حكوميه" in _normalize_arabic(univ_type) else -0.05)

            if wants_intl and not wants_regular:
                sim += 0.05 if _is_intl_meta(student_type) else -0.05
            elif wants_regular and not wants_intl:
                sim += 0.05 if _is_regular_meta(student_type) else -0.05

            if any(k in q_norm for k in ("جنوب الوادي", "svu", "svnu", "south valley", "ادرس في مصر", "study in egypt")):
                sim += 0.04

            # Gate out chunks that have neither BM25 overlap nor domain hint
            if bm25 == 0.0 and not college_match and not has_domain_hint and not _matches_any_facet(meta_dict, intent):
                continue

            sim = round(min(max(sim, 0.0), 0.9999), 4)
            if (
                sim >= threshold
                or _matches_any_facet(meta_dict, intent)
                or _matches_college_metadata(meta_dict, intent.college_targets)
            ):
                scored.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        text=doc,
                        similarity=sim,
                        metadata=meta_dict,
                    )
                )

        scored.sort(key=lambda c: c.similarity, reverse=True)
        return scored
