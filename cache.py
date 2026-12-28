"""TF-IDF semantic cache for LLM answers.

A cached answer is only returned when the incoming question is similar
enough to a cached question *and* agrees with it on negation. The second
check matters because TF-IDF similarity is blind to it: "not" is an
English stop word, and a negation word that never appeared in a cached
question is not even in the fitted vocabulary. Without the guard,
"How should I NOT prepare DSA for placements?" matched the cached
"How should I prepare DSA for placements?" with similarity 1.0 and
returned exactly the answer the user was asking to avoid.
"""

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Negation words must stay in the vocabulary so that two negated questions
# can match each other; sklearn's default English list removes them.
_NEGATION_WORDS = {"not", "no", "nor", "never", "without", "cannot", "cant"}
_STOP_WORDS = sorted(ENGLISH_STOP_WORDS - _NEGATION_WORDS)

# Matches negation words and contractions ("don't", "isn't", "won't", ...).
_NEGATION_RE = re.compile(
    r"(?:\b(?:not|no|nor|never|without|cannot)\b|n't\b)", re.IGNORECASE
)
_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def has_negation(text):
    """Return True if the text contains a negation word or contraction."""
    return bool(_NEGATION_RE.search(text))


def _content_tokens(text):
    """Tokens TF-IDF would keep: word tokens minus the stop-word list."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP_WORDS]


class SemanticCache:
    """Cache of question/answer pairs matched by TF-IDF cosine similarity."""

    def __init__(self, threshold=0.45):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                f"threshold must be between 0 and 1, got {threshold!r}"
            )
        self.threshold = threshold
        self.questions = []
        self.answers = []
        self.vectorizer = None
        self.matrix = None

    def add(self, question, answer):
        """Add a Q&A pair, or update the answer if the question exists.

        Raises ValueError for empty input or a question with no content
        words (e.g. only stop words). A rejected add leaves the cache
        unchanged instead of half-updated.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("answer must be a non-empty string")
        if not _content_tokens(question):
            raise ValueError(
                "question has no content words after removing stop words: "
                f"{question!r}"
            )

        normalised = " ".join(question.lower().split())
        questions = list(self.questions)
        answers = list(self.answers)
        for i, existing in enumerate(questions):
            if " ".join(existing.lower().split()) == normalised:
                answers[i] = answer
                break
        else:
            questions.append(question)
            answers.append(answer)

        # Fit before committing so a failure cannot corrupt the cache.
        vectorizer = TfidfVectorizer(stop_words=_STOP_WORDS)
        matrix = vectorizer.fit_transform(questions)
        self.questions, self.answers = questions, answers
        self.vectorizer, self.matrix = vectorizer, matrix

    def get(self, question):
        """Return a hit dict, a miss dict, or None if the cache is empty.

        A miss caused by negation disagreement includes
        ``reason: "negation_mismatch"`` so callers can tell "similar but
        opposite meaning" apart from "not similar enough".
        """
        if not self.questions:
            return None
        if not isinstance(question, str) or not _content_tokens(question):
            return {"hit": False, "best_similarity": 0.0}

        query_vector = self.vectorizer.transform([question])
        scores = cosine_similarity(query_vector, self.matrix)[0]
        # Rank every candidate, not just the argmax. The single closest
        # question can disagree on negation while another cached question
        # above the threshold agrees (e.g. both "How should I prepare DSA
        # for placements?" and "How should I not prepare DSA?" are cached,
        # and a negated query ties with the positive one). Checking only
        # the argmax turned that into a false miss; the guard should skip
        # disagreeing candidates, not veto the whole lookup.
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        best = ranked[0]
        best_score = round(float(scores[best]), 4)

        if scores[best] < self.threshold:
            return {"hit": False, "best_similarity": best_score}
        query_negated = has_negation(question)
        for i in ranked:
            if scores[i] < self.threshold:
                break
            if has_negation(self.questions[i]) == query_negated:
                return {
                    "hit": True,
                    "matched_question": self.questions[i],
                    "answer": self.answers[i],
                    "similarity": round(float(scores[i]), 4),
                }
        # Similar questions exist, but every one above the threshold
        # disagrees on negation.
        return {
            "hit": False,
            "best_similarity": best_score,
            "matched_question": self.questions[best],
            "reason": "negation_mismatch",
        }
