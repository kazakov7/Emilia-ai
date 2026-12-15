"""Small, deterministic index for source-verified grammar entries."""
import re

from .morphology import grammar_cues
from .routing import Request, normalize

TRUSTED_REVIEW = {"source_verified", "human_verified"}
HANGUL_CLUSTER = re.compile(r"[가-힣]+")


def _score(form, query):
    term = normalize(form).strip("-").strip()
    if not term:
        return 0
    explicit = re.search(r"(?<!\w)(?:-\s*)?" + re.escape(term) + r"(?!\w)", query)
    if not form.startswith("-"):
        # A bare numeral such as 이 must not compete with the particle -이.
        return 100 + len(term) if re.search(
            r"(?<![\w-])" + re.escape(term) + r"(?!\w)", query
        ) and len(term) > 1 else 0
    letters = HANGUL_CLUSTER.findall(term)
    if explicit and (len(term) > 1 or query[explicit.start()] == "-"):
        return 100 + len(term)
    if len(term.split()) > 1 and re.fullmatch(r"[가-힣]+(?: [가-힣]+)+", term):
        if re.search(r"[가-힣]" + re.escape(term) + r"(?![가-힣])", query):
            return 50 + len(term)
    # Suffix fragments can attach to a stem. Bare one-syllable particles are
    # only indexed when explicitly shown with a hyphen.
    if len(letters) == 1 and len(term) >= 2 and term == letters[0]:
        if any(word.endswith(term) for word in HANGUL_CLUSTER.findall(query)):
            return 30 + len(term)
    return 0


class GrammarIndex:
    def __init__(self, cards):
        self.cards = {}
        for card in cards:
            source = card.get("source")
            if (card.get("review") not in TRUSTED_REVIEW or not isinstance(source, dict)
                    or source.get("entry_verified") is not True):
                continue
            identifier = card["id"]
            if identifier in self.cards:
                raise ValueError(f"Repeated grammar ID: {identifier}")
            self.cards[identifier] = card

    def search(self, request: Request, lesson_id=None):
        if lesson_id is not None:
            return [self.cards[lesson_id]] if lesson_id in self.cards else []
        if not {"explain", "correct", "vocabulary"}.intersection(request.tasks):
            return []
        query = normalize(request.question + (" " + request.context if request.context else ""))
        cues = {}
        if "correct" in request.tasks:
            cues = grammar_cues(query)
        elif "explain" in request.tasks and any(
            marker in query for marker in ("던", "러 ", "후", "도 되", "야 ", " 있")
        ):
            cues = {key: value for key, value in grammar_cues(query).items()
                    if key in {"purpose", "retrospective_modifier", "after_completed", "permission",
                               "obligation", "result_state"}}
        matches = []
        for key, card in self.cards.items():
            points = max((_score(form, query) for form in card["forms"]), default=0)
            points = max(points, cues.get(key, 0))
            if points:
                matches.append((-points, key))
        return [self.cards[key] for _, key in sorted(matches)[:3]]
