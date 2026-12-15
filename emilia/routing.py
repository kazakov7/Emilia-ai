"""Infer the requested tasks without consulting evaluation metadata."""
from dataclasses import dataclass
import re
import unicodedata

HANGUL = re.compile(r"[가-힣]")
APOSTROPHES = str.maketrans("‘’ʻʼ`´", "''''''")
TRANSLATE = re.compile(r"\b(?:tarjima\w*|o'gir\w*|ugir\w*|tarjma\w*)\b")
CORRECT = re.compile(r"\b(?:tekshir\w*|tuzat\w*|to'g'rila\w*|xatoni|xato\s+bormi)\b")
RESTORE_PARTICLE = re.compile(r"\b(?:yuklama\w*|qo'shimcha\w*|tushib qolgan)\b.+\btikla\w*\b")
EXPLAIN = re.compile(r"\b(?:tushuntir\w*|izoh\w*|nega|sabab\w*|farq\w*|tahlil)\b")
NO_EXPLANATION = re.compile(r"\bizohsiz\b|\bizoh\s+(?:kerak emas|berma\w*)\b")
COMPARISON = re.compile(r"\b(?:qaysi biri|chalkashtir\w*)\b")
GRAMMAR_CONTEXT = re.compile(r"\b(?:gapida(?:gi)?|qoida\w*|grammatik shakl)\b")
GRAMMAR_QUESTION = re.compile(r"\b(?:qanday ishlaydi|qanday yoz\w*|qanday ma'no|ma'nosi nima|ma'nosini|nimani bildiradi)\b")
FOLLOW_UP = re.compile(r"^(?:nega(?:\b|$)|(?:bu|shu) yerda\b|unda\b|nima uchun\b)")
STANDALONE_ENDING = re.compile(r"(?<!\w)-[가-힣ㄱ-ㅎㅏ-ㅣ]+")
KOREAN_TARGET = re.compile(r"\bkoreys(?:cha(?:ga|da|sini)?|\s+tili(?:ga|da))\b")
UZBEK_TARGET = re.compile(r"\bo'zbek(?:cha(?:ga|da|sini)?|\s+tili(?:ga|da))\b")
RENDER = re.compile(
    rf"(?P<language>{KOREAN_TARGET.pattern}|{UZBEK_TARGET.pattern})"
    r"(?:\s+(?:ham|tabiiy|qisqa|muloyim|xabar|jumla))*\s+(?:ayt(?:ing)?|yoz(?:ing)?|ifodala(?:ng)?)\b"
)
EXPLANATION_OBJECT = re.compile(r"\b(?:sababini|izohini|farqini|qoidasini)(?:\s+\w+){0,2}\s+$")
ENDING_QUESTION = re.compile(r"\b(?:qanday|qayerdan|ohang\w*|sezdir\w*|solishtir\w*|bilib bo'ladimi)\b")


@dataclass(frozen=True)
class Request:
    question: str
    tasks: tuple[str, ...]
    direction: str | None
    context: str | None
    clarification: str | None


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).translate(APOSTROPHES).casefold().split())


def route(question, history=None):
    question = question.strip()
    text = normalize(question)
    if not text:
        return Request(question, (), None, None, "Qaysi gap yoki qoidani ko‘rib chiqamiz?")
    korean_target = KOREAN_TARGET.search(text)
    uzbek_target = UZBEK_TARGET.search(text)
    render_request = next((match for match in RENDER.finditer(text)
                           if not EXPLANATION_OBJECT.search(text[:match.start()])), None)
    has_translation_target = bool(render_request or (TRANSLATE.search(text) and (korean_target or uzbek_target)))
    context = None
    if (FOLLOW_UP.search(text) and not has_translation_target
            and not HANGUL.search(STANDALONE_ENDING.sub("", question))):
        for message in reversed(history or ()):
            content = message.get("content")
            if message.get("role") == "user" and isinstance(content, str) and HANGUL.search(content):
                context = content
                break
        if not context:
            return Request(question, (), None, None, "Qaysi koreyscha gapni nazarda tutyapsiz?")
    tasks = []
    if CORRECT.search(text) or RESTORE_PARTICLE.search(text):
        tasks.append("correct")
    direction = None
    language_request = (korean_target or uzbek_target) and (
        "tarjima" in text or bool(uzbek_target and HANGUL.search(question) and "ma'nosini yoz" in text)
    )
    if TRANSLATE.search(text) or language_request or render_request:
        tasks.append("translate")
        if render_request:
            direction = "uz-ko" if render_request["language"].startswith("koreys") else "ko-uz"
        elif korean_target and uzbek_target:
            ending = re.search(r"\b(koreyscha(?:ga|da)|o'zbekchaga|koreys tili(?:ga|da)|o'zbek tiliga)\b", text)
            if ending:
                direction = "uz-ko" if ending[1].startswith("koreys") else "ko-uz"
        elif korean_target:
            direction = "uz-ko"
        elif uzbek_target or HANGUL.search(question):
            direction = "ko-uz"
    explanation = NO_EXPLANATION.sub("", text)
    if (EXPLAIN.search(explanation) or context or (HANGUL.search(question) and COMPARISON.search(text))
            or (STANDALONE_ENDING.search(question) and ENDING_QUESTION.search(text))
            or (GRAMMAR_CONTEXT.search(text) and GRAMMAR_QUESTION.search(text))):
        tasks.append("explain")
    if not tasks:
        tasks.append("vocabulary" if re.search(r"\b(?:ma'no\w*|lug'at|nimani anglatadi)\b", text)
                     else "conversation")
    clarification = None
    if "translate" in tasks and direction is None:
        clarification = "Qaysi tilga tarjima qilay?"
    return Request(question, tuple(tasks), direction, context, clarification)
