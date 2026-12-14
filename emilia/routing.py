"""Infer the requested tasks without consulting evaluation metadata."""
from dataclasses import dataclass
import re
import unicodedata

HANGUL = re.compile(r"[가-힣]")
APOSTROPHES = str.maketrans("‘’ʻʼ`´", "''''''")
TRANSLATE = re.compile(r"\b(?:tarjima\w*|o'gir\w*|ugir\w*|tarjma\w*)\b")
CORRECT = re.compile(r"\b(?:tekshir\w*|tuzat\w*|to'g'rila\w*|xatoni)\b")
EXPLAIN = re.compile(r"\b(?:tushuntir\w*|izohla\w*|nega|sabab\w*|farqi|tahlil)\b")
GRAMMAR_CONTEXT = re.compile(r"\b(?:gapida(?:gi)?|qoida\w*|grammatik shakl)\b")
GRAMMAR_QUESTION = re.compile(r"\b(?:qanday ishlaydi|qanday ma'no|ma'nosi nima|nimani bildiradi)\b")
FOLLOW_UP = re.compile(r"^(?:nega(?:\b|$)|(?:bu|shu) yerda\b|unda\b|nima uchun\b)")
KOREAN_TARGET = re.compile(r"\bkoreys(?:cha(?:ga|sini)?|\s+tiliga)\b")
UZBEK_TARGET = re.compile(r"\bo'zbek(?:cha(?:ga|sini)?|\s+tiliga)\b")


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
    context = None
    if FOLLOW_UP.search(text) and not HANGUL.search(question):
        for message in reversed(history or ()):
            content = message.get("content")
            if message.get("role") == "user" and isinstance(content, str) and HANGUL.search(content):
                context = content
                break
        if not context:
            return Request(question, (), None, None, "Qaysi koreyscha gapni nazarda tutyapsiz?")
    tasks = []
    if CORRECT.search(text):
        tasks.append("correct")
    direction = None
    korean_target = KOREAN_TARGET.search(text)
    uzbek_target = UZBEK_TARGET.search(text)
    if TRANSLATE.search(text) or ((korean_target or uzbek_target) and "tarjima" in text):
        tasks.append("translate")
        if korean_target and uzbek_target:
            ending = re.search(r"\b(koreyschaga|o'zbekchaga|koreys tiliga|o'zbek tiliga)\b", text)
            if ending:
                direction = "uz-ko" if ending[1].startswith("koreys") else "ko-uz"
        elif korean_target:
            direction = "uz-ko"
        elif uzbek_target or HANGUL.search(question):
            direction = "ko-uz"
    if EXPLAIN.search(text) or context or (GRAMMAR_CONTEXT.search(text) and GRAMMAR_QUESTION.search(text)):
        tasks.append("explain")
    if not tasks:
        tasks.append("vocabulary" if re.search(r"\b(?:ma'no\w*|lug'at|nimani anglatadi)\b", text)
                     else "conversation")
    clarification = None
    if "translate" in tasks and direction is None:
        clarification = "Qaysi tilga tarjima qilay?"
    return Request(question, tuple(tasks), direction, context, clarification)
