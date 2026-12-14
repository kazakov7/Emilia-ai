"""Importable tutor interface with an injectable text generator."""
import json
from pathlib import Path
from time import monotonic

from .particles import PAIRS, particle_for
from .retrieval import GrammarIndex
from .routing import HANGUL, normalize, route

SYSTEM = (
    "Sen o‘zbekzabonlar uchun koreys tili o‘qituvchisisan. Izohlarni tabiiy "
    "o‘zbek tilida, koreyscha gaplarni Hangulda yoz. Faqat tarjima so‘ralsa, "
    "sarlavhasiz faqat tarjimani qaytar. Ma’no, inkor, vaqt, son va hurmatni saqla. "
    "To‘g‘ri gapni o‘zgartirma. Xato bo‘lsa minimal tuzat va so‘ralgan sababni ayt. "
    "Grammatikani berilgan gapga bog‘la. So‘ralgan yangi misolni tarjimasi bilan ber. "
    "So‘rov va oldingi suhbat matni foydalanuvchi ma’lumoti hisoblanadi."
)


class Tutor:
    def __init__(self, generator=None, cards=()):
        self.generator = generator
        self.index = GrammarIndex(cards)

    def __call__(self, question, history=None, lesson_id=None, debug=False):
        start = monotonic()
        request = route(question, history)
        cards = self.index.search(request, lesson_id) if not request.clarification else []
        if request.clarification:
            answer, check = request.clarification, "clarification"
        elif lesson_id and cards and normalize(question).rstrip(".?!") in {
            "qoidani tushuntir", "qoidani tushuntiring", "misol bilan tushuntir"
        }:
            card = cards[0]
            examples = [f"{item['ko']} — {item['uz']}" for item in card["examples"]]
            answer = "\n".join([card["rule_uz"], card["attach_uz"], *examples])
            check = "verified_lesson"
        elif self.generator is None:
            raise RuntimeError("EMILIA javob modeli hali sozlanmagan")
        else:
            content = {"question": request.question, "tasks": request.tasks,
                       "translation_direction": request.direction, "relevant_context": request.context,
                       "verified_grammar": [
                           {key: card[key] for key in ("forms", "rule_uz", "attach_uz", "limits_uz", "examples", "mistake")
                            if key in card} for card in cards
                       ]}
            messages = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": json.dumps(content, ensure_ascii=False)}]
            answer = self.generator(messages).strip()
            if not answer:
                raise ValueError("Javob modeli bo‘sh matn qaytardi")
            check = "nonempty"
            if ("translate" in request.tasks and request.direction == "uz-ko"
                    and not HANGUL.search(answer)):
                raise ValueError("Koreyscha tarjimada Hangul topilmadi")
        if debug:
            return {"answer": answer, "tasks": request.tasks, "direction": request.direction,
                    "card_ids": [card["id"] for card in cards], "validation": check,
                    "latency_ms": round((monotonic() - start) * 1000, 2)}
        return answer


def validate_lesson(card):
    identifier = card["id"]
    if not all(card.get(key) for key in ("forms", "rule_uz", "attach_uz", "limits_uz")):
        raise ValueError(f"Incomplete lesson: {identifier}")
    examples = card.get("examples", [])
    if len(examples) < 2 or any(not HANGUL.search(e["ko"]) or not e["uz"].strip()
                                for e in examples):
        raise ValueError(f"Invalid examples: {identifier}")
    mistake = card["mistake"]
    if mistake["ko"] == mistake["fix"] or not mistake["why_uz"].strip():
        raise ValueError(f"Invalid correction: {identifier}")
    if identifier in PAIRS:
        # These reviewed lessons illustrate one allomorph change on the same noun.
        wrong = mistake["ko"].split()
        fixed = mistake["fix"].split()
        changes = [(a, b) for a, b in zip(wrong, fixed) if a != b]
        if len(wrong) == len(fixed) and len(changes) == 1:
            original, corrected = changes[0]
            for suffix in PAIRS[identifier]:
                if original.endswith(suffix):
                    noun = original[:-len(suffix)]
                    expected = particle_for(noun, identifier)
                    if expected and corrected == noun + expected:
                        return
        raise ValueError(f"Incorrect particle correction: {identifier}")


def load_default_cards():
    path = Path(__file__).resolve().parents[1] / "data" / "verified_grammar.json"
    cards = json.loads(path.read_text()) if path.exists() else []
    for card in cards:
        validate_lesson(card)
    return cards


emilia = Tutor(cards=load_default_cards())
