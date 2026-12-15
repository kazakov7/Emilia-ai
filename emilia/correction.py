"""Verify narrowly scoped Korean endings in a quoted or leading sentence."""
import re

from .morphology import FINAL_CONSONANTS, _analyzer, literal_sentence
from .particles import particle_for
from .routing import normalize

# Dictionary-confirmed conjugations. A final ㄷ or ㅂ alone does not imply an irregular verb.
IRREGULAR_ENDINGS = {
    "무겁어요": ("무거워요", "무겁다 sifatidagi ㅂ -어요 oldidan 우 ga aylanadi, 우 va 어 qo‘shilib 워 hosil qiladi."),
    "춥어요": ("추워요", "춥다 sifatidagi ㅂ -어요 oldidan 우 ga aylanadi, 우 va 어 qo‘shilib 워 hosil qiladi."),
    "어렵어요": ("어려워요", "어렵다 sifatidagi ㅂ -어요 oldidan 우 ga aylanadi, 우 va 어 qo‘shilib 워 hosil qiladi."),
}
LOCATION_ACTIONS = {"공부", "독서", "마시", "먹", "운동", "읽", "일"}
DURATION_UNITS = {"년", "개월", "주", "일", "시간", "분", "초"}


def verified_ending_correction(question):
    sentence = literal_sentence(question)
    if not sentence:
        return None
    body, punctuation = sentence[:-1], sentence[-1]
    stem, _, word = body.rpartition(" ")
    if word == "듣어요" and re.search(r"(?:^| )(?:라디오|음악|강의|이야기|소리)[을를]$", stem):
        return f"{stem} 들어요{punctuation} Tinglash ma’nosidagi 듣다 fe’lida ㄷ -어요 oldidan ㄹ ga aylanadi."
    if word in IRREGULAR_ENDINGS:
        fixed, explanation = IRREGULAR_ENDINGS[word]
        return f"{f'{stem} {fixed}'.strip()}{punctuation} {explanation}"
    if word in {"받아요", "닫아요"} and "ㄷ" in question:
        verb = word[0] + "다"
        return f"Gap to‘g‘ri. {sentence} {verb} muntazam fe’l, -아요 oldidan ㄷ undoshi saqlanadi."
    if word == "거에요" and stem and "가" <= stem[-1] <= "힣" and (ord(stem[-1]) - ord("가")) % 28 == 8:
        return f"{stem} 거예요{punctuation} 거 unli bilan tugaydi, shuning uchun 예요 ulanadi."
    ability = re.search(r"(?<!\S)([가-힣]+)을( 수 (?:있어요|없어요))$", body)
    if ability:
        verb = ability[1]
        final = FINAL_CONSONANTS[(ord(verb[-1]) - ord("가")) % 28]
        if final == "ㄹ":
            fixed = body[:ability.start()] + verb + ability[2]
            return (f"{fixed}{punctuation} Fe’l negizi ㄹ bilan tugaganda yana -을 qo‘shilmaydi. "
                    "수 alohida yoziladi.")
    return None


def confirmed_complement(question, answer):
    source, fixed = literal_sentence(question), literal_sentence(answer)
    if not source or not fixed or source[-1] != fixed[-1]:
        return None
    clause = r"(?<!\S)([가-힣]+) (아니(?:에요|다|었습니다|었어요|죠))$"
    match = re.search(clause, source[:-1])
    if not match:
        return None
    noun, predicate = match.groups()
    particle = particle_for(noun, "subject")
    if fixed != f"{source[:match.start()]}{noun}{particle} {predicate}{source[-1]}":
        return None
    analyzer = _analyzer()
    boundary = match.start() + len(noun)
    if not analyzer or not any(t.tag == "JKC" and t.start == boundary for t in analyzer.tokenize(fixed)):
        return None
    final = FINAL_CONSONANTS[(ord(noun[-1]) - ord("가")) % 28]
    ending = f"{final} undoshi" if final else "unli"
    return (f"{fixed} 아니다 oldidagi otga 이 yoki 가 qo‘shiladi. "
            f"{noun} so‘zi {ending} bilan tugagani uchun {particle} tanlanadi.")


def confirmed_location_explanation(question, answer):
    sentence = literal_sentence(question)
    if not sentence or not re.search(r"\bjoy\w*\b", normalize(question)):
        return None
    if not answer.startswith(sentence) and not re.match(r"(?i)^(?:gap to‘g‘ri|to‘g‘ri|xato yo‘q)[.!]", answer):
        return None
    analyzer = _analyzer()
    if analyzer is None:
        return None
    tokens = analyzer.tokenize(sentence)
    # Only the basic existential construction, without a second predicate.
    predicates = [t.form for t in tokens if t.tag.startswith(("VV", "VA", "VX"))]
    places = [(noun, particle) for noun, particle in zip(tokens, tokens[1:])
              if noun.tag in {"NNG", "NNP"} and particle.tag == "JKB" and particle.form == "에"
              and noun.end == particle.start]
    if predicates not in (["있"], ["없"]) or len(places) != 1:
        return None
    noun, _ = places[0]
    if noun.form.endswith(("시", "분", "월", "일", "년", "때")):
        return None
    return f"Gap to‘g‘ri. {sentence} {noun.form} dan keyingi 에 mavjudlik joyini bildiradi."


def confirmed_action_location(source, answer):
    fixed = literal_sentence(answer)
    analyzer = _analyzer()
    if not source or not fixed or not analyzer:
        return None
    tokens = analyzer.tokenize(fixed)
    for noun, particle in zip(tokens, tokens[1:]):
        if (noun.tag not in {"NNG", "NNP"} or particle.form != "에서"
                or particle.tag != "JKB" or noun.end != particle.start):
            continue
        if source != fixed[:particle.start] + "에" + fixed[particle.end:]:
            continue
        predicates = [t for t in tokens if t.tag.startswith(("VV", "VA", "XSV"))]
        if len(predicates) != 1:
            return None
        predicate = predicates[0]
        action = predicate.form
        if predicate.tag == "XSV":
            action = next((t.form for t in tokens if t.end == predicate.start and t.tag == "NNG"), "")
        if action in LOCATION_ACTIONS:
            return (f"{fixed} Bu gapda {noun.form} ish-harakat bajariladigan joyni bildiradi, "
                    f"shuning uchun {noun.form}에서 ishlatiladi.")
    return None


def confirmed_elapsed_time(source, answer):
    fixed = literal_sentence(answer)
    analyzer = _analyzer()
    if not source or not fixed or not analyzer:
        return None
    tokens = analyzer.tokenize(fixed)
    if not any(ending.tag == "ETM" and ending.form in {"은", "ᆫ"} and bound.form == "지" and bound.tag == "NNB"
               for ending, bound in zip(tokens, tokens[1:])):
        return None
    for number, unit, marker, predicate in zip(tokens, tokens[1:], tokens[2:], tokens[3:]):
        if (number.tag not in {"MM", "NR", "SN"} or unit.form not in DURATION_UNITS
                or marker.form not in {"이", "가"} or marker.tag not in {"JKS", "JKC"}
                or predicate.form != "되" or not predicate.tag.startswith("VV")):
            continue
        if source == fixed[:marker.start] + "에" + fixed[marker.end:]:
            duration = fixed[number.start:unit.end]
            return (f"{fixed} Bu gapda {duration} qancha vaqt o‘tganini bildiradi. "
                    f"-(으)ㄴ 지 … 되다 qolipida muddatdan keyin {marker.form} kelishi mumkin.")
    return None


def confirmed_reported_desire(source, answer):
    if not source or not source.endswith(("고 싶대요.", "고 싶대요!")) or literal_sentence(answer) != source:
        return None
    return (f"Gap tabiiy. {source} 싶대요 — 싶다고 해요 ning qisqa shakli. "
            "Bu yerda boshqa odam aytgan istak bilvosita yetkazilyapti.")


def confirmed_direction_explanation(question, answer):
    sentence = literal_sentence(question)
    if not sentence or sentence != literal_sentence(answer) or not re.search(r"\b(?:nega|sabab\w*)\b", normalize(question)):
        return None
    follow_up = question[question.find(sentence) + len(sentence):]
    if "으로" not in follow_up:
        return None
    analyzer = _analyzer()
    if analyzer is None:
        return None
    tokens = analyzer.tokenize(sentence)
    for noun, ending in zip(tokens, tokens[1:]):
        if (noun.tag in {"NNG", "NNP"} and ending.tag == "JKB" and noun.end == ending.start
                and ending.form == particle_for(noun.form, "direction")):
            final = FINAL_CONSONANTS[(ord(noun.form[-1]) - ord("가")) % 28]
            sound = f"{final} undoshi" if final else "unli"
            return (f"Gap to‘g‘ri. {sentence} {noun.form} {sound} bilan tugagani uchun {ending.form} ishlatiladi. "
                    "Ot unli yoki ㄹ bilan tugasa 로, boshqa undosh bilan tugasa 으로 qo‘shiladi.")
    return None
