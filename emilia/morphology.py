"""Optional Korean morpheme analysis for grammar-card retrieval."""
from functools import lru_cache
import re

from .particles import PAIRS, particle_for

KOREAN_SENTENCE = re.compile(r"""^\s*[«"'“‘]?(?P<sentence>[가-힣][가-힣 \t]*[.!?])""")
KOREAN_PREFIX = re.compile(r"""^\s*[«"'“‘]?(?P<sentence>[가-힣][가-힣 \t]*[.!?]?)""")
FINAL_CONSONANTS = ("", *"ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
PERMISSIVE_ENDINGS = {"아도", "어도", "여도"}
REQUIRED_ENDINGS = {"아야", "어야", "여야"}
RESULT_ENDINGS = {"아", "어", "여"}
SUPPLY_NOUNS = {"쌀", "우유", "기름", "물", "식량", "재료", "돈"}


def literal_sentence(text):
    match = KOREAN_SENTENCE.match(text)
    return match["sentence"] if match else None


def motion_purpose_sentence(text):
    match = KOREAN_PREFIX.match(text)
    if match:
        sentence = match["sentence"].strip()
        if grammar_cues(sentence).get("purpose"):
            return sentence
    return None


def degree_irregular(text):
    match = KOREAN_PREFIX.match(text)
    analyzer = _analyzer()
    if not match or analyzer is None:
        return None
    sentence = match["sentence"].strip()
    tokens = analyzer.tokenize(sentence)
    for stem, ending in zip(tokens, tokens[1:]):
        last = stem.form[-1]
        if (stem.tag.endswith("-I") and "가" <= last <= "힣"
                and FINAL_CONSONANTS[(ord(last) - ord("가")) % 28] == "ㅂ"
                and ending.tag == "EC" and ending.form == "을수록"):
            form = sentence[stem.start:ending.end]
            return (sentence, f"{stem.form}다 fe’li yoki sifati ㅂ istisnosiga kiradi. "
                    f"Bu shaklda ㅂ tushadi, 우 qo‘shiladi va ㄹ수록 ulanadi. Natijada {form} bo‘ladi.")
    return None


@lru_cache(maxsize=1)
def _analyzer():
    try:
        from kiwipiepy import Kiwi
    except ImportError:
        return None
    return Kiwi(num_workers=1)


def completed_before(tokens):
    for stem, ending, noun in zip(tokens, tokens[1:], tokens[2:]):
        if (stem.tag.startswith(("VV", "XSV")) and ending.tag == "ETM"
                and ending.form in {"은", "ᆫ"} and noun.form == "후" and noun.tag == "NNG"):
            yield stem, ending


def depleted_supply_clause(tokens):
    return next((noun for noun, particle, predicate, ending in zip(tokens, tokens[1:], tokens[2:], tokens[3:])
                 if noun.form in SUPPLY_NOUNS and particle.tag == "JKS" and predicate.form == "떨어지"
                 and predicate.tag == "VV" and ending.tag == "EC" and ending.form == "어서"),
                None)


def resultative(tokens):
    return any(ending.tag == "EC" and ending.form in RESULT_ENDINGS
               and auxiliary.form == "있" and auxiliary.tag == "VX"
               for ending, auxiliary in zip(tokens, tokens[1:]))


def grammar_cues(text):
    analyzer = _analyzer()
    if analyzer is None:
        return {}
    cues = {}
    for phrase in re.findall(r"[가-힣]+(?: +[가-힣]+)*", text):
        tokens = analyzer.tokenize(phrase)
        if any(left.form in {"러", "으러"} and left.tag == "EC"
               and right.form in {"가", "오", "다니"} and right.tag.startswith("VV")
               for left, right in zip(tokens, tokens[1:])):
            cues["purpose"] = 75
        if any(completed_before(tokens)):
            cues["after_completed"] = 80
        if resultative(tokens):
            cues["result_state"] = 79
        for ending, predicate in zip(tokens, tokens[1:]):
            if ending.tag == "EC" and predicate.form == "되" and ending.form in PERMISSIVE_ENDINGS:
                cues["permission"] = 78
            elif ending.tag == "EC" and predicate.form in {"되", "하"} and ending.form in REQUIRED_ENDINGS:
                cues["obligation"] = 78
        for previous, current in zip(tokens, tokens[1:]):
            if previous.tag not in {"NNG", "NNP", "XSN"} or previous.end != current.start:
                continue
            role = {"을": "object", "를": "object", "이": "subject", "가": "subject"}.get(current.form)
            if not role or current.end < len(phrase) and phrase[current.end] != " ":
                continue
            expected = particle_for(previous.form, role)
            if expected and expected != current.form:
                candidate = phrase[:current.start] + expected + phrase[current.end:]
                tag = "JKO" if role == "object" else "JKS"
                if any(t.start == current.start and t.tag == tag for t in analyzer.tokenize(candidate)):
                    cues[role] = 65
        for token in tokens:
            if token.tag == "JKO":
                cues["object"] = max(cues.get("object", 0), 45)
            elif token.tag == "JKS":
                cues["subject"] = max(cues.get("subject", 0), 45)
            elif token.tag == "JKB" and token.form in {"에", "에서"}:
                cues["destination"] = 28
                cues["action_place"] = 28
            elif token.tag == "EP" and token.form in {"었", "았", "였"}:
                cues["past"] = 25
            elif token.tag == "EC" and token.form in {"어서", "아서", "여서"}:
                cues["reason"] = 35
            elif token.tag == "ETM" and token.form == "던":
                cues["retrospective_modifier"] = 48
    return cues


def confirmed_particle_explanation(question, answer):
    source, corrected = literal_sentence(question), literal_sentence(answer)
    if not source or not corrected or source == corrected or source[-1] != corrected[-1]:
        return None
    before = source[:-1].split()
    after = list(re.finditer(r"[^\s]+", corrected[:-1]))
    if len(before) != len(after):
        return None
    changes = [(old, new) for old, new in zip(before, after) if old != new[0]]
    if len(changes) != 1:
        return None
    old, new = changes[0]
    analyzer = _analyzer()
    if analyzer is None:
        return None
    tokens = analyzer.tokenize(corrected)
    for role, tag, label in (("object", "JKO", "to‘ldiruvchi"), ("subject", "JKS", "ega")):
        for suffix in PAIRS[role]:
            if not old.endswith(suffix):
                continue
            noun = old[:-len(suffix)]
            expected = particle_for(noun, role)
            if not expected or expected == suffix or new[0] != noun + expected:
                continue
            boundary = new.start() + len(noun)
            if any(t.tag == tag and t.start == boundary and t.end == new.end() for t in tokens):
                final = FINAL_CONSONANTS[(ord(noun[-1]) - ord("가")) % 28]
                ending = f"{final} undoshi" if final else "unli"
                reason = f"{noun} so‘zi {ending} bilan tugaydi, shuning uchun {label} yuklamasi {expected} bo‘ladi."
                return f"{corrected} {reason}"
    return None


def construction_notes(phrase, tokens):
    endings = {token.form for token in tokens if token.tag == "EF"}
    forms = {token.form for token in tokens}
    if re.search(r"기만\s*하면", phrase):
        yield ("-기만 하면 da 만 harakatga bog‘lanadi. Yetarli shart ifodalansa, nima qilinsa kifoya "
               "ekanini ayt. Shu qolipda gap so‘ralsa, kesim negiziga -기만 하면 qo‘shib butun gapni yoz. "
               "Ot + 만 va fe’l + -(으)면 boshqa tuzilma, qisqartma emas.")
    if "거든요" in endings:
        yield ("Gap oxiridagi -거든요 suhbatdoshga sabab yoki ma’lumotni tushuntirishi mumkin. "
               "O‘zbekcha sabab gapini tugallang. «Chunki» ishlatilsa, undan keyin sababni ayting.")
    if any(t.form == "도" and t.tag == "JX" and prev.tag.startswith(("N", "JKB"))
           for prev, t in zip(tokens, tokens[1:])):
        yield ("Otga qo‘shilgan 도 qo‘shimcha ishtirok yoki sanashda «ham» ma’nosini beradi. "
               "Taqqoslashda aynan nimaga yana nima qo‘shilganini ayt. Kontekstga qarab urg‘u ham bo‘lishi mumkin.")
    if any(t.form == "김" and t.tag == "NNB" and prev.tag == "ETM" and nxt.form == "에"
           for prev, t, nxt in zip(tokens, tokens[1:], tokens[2:])):
        yield ("-(으)ㄴ/는 김에 bir ish bergan imkoniyatdan foydalanib, yana bir ishni bajarishni bildiradi. "
               "Ikkala ishni ham nomla. Ular ayni soniyada bajarilishi shart emas.")
    # Kiwi can split the interrogative into 물/어/보. Require a recipient
    # before inferring it from that ambiguous parse.
    recipient = any(t.tag == "JKB" and t.form in {"에게", "한테", "께"} for t in tokens)
    if (any(t.form == "물어보" and t.tag.startswith("VV") for t in tokens)
            or (recipient and re.search(r"물어\s*(?:보|봐|봤)", phrase))):
        yield ("물어보다 bilan savol kimga berilgani 에게 yoki 한테, nima so‘ralgani esa 을/를 bilan "
               "ifodalanishi mumkin. Gapdagi odam bilan so‘ralgan ma’lumotni farqla.")
    if any(t.form == "번" and t.tag == "NNB" and prev.tag in {"MM", "NR", "SN"}
           for prev, t in zip(tokens, tokens[1:])) and forms.intersection(
               {"주", "일주일", "달", "개월", "하루", "년", "매일", "매주", "매달", "매년"}):
        yield ("Qaysi ish, qaysi davr ichida necha marta bajarilishini aniq ayt. Bir martalik rejani odatga aylantirma.")
    for a, b in zip(tokens, tokens[1:]):
        if a.tag == "EC" and a.form in RESULT_ENDINGS and b.tag == "VX":
            if b.form == "버리":
                yield ("-아/어 버리다 harakat to‘liq tugaganini ko‘rsatadi. Afsus yoki yengillik kontekstga "
                       "bog‘liq. Natijani qaytarib bo‘lmasligi shaklning o‘zidan kelib chiqmaydi.")
            elif b.form in {"두", "놓"}:
                yield ("-아/어 두다 va -아/어 놓다 ish bajarilib, natijasi saqlanishini bildirishi mumkin. "
                       "Rejada qaysi ishni qachongacha va nima uchun oldindan qilib qo‘yish nazarda tutilganini ayt.")
            elif b.form == "주" and endings.intersection({"세요", "셔요", "십시오"}):
                yield ("-아/어 주세요 muloyim iltimos. -시- harakat egasiga hurmat, -요 tinglovchiga "
                       "muloyimlik bildiradi. Murojaatning o‘zidan barcha fe’llarga -시- talabini chiqarma.")
    if endings & {"더라고", "더라고요"}:
        yield ("-더라고(요) — gapiruvchi o‘zi boshdan kechirib, ko‘rib yoki eshitib bilganini aytadi. "
               "Tarjimada o‘zbekchadagi «… ekan» bu kuzatuvni berishi mumkin.")
    if phrase.endswith(("는데요", "은데요", "인데요")) or endings & {"ᆫ데요", "은데요"}:
        yield ("Oddiy -아요/-어요 va gap oxiridagi -(으)ㄴ/는데요 bilan bitta faktni yetkazish mumkin. "
               "Taqqoslashda avval ikkala gapning umumiy mazmunini ayt. -아요/-어요 neytral xabar ham bo‘la oladi. "
               "-(으)ㄴ/는데요 faktni suhbat uchun asos qilib, tinglovchiga javob yoki yechim taklif qilish imkonini qoldirishi mumkin.")
    if any(a.tag == "EP" and a.form in {"았", "었", "였"} and b.form == "다가" and b.tag == "EC"
           for a, b in zip(tokens, tokens[1:])):
        yield ("-았/었다가 birinchi ish tugagach ikkinchisiga o‘tilishini bildirishi mumkin. "
               "Asosiy kesimdagi vaqtni tekshir. Reja ifodalansa, birinchi ish ham hali yuz bermagan bo‘lishi mumkin.")
    if any(a.tag == "ETM" and a.form in {"ᆯ", "을"} and b.tag == "NNB" and b.form == "수"
           and c.tag == "VV" and c.form == "알" for a, b, c in zip(tokens, tokens[1:], tokens[2:])):
        yield ("-(으)ㄹ 수 있다 imkon yoki qobiliyatni, -(으)ㄹ 줄 알다 esa biror ishni qanday qilishni "
               "bilishni bildiradi. Qobiliyat ma’nosida 수 알다 shu ikki qolipni aralashtirib yuboradi.")
    if any(a.form == "게" and a.tag == "EC" and b.form == "되" and b.tag.startswith(("VV", "VX"))
           for a, b in zip(tokens, tokens[1:])):
        yield ("-게 되다 o‘zgarish yoki yuzaga kelgan natijani bildiradi. Shu shaklning o‘zidan kim qaror "
               "qilgani yoki narsa majburan yuz berganini aniqlab bo‘lmaydi.")
    if "터" in forms and any(a.tag == "EP" and a.form in {"았", "었", "였"}
                             and b.form in {"으면", "면"} and b.tag == "EC"
                             for a, b in zip(tokens, tokens[1:])):
        yield ("O‘tgan zamondagi -(으)면 va -았/었을 텐데(요) birga kelganda amalga oshmagan shart va "
               "uning taxminiy natijasini bildirishi mumkin. Izohda aynan qaysi shart va qaysi natija ekanini ayt.")
    if {"살", "많", "보다"} <= forms and any(t.form == "보다" and t.tag == "JKB" for t in tokens):
        yield ("Yosh qiyosida son + 살 yoshlar orasidagi farqni bildiradi. 많다 bu miqdorni to‘ldiruvchi sifatida "
               "olmaydi. 살 dan keyin 이 kelgan yoki yuklamasiz shakl tabiiy bo‘lishi mumkin.")
    if "끝나" in forms and any(t.tag == "JKO" for t in tokens):
        yield ("끝나다 — ish yoki voqea tugamoq. Kimdir ishni tugatganini yoki tugata olmaganini aytganda "
               "ish to‘ldiruvchi bo‘lib, 끝내다 ishlatiladi. Farq ishning egasi yoki to‘ldiruvchi ekanida.")


def lexical_notes(question):
    analyzer = _analyzer()
    if analyzer is None:
        return []
    notes = []
    for phrase in re.findall(r"[가-힣0-9]+(?:[ \t]+[가-힣0-9]+)*", question):
        tokens = analyzer.tokenize(phrase)
        words = [token.form for token in tokens]
        notes.extend(construction_notes(phrase, tokens))
        if "안내" in words and set(words).intersection({"기기", "기계", "장치", "단말기", "기"}):
            notes.append("안내 axborot berish yoki yo‘l ko‘rsatish ma’nosida. Qurilmani vazifasiga qarab "
                         "«ma’lumot beruvchi qurilma» yoki ovozli bo‘lsa «audiogid» deb tarjima qil.")
        if any(a == "우산" and b in {"을", "를"} and c == "쓰"
               for a, b, c in zip(words, words[1:], words[2:])):
            notes.append("우산을 쓰다 — soyabonni ochib tutmoq.")
        if "무겁" in words and {"짐", "가방", "상자", "돌"}.intersection(words):
            notes.append("Jismoniy yuk yoki buyum haqida 무겁다 — og‘ir bo‘lmoq.")
        if any(token.form == "밖에" and token.tag == "JX" for token in tokens):
            notes.append("밖에 inkor bilan birga miqdorni cheklaydi. «Faqat» yoki «atigi» ma’nosini saqla.")
        if "지금" in words and any(t.form == "있" and t.tag == "VA" for t in tokens):
            notes.append("지금 ayni paytni bildiradi. Joydagi mavjudlikni hozirgi holat sifatida tarjima qil.")
        if any(a == "지금" and b == "까지" for a, b in zip(words, words[1:])):
            notes.append("지금까지 — hozirgacha. Qobiliyat yoki imkonsizlik ifodalangan bo‘lsa, uni tarjimada saqla.")
        if "오후" in words:
            notes.append("오후 — tushdan keyin. Soat bilan kelganida shu tafsilotni tarjimada saqla.")
        if "오전" in words:
            notes.append("오전 — tushgacha. Soat bilan kelganida shu tafsilotni tarjimada saqla.")
        if "예약" in words:
            notes.append("예약 — oldindan band qilingan joy yoki vaqt. Tibbiy vaziyatda qabulga yozilgan vaqt.")
        if "횡단보도" in words:
            notes.append("횡단보도 — yo‘lni kesib o‘tish uchun belgilangan piyodalar o‘tish joyi.")
        if {"지하", "층"} <= set(words):
            notes.append("지하 + raqam + 층 — yerosti qavati. Qavat raqamini ham, yer ostida ekanini ham saqla.")
        if "모레" in words:
            notes.append("모레 — indin. 모레까지 — indingacha. Bu muddat bo‘lsa, undan oldin ham bajarilishi mumkin.")
        if depleted_supply_clause(tokens):
            notes.append("Zaxira haqida 떨어지다 — tugamoq. Sabab izohida zaxira nimadan iboratligi va undan keyin nima qilinganini ayt.")
        if "미루" in words and {"약속", "일정", "회의", "공연", "수업", "제출", "마감", "발표"}.intersection(words):
            notes.append("Biror reja yoki muddatni 미루다 — keyinga surmoq, kechiktirmoq.")
        if any(a.form == "생각" and b.form == "보다" and b.tag == "JKB" for a, b in zip(tokens, tokens[1:])):
            notes.append("생각보다 — o‘ylaganidan yoki kutganidan ko‘ra. Tarjimada qiyosni va qiyoslangan belgini saqla.")
        if "아무리" in words and any(a.tag in {"MM", "SN"} and b.form == "번" and b.tag == "NNB"
                                     and c.form == "은" and c.tag == "JX"
                                     for a, b, c in zip(tokens, tokens[1:], tokens[2:])):
            notes.append("Har qanday sharoitda bajarishga ahd qilganda, miqdor + 번은 eng kam takror sonini bildirishi mumkin.")
        if any(t.form == "깨지" and t.tag == "VV" for t in tokens):
            notes.append("깨지다 — egaga nima bo‘lganini bildiradi. Sababchi alohida aytilmasa, kim sabab bo‘lganini xulosa qilib bo‘lmaydi.")
        if any(t.form == "깨" and t.tag == "VV" for t in tokens) and any(t.tag == "JKO" for t in tokens):
            notes.append("깨다 o‘timli qo‘llanganda bajaruvchi ega, ta’sirlangan narsa to‘ldiruvchi bo‘ladi. "
                         "제가 ega bo‘lsa, ishni gapiruvchining o‘zi bajarganini ayt.")
        if any(a == "아무" and b == "도" for a, b in zip(words, words[1:])):
            notes.append("Hech kim yoki hech narsa ma’nosidagi 아무도 inkor kesim bilan keladi.")
        if resultative(tokens):
            notes.append("-아/어 있다 tugagan o‘zgarishdan keyin saqlanayotgan holatni bildiradi. "
                         "Misol so‘ralsa, tayanch kartadagi saqlanib turgan holatga mos misolni ishlat.")
        for stem, ending in zip(tokens, tokens[1:]):
            if (stem.tag.endswith("-I") and stem.form and "가" <= stem.form[-1] <= "힣"
                    and FINAL_CONSONANTS[(ord(stem.form[-1]) - ord("가")) % 28] == "ㅂ"
                    and ending.tag == "EC" and ending.form == "을수록"):
                notes.append(f"{stem.form}다 ㅂ istisnosiga kiradi. -(으)ㄹ수록 qo‘shilganda ㅂ o‘rniga 우 kelib, "
                             "keyin ㄹ수록 ulanadi.")
        for stem, ending, noun in zip(tokens, tokens[1:], tokens[2:]):
            if stem.tag.startswith(("VV", "XSV")) and ending.tag == "ETM" and noun.tag == "NNB":
                if noun.form == "지" and ending.form in {"은", "ᆫ"}:
                    notes.append("V-(으)ㄴ 지 + muddat + 이/가 되다 o‘tgan vaqtni ifodalaydi. Mustaqil 지 ajratib yoziladi.")
                elif noun.form == "편":
                    notes.append("V-는 편이다 mutlaq hukm bermay, odat yoki moyillikni bildiradi.")
                elif noun.form == "대로":
                    notes.append("V-는 대로 shu ish yuz berishi bilan keyingi harakat bajarilishini bildirishi mumkin.")
        for number, unit in zip(tokens, tokens[1:]):
            if number.tag in {"NR", "MM", "SN"} and unit.form == "시" and unit.tag == "NNB":
                notes.append(f"{number.form} 시 kunning soati. Aniq vaqtni «soat ... da» tarzida ayt. "
                             "쯤 yoki boshqa taxmin belgisi bo‘lmasa, «-larda», «-cha» deb taxminiy qilma.")
        if any(t.form == "빌리" and t.tag.startswith("VV") for t in tokens):
            notes.append("빌리다 — qarzga olmoq, 빌려주다 — qarzga bermoq. Kim olgani yoki berganini "
                         "ega va kontekstdan aniqlab, tushirilgan shaxsni o‘zboshimchalik bilan belgilama.")
        for stem, ending in completed_before(tokens):
            final = FINAL_CONSONANTS[(ord(stem.form[-1]) - ord("가")) % 28] if "가" <= stem.form[-1] <= "힣" else ""
            if ending.form == "은" and final and final != "ㄹ":
                notes.append(f"{stem.form}- negizi {final} undoshi bilan tugaydi, -은 bevosita negizga qo‘shiladi. "
                             "Bu 후 oldidagi aniqlovchi shakl. -았/었 qo‘shimchasi ishlatilmagan.")
            else:
                notes.append("후 oldidagi -(으)ㄴ tugallangan harakatni aniqlaydi. 후 alohida yoziladi.")
        for ending, predicate in zip(tokens, tokens[1:]):
            if ending.tag == "EC" and predicate.form == "되" and ending.form in PERMISSIVE_ENDINGS:
                notes.append("-아/어도 되다 ruxsat bildiradi. Savolda «…sa bo‘ladimi?» deb tarjima qilinadi.")
            elif ending.tag == "EC" and predicate.form in {"되", "하"} and ending.form in REQUIRED_ENDINGS:
                notes.append("-아/어야 하다 yoki 되다 zarurat bildiradi. Savolda «…sh kerakmi?» deb tarjima qilinadi.")
    return list(dict.fromkeys(notes))


def has_new_korean_example(question, answer):
    analyzer = _analyzer()
    if analyzer is None:
        return True
    source = re.sub(r"[^가-힣0-9]", "", question)
    for phrase in re.findall(r"[가-힣][가-힣0-9]*(?:[ \t]+[가-힣0-9]+)+", answer):
        if re.sub(r"[^가-힣0-9]", "", phrase) in source:
            continue
        tokens = analyzer.tokenize(phrase + ".")
        if len(tokens) > 1 and tokens[-2].tag == "EF":
            return True
    return False
