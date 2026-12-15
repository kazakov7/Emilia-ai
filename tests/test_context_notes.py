import unittest

from emilia.morphology import _analyzer, lexical_notes
from emilia.routing import route
from emilia.tutor import grounded_messages


@unittest.skipUnless(_analyzer(), "Requires Kiwi")
class ContextNotes(unittest.TestCase):
    def test_context_hints(self):
        for phrase, fragment in [
            ("오늘은 약속이 있거든요.", "sabab"),
            ("등산하는 김에 사진도 찍었어요.", "imkoniyat"),
            ("강아지도 왔어요.", "«ham»"),
            ("기차표를 잃어 버렸어요.", "qaytarib"),
            ("초대장을 보내기만 하면", "qisqartma emas"),
            ("여섯 시에 시작해요.", "Aniq vaqt"),
            ("음성 안내 기기를 켜세요.", "audiogid"),
            ("일주일에 세 번 수영해요.", "necha marta"),
            ("직원에게 요금을 물어봤어요.", "so‘ralgan ma’lumot"),
            ("미리 예약해 두었어요.", "saqlanishi"),
            ("가방을 들어 주세요.", "muloyim iltimos"),
        ]:
            with self.subTest(phrase=phrase):
                self.assertIn(fragment, " ".join(lexical_notes(phrase)))

    def test_unrelated_forms(self):
        for phrase, fragment in [
            ("김 선생님이에요.", "imkoniyat"), ("김을 먹어요.", "imkoniyat"),
            ("밖이 추워도 괜찮아요.", "«ham»"), ("낡은 옷을 버렸어요.", "qaytarib"),
            ("서울에서 두 시간 걸려요.", "Aniq vaqt"),
            ("개가 신발을 물어 봤어요.", "so‘ralgan ma’lumot"),
            ("소식만 전하면 돼요.", "qisqartma emas"),
        ]:
            with self.subTest(phrase=phrase):
                self.assertNotIn(fragment, " ".join(lexical_notes(phrase)))

    def test_register_guidance_only_for_explanation_or_correction(self):
        for q, applies in [
            ("교수님께 이메일을 보냈어요. Tekshir va sababini yoz.", True),
            ("Ustozga xat yozdim. Koreyschaga tarjima qiling.", False),
        ]:
            system = grounded_messages(route(q), [], True)[0]["content"]
            self.assertEqual("Uslubiy tavsiyani" in system, applies)


class ExplanationReview(unittest.TestCase):
    @unittest.skipUnless(_analyzer(), "Requires Kiwi")
    def test_construction_constraints(self):
        from emilia.tutor import explanation_checks
        for phrase, expected in [
            ("잠들기 전에 이를 닦아요.", "B → A"),
            ("책을 읽거나 쉬어요. 책을 읽고 음악도 들어요.", "-고"),
            ("벌써 늦었잖아요.", "Taklif"),
            ("차를 놓쳐 버렸어요.", "dalil"),
            ("이름을 쓰기만 하면 돼요.", "misolning"),
        ]:
            with self.subTest(phrase=phrase):
                self.assertIn(expected, " ".join(explanation_checks(phrase)))
        self.assertEqual(list(explanation_checks("이전에 학교에 다녔어요.")), [])

        self.assertEqual(list(explanation_checks("쓰레기를 버렸어요.")), [])

    def test_review_receives_constraints_only_for_grammar(self):
        import json
        from emilia.tutor import audited_answer
        request = route("먹기 전에 손을 씻어요. Grammatikani tushuntir.")
        messages = grounded_messages(request, [], True)
        self.assertIn("explanation_checks", json.loads(messages[-1]["content"]))
        seen = []
        def review(payload):
            seen.extend(payload)
            return '{"decision":"keep"}'
        audited_answer(review, messages, "Izoh", request)
        self.assertIn("explanation_checks", seen[0]["content"])
        self.assertIn("explanation_checks", json.loads(seen[-1]["content"]))
        translation = route("먹기 전에 손을 씻어요. O‘zbekchaga tarjima qil.")
        self.assertNotIn("explanation_checks", grounded_messages(translation, [], True)[-1]["content"])
