import unittest

from emilia.retrieval import GrammarIndex
from emilia.routing import route


def verified(identifier, *forms):
    return {"id": identifier, "forms": forms, "review": "source_verified",
            "source": {"entry_verified": True}}


class RoutingTests(unittest.TestCase):
    def test_translation_directions(self):
        self.assertEqual(route("물을 마셨어요. Oʻzbekchaga oʻgir").direction, "ko-uz")
        self.assertEqual(route("Men sut ichdim. Koreyscha tarjima").direction, "uz-ko")

    def test_combined_request(self):
        result = route("저는 우유를 사요. Tekshir, tarjima qil va sababini ayt")
        self.assertEqual(result.tasks, ("correct", "translate", "explain"))

    def test_language_and_ending_requests_without_translation_keyword(self):
        self.assertEqual(route("Koreyscha ayting: ertaga dam olaman.").direction, "uz-ko")
        message = route("Hamkasbingizga koreyscha xabar yozing: Besh daqiqaga kech qolaman.")
        self.assertEqual((message.tasks, message.direction), (("translate",), "uz-ko"))
        mixed = route("«직접 먹어 보니까 맵더라고요.» -더라고요 nimani sezdiradi? O‘zbekchada ham ayting.")
        self.assertEqual((mixed.tasks, mixed.direction), (("translate", "explain"), "ko-uz"))
        self.assertEqual(route("«시간이 없는데요.» -는데요 qanday ohang beradi?").tasks, ("explain",))
        hybrid = route("«다음 주에 만나게 됐어요.» O‘zbekchaga o‘giring. -게 되다 dan sababni bilib bo‘ladimi?")
        self.assertEqual(hybrid.tasks, ("translate", "explain"))

    def test_explanation_language_does_not_add_translation(self):
        correction = route("«집에 책을 읽어요.» Tekshiring va sababini qisqacha o‘zbekcha ayting.")
        self.assertEqual((correction.tasks, correction.direction), (("correct", "explain"), None))
        mixed = route("«길이 막혀요.» O‘zbekcha ayting va sababini tushuntiring.")
        self.assertEqual((mixed.tasks, mixed.direction), (("translate", "explain"), "ko-uz"))

    def test_follow_up_uses_only_provided_user_history(self):
        previous = "학교에 가요."
        result = route("Nega bu yerda shunday?", [
            {"role": "user", "content": previous},
            {"role": "assistant", "content": "다른 문장입니다."},
        ])
        self.assertEqual(result.context, previous)
        self.assertTrue(route("Nega bu yerda shunday?").clarification)

    def test_explicit_lesson_and_review_status(self):
        source = verified("location", "-에")
        draft = {**verified("unreviewed", "-에서"), "review": "draft"}
        index = GrammarIndex([source, draft])
        self.assertEqual(index.search(route("Qoidani tushuntir"), "location"), [source])
        self.assertEqual(index.search(route("-에서 ni tushuntir"), "unreviewed"), [])

    def test_particle_does_not_match_inside_word(self):
        index = GrammarIndex([verified("destination", "-에"), verified("location", "-에서")])
        self.assertEqual(index.search(route("에어컨 nimani anglatadi?")), [])
        self.assertEqual([c["id"] for c in index.search(route("-에 va -에서 farqi nima?"))],
                         ["location", "destination"])

    def test_translation_does_not_pull_unrelated_grammar(self):
        index = GrammarIndex([verified("contrast", "-지만")])
        self.assertEqual(index.search(route("«작지만 편해요.» O‘zbekchaga tarjima qil")), [])


if __name__ == "__main__":
    unittest.main()
