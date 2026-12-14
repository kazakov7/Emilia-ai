import unittest

from emilia.tutor import emilia
from emilia.routing import route


class VerifiedLessons(unittest.TestCase):
    def test_all_lessons_show_reviewed_examples(self):
        self.assertGreaterEqual(len(emilia.index.cards), 30)
        for key, card in emilia.index.cards.items():
            with self.subTest(key=key):
                result = emilia("Qoidani tushuntir", lesson_id=key, debug=True)
                self.assertEqual(result["card_ids"], [key])
                self.assertEqual(result["validation"], "verified_lesson")
                for example in card["examples"]:
                    self.assertIn(example["ko"], result["answer"])
                    self.assertIn(example["uz"], result["answer"])

    def test_related_places_and_unrelated_place_word(self):
        for question, expected in [
            ("-에서 va -에 farqi nima?", ["action_place", "destination"]),
            ("에어컨 nimani anglatadi?", []),
            ("-지 말다 ni tushuntir", ["prohibition"]),
        ]:
            with self.subTest(question=question):
                cards = emilia.index.search(route(question))
                self.assertEqual([c["id"] for c in cards], expected)

    def test_free_questions_preserve_morphological_boundaries(self):
        for question, expected in [
            ("-이 ni tushuntir", ["subject"]),
            ("집에 가기 전에 gapini tushuntir", ["before"]),
            ("약을 먹고 나서 ni tushuntir", ["after"]),
            ("-지만 ni tushuntir", ["contrast"]),
            ("에너지 nimani anglatadi?", []),
        ]:
            with self.subTest(question=question):
                self.assertEqual([c["id"] for c in emilia.index.search(route(question))], expected)

    def test_wrong_particle_on_reviewed_card_is_rejected(self):
        from emilia.tutor import validate_lesson

        card = emilia.index.cards["object"]
        broken = {**card, "mistake": {**card["mistake"], "fix": "모자이 벗어요."}}
        with self.assertRaisesRegex(ValueError, "Incorrect particle"):
            validate_lesson(broken)
