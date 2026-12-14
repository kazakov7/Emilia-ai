import json
import unittest

from emilia.tutor import Tutor, emilia


class TutorTests(unittest.TestCase):
    def test_blank_input_needs_no_model(self):
        self.assertIn("Qaysi", emilia("   "))

    def test_call_passes_only_relevant_history(self):
        def fake(messages):
            parsed = json.loads(messages[-1]["content"])
            self.assertEqual(parsed["tasks"], ["explain"])
            self.assertEqual(parsed["relevant_context"], "빵을 사요.")
            self.assertNotIn("private unrelated text", messages[-1]["content"])
            return "Bu yerda 을 to‘ldiruvchini ko‘rsatadi."

        result = Tutor(fake)("Nega bu yerda shunday?", [
            {"role": "user", "content": "private unrelated text"},
            {"role": "user", "content": "빵을 사요."},
        ], debug=True)
        self.assertEqual(result["tasks"], ("explain",))
        self.assertEqual(result["validation"], "nonempty")

    def test_translation_requires_hangul_for_korean(self):
        with self.assertRaisesRegex(ValueError, "Hangul"):
            Tutor(lambda _: "Wrong language")("Men ishlayapman. Koreyschaga tarjima qil")


if __name__ == "__main__":
    unittest.main()
