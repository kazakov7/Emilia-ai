import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from emilia.adapters import TaskAdapters
from emilia.morphology import _analyzer, confirmed_particle_explanation, lexical_notes
from emilia.runtime import decode_completion
from emilia.tutor import Tutor, emilia, load_default_cards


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

    def test_translation_drops_gemma_thought_label(self):
        tutor = Tutor(lambda _: "thought\n지금 수업 중이에요.")
        self.assertEqual(tutor("Men hozir darsdaman. Koreyschaga o‘gir."), "지금 수업 중이에요.")

    def test_task_adapters_switch_and_reuse_the_loaded_model(self):
        base, model = Mock(model=None), Mock()
        base.load.side_effect = lambda: setattr(base, "model", model)
        peft = SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=Mock(return_value=model)))
        with patch.dict("sys.modules", {"peft": peft}):
            select = TaskAdapters(base, "original", "trained")
            tutor = Tutor(select)
            base.return_value = "지금 수업 중이에요."
            tutor("Men hozir darsdaman. Koreyschaga o‘gir.")
            tutor("공부해요. Gapni tekshir va sababini ayt.")
            tutor("Men hozir darsdaman. Koreyschaga o‘gir.")
        base.load.assert_called_once()
        model.load_adapter.assert_called_once_with("trained", adapter_name="correction", is_trainable=False)
        self.assertEqual([item.args[0] for item in model.set_adapter.call_args_list],
                         ["original", "correction", "original"])

    def test_confirmed_particle_edit_explains_actual_consonant(self):
        if _analyzer() is None:
            self.skipTest("Optional Korean tokenizer unavailable")
        tutor = Tutor(lambda _: "장갑을 꼈어요. 장갑 unli bilan tugaydi.")
        result = tutor("장갑를 꼈어요. Gapni tekshir va sababini ayt.", debug=True)
        self.assertEqual(result["validation"], "verified_particle")
        self.assertIn("ㅂ undoshi", result["answer"])
        self.assertIsNone(confirmed_particle_explanation(
            "장갑를 꼈어요.", "장갑을 낄 거예요.",
        ))
        self.assertIn("soyabonni ochib tutmoq", lexical_notes("우산을 쓰고 걸어요.")[0])
        self.assertEqual(lexical_notes("우산이 있어요. 편지를 써요."), [])

    def test_quoted_particle_correction_without_explicit_explain_route(self):
        if _analyzer() is None:
            self.skipTest("Optional Korean tokenizer unavailable")
        tutor = Tutor(lambda _: "물을 마셔요. 물 unli bilan tugaydi.")
        result = tutor("‘물를 마셔요.’ Xatoni tuzat va qoidani yoz.", debug=True)
        self.assertEqual(result["validation"], "verified_particle")
        self.assertIn("ㄹ undoshi", result["answer"])

    def test_verified_endings_and_korean_locative_target(self):
        tutor = Tutor()
        for source, expected in [
            ("‘날씨가 춥어요.’ Gapni tuzat.", "날씨가 추워요."),
            ("음악을 듣어요. Gapni tekshir.", "음악을 들어요."),
            ("다음 달에 쉴 거에요. Xatoni tuzat.", "다음 달에 쉴 거예요."),
            ("선물을 만들을 수 있어요. Gapni tekshir.", "선물을 만들 수 있어요."),
        ]:
            with self.subTest(source=source):
                self.assertTrue(tutor(source).startswith(expected))
        backend = Tutor(lambda _: "문을 닫아 주세요.")
        response = backend("Koreyschada muloyim ayt. Faqat tarjima. Iltimos, eshikni yoping.", debug=True)
        self.assertEqual(response["direction"], "uz-ko")

    def test_grounded_correction_explains_complement_and_location(self):
        if _analyzer() is None:
            self.skipTest("Optional Korean tokenizer unavailable")
        cases = [
            ("‘동생은 배우 아니에요.’ Tushib qolgan yuklamani tikla.",
             "동생은 배우가 아니에요. Sababi shu.", "unli bilan tugagani uchun 가"),
            ("‘부엌에 고양이가 있어요.’ Gapni tekshir, joy qo‘shimchasini izohla.",
             "Gap to‘g‘ri. Mushuk bu yerga keldi.", "mavjudlik joyini bildiradi"),
            ("‘버스로 집에 갔어요.’ Gapni tekshir. Nega 로 yoki 으로?",
             "버스로 집에 갔어요. Sababi shu.", "버스 unli bilan tugagani uchun 로"),
            ("‘연필로 그렸어요.’ Gapni tekshir. Nega 로 yoki 으로?",
             "연필로 그렸어요. Sababi shu.", "연필 ㄹ undoshi bilan tugagani uchun 로"),
        ]
        for question, answer, expected in cases:
            with self.subTest(question=question):
                result = Tutor(lambda _: answer)(question, debug=True)
                self.assertEqual(result["validation"], "verified_grammar")
                self.assertIn(expected, result["answer"])

    def test_grammar_hints_distinguish_completion_permission_and_obligation(self):
        if _analyzer() is None:
            self.skipTest("Optional Korean tokenizer unavailable")
        generator = Mock(return_value="Izoh tayyor.")
        tutor = Tutor(generator, load_default_cards())
        result = tutor("약을 먹은 후에 물을 마셔요. Grammatikani tushuntir.", debug=True)
        self.assertIn("after_completed", result["card_ids"])
        evidence = json.loads(generator.call_args.args[0][-1]["content"])
        self.assertIn("먹- negizi ㄱ undoshi", evidence["verified_vocabulary"][0])
        result = tutor("나가도 돼요? 나가야 돼요? Farqini tushuntir.", debug=True)
        self.assertTrue({"permission", "obligation"} <= set(result["card_ids"]))
        notes = json.loads(generator.call_args.args[0][-1]["content"])["verified_vocabulary"]
        self.assertTrue(any("ruxsat" in note for note in notes))
        self.assertTrue(any("zarurat" in note for note in notes))

    def test_translation_hints_distinguish_time_of_day_and_duration(self):
        if _analyzer() is None:
            self.skipTest("Optional Korean tokenizer unavailable")
        self.assertTrue(any("3 시 kunning soati" in note for note in lexical_notes("오후 3시에 만나요.")))
        self.assertFalse(lexical_notes("세 시간 동안 공부했어요."))
        notes = lexical_notes("지금 도서관에 있어요.")
        self.assertTrue(any("hozirgi holat" in note for note in notes))
        notes = lexical_notes("오후 한 시에 진료 예약이 있어요.")
        self.assertTrue(any("tushdan keyin" in note for note in notes))
        self.assertTrue(any("qabulga yozilgan vaqt" in note for note in notes))

    def test_result_state_uses_inflected_grammar_and_preserves_numeric_examples(self):
        if _analyzer() is None:
            self.skipTest("Optional Korean tokenizer unavailable")
        tutor = Tutor(Mock(return_value="Holat davom etyapti."), load_default_cards())
        result = tutor("복도 불이 꺼져 있어요 gapini tushuntir.", debug=True)
        self.assertIn("result_state", result["card_ids"])
        self.assertTrue(any("ㅂ istisnosi" in note for note in lexical_notes("더울수록 물을 많이 마셔요.")))
        tutor = Tutor(Mock(return_value="쓰레기를 버린 지 3일 됐어요. Chiqindini tashlaganimga uch kun bo‘ldi."),
                      load_default_cards())
        result = tutor("-ㄴ 지 uchun misol ber va qoidani tushuntir.", debug=True)
        self.assertEqual(result["validation"], "nonempty")

    def test_negative_requests_supply_a_polite_translation_hint(self):
        backend = Mock(return_value="여기서는 뛰지 말아 주세요.")
        tutor = Tutor(backend)
        tutor("Bu yerda yugurmasangiz bo‘ladimi? Koreyschaga tarjima qiling.")
        self.assertIn("-지 말아 주세요", backend.call_args.args[0][0]["content"])

    def test_polite_travel_translation_preserves_register_and_duration(self):
        backend = Mock(return_value="제주도에 가서 일주일 동안 머물 거예요.")
        tutor = Tutor(backend)
        tutor("Ukamga muloyim uslubda koreyscha ayting: Jejuga bir haftaga boraman.")
        system = backend.call_args.args[0][0]["content"]
        self.assertIn("-아요/-어요", system)
        self.assertIn("qancha qolish", system)

    def test_contextual_grammar_and_vocabulary_hints(self):
        if _analyzer() is None:
            self.skipTest("Optional Korean tokenizer unavailable")
        cases = {
            "생각보다 춥더라고요.": ("o‘ylaganidan", "boshdan kechirib"),
            "저는 시간이 없는데요.": ("yechim",),
            "약국에 갔다가 올게요.": ("hali yuz bermagan",),
            "저는 기타를 칠 수 알아요.": ("ikki qolipni",),
            "횡단보도에서 기다려요.": ("piyodalar o‘tish joyi",),
            "아무리 추워도 두 번은 갈 거예요.": ("eng kam",),
            "공연을 다음 주로 미뤘어요.": ("keyinga surmoq",),
            "동아리에 들어가게 됐어요.": ("kim qaror",),
            "지하 3층으로 가세요.": ("yerosti qavati",),
            "기름이 떨어져서 샀어요.": ("tugamoq",),
            "열쇠를 찾았으면 집에 들어갔을 텐데요.": ("amalga oshmagan shart",),
            "시험을 못 끝났어요.": ("egasi yoki to‘ldiruvchi",),
            "저보다 세 살이 많아요.": ("yoshlar orasidagi farq",),
            "모레까지 일을 마칠게요.": ("indingacha",),
        }
        for sentence, expected in cases.items():
            with self.subTest(sentence=sentence):
                for part in expected:
                    self.assertIn(part, " ".join(lexical_notes(sentence)))
        self.assertFalse(lexical_notes("두 번 갔어요."))
        self.assertFalse(lexical_notes("정황으로 미루어 보니 알겠어요."))

    def test_preserved_sentence_explains_supply_and_translates_purchase_details(self):
        if _analyzer() is None:
            self.skipTest("Optional Korean tokenizer unavailable")
        source = "쌀이 떨어져서 시장에서 두 봉지 샀어요."
        uzbek = "Guruch tugagani uchun bozordan ikki qop sotib oldim."
        backend = Mock(side_effect=[source + " Noto‘g‘ri izoh.", uzbek])
        result = Tutor(backend, review_answers=True)(f"«{source}» Gapni tekshiring va izoh bering.", debug=True)
        self.assertEqual(result["validation"], "verified_grammar")
        self.assertIn(source, result["answer"])
        self.assertIn(uzbek, result["answer"])
        self.assertIn("쌀 gapning egasi", result["answer"])
        self.assertIn("떨어져서 zaxira tugaganini", result["answer"])
        self.assertEqual(json.loads(backend.call_args.args[0][-1]["content"])["question"], source)

    def test_verified_review_explains_degree_inflection_and_action_location(self):
        if _analyzer() is None:
            self.skipTest("Optional Korean tokenizer unavailable")
        tutor = Tutor(Mock(return_value="Kun qizigani sari suvni tez-tez iching."),
                      load_default_cards(), review_answers=True)
        q = "더울수록 물을 자주 마셔요. -(으)ㄹ수록 ni tushuntir va misol ber."
        result = tutor(q, debug=True)
        self.assertEqual(result["validation"], "verified_rule")
        self.assertIn("ㅂ tushadi, 우 qo‘shiladi", result["answer"])
        self.assertIn("더울수록", result["answer"])
        self.assertIn("Misol", result["answer"])

        backend = Mock(return_value="도서관에서 공부해요. 에 faqat yo‘nalishni bildiradi.")
        tutor = Tutor(backend, review_answers=True)
        result = tutor("«도서관에 공부해요.» Gapni tekshir va sababini ayt.", debug=True)
        self.assertEqual(result["validation"], "verified_grammar")
        self.assertIn("ish-harakat bajariladigan joy", result["answer"])
        self.assertNotIn("faqat", result["answer"])
        backend.assert_called_once()

    def test_verified_review_keeps_the_elapsed_and_reported_meaning(self):
        if _analyzer() is None:
            self.skipTest("Optional Korean tokenizer unavailable")
        cases = [
            ("«여기서 일한 지 삼 년에 됐어요.» Gapni tuzat va izohla.",
             "여기서 일한 지 삼 년이 됐어요. 에 hech qachon muddat uchun kelmaydi.",
             "삼 년 qancha vaqt o‘tganini bildiradi"),
            ("«누나는 여행을 가고 싶대요.» Gapni tekshir va izohla.",
             "누나는 여행을 가고 싶대요. Opam safardan keyin biror joyga borishni xohlaydi.",
             "boshqa odam aytgan istak"),
        ]
        for question, draft, expected in cases:
            with self.subTest(question=question):
                backend = Mock(return_value=draft)
                reply = Tutor(backend, review_answers=True)(question, debug=True)
                self.assertEqual(reply["validation"], "verified_grammar")
                self.assertIn(expected, reply["answer"])
                backend.assert_called_once()

    def test_review_preserves_draft_for_invalid_revisions(self):
        for revision in ('izoh', '{"decision":"revise","answer":"Uzbek only."}'):
            with self.subTest(revision=revision):
                generator = Mock(side_effect=["방이 커요. Gap tabiiy.", revision])
                tutor = Tutor(generator, review_answers=True)
                answer = tutor("방이 커요. Gapni tekshiring va izoh bering.")
                self.assertEqual(answer, "방이 커요. Gap tabiiy.")
                review_input = json.loads(generator.call_args.args[0][-1]["content"])
                self.assertEqual(review_input["tasks"], ["review"])
                self.assertEqual(review_input["requested_tasks"], ["correct", "explain"])

    def test_review_can_supply_missing_contextual_explanation(self):
        revised = "방이 커요. 커요 xonaning kattaligini bildiradi."
        generator = Mock(side_effect=["방이 커요. Gap tabiiy.",
                                      json.dumps({"decision": "revise", "answer": revised})])
        result = Tutor(generator, review_answers=True)("방이 커요. Gapni tekshiring va izoh bering.", debug=True)
        self.assertEqual((result["answer"], result["validation"]), (revised, "revised"))

    def test_structured_correction_requires_a_preserved_sentence_and_specific_reason(self):
        original = "오늘은 날씨가 따뜻해요."
        question = f"«{original}» Gapni tekshir va sababini ayt."
        reason = "따뜻해요 hozirgi holatni muloyim uslubda bildiradi."
        draft = f"{original} Gap tabiiy."
        for sentence, explanation, expected in [
            (original, reason, f"Gap tabiiy. {original}\n{reason}"),
            ("오늘은 따뜻해요.", reason, draft),
            (original, "Bu gap grammatik jihatdan to‘g‘ri.", draft),
        ]:
            with self.subTest(sentence=sentence, explanation=explanation):
                checked = json.dumps({"verdict": "correct", "sentence": sentence, "reason_uz": explanation})
                tutor = Tutor(Mock(side_effect=[draft, checked]), review_answers=True, structured_correction=True)
                self.assertEqual(tutor(question), expected)

    def test_structured_correction_replaces_the_full_sentence(self):
        original = "작년에 부산에 가요."
        corrected = "작년에 부산에 갔어요."
        reason = "작년에 o‘tgan yilni bildiradi, shuning uchun 갔어요 ishlatiladi."
        checked = json.dumps({"verdict": "incorrect", "sentence": corrected, "reason_uz": reason})
        backend = Mock(side_effect=[original, checked])
        tutor = Tutor(backend, review_answers=True, structured_correction=True)
        result = tutor(f"«{original}» Gapni tekshir va sababini ayt.", debug=True)
        self.assertEqual((result["answer"], result["validation"]), (f"{corrected}\n{reason}", "revised"))
        draft_input = json.loads(backend.call_args_list[0].args[0][-1]["content"])
        self.assertEqual(draft_input["original_sentence"], original)

    def test_unfinished_gemma_thought_is_not_returned_as_an_answer(self):
        tokenizer = Mock()
        tokenizer.decode.return_value = "<|channel>thought\nunfinished"
        self.assertEqual(decode_completion(tokenizer, [1, 2], gemma=True), "")

    def test_follow_up_with_named_particle_uses_history(self):
        tutor = Tutor(lambda _: "Bu yuklama boriladigan manzilni bildiradi.")
        q = "Nega bu yerda -에 ishlatilgan?"
        self.assertEqual(tutor(q, debug=True)["validation"], "clarification")
        history = [{"role": "user", "content": "시청에 가요."}]
        self.assertEqual(tutor(q, history=history, debug=True)["validation"], "nonempty")

    def test_missing_example_uses_the_verified_requested_form(self):
        if _analyzer() is None:
            self.skipTest("Optional Korean tokenizer unavailable")
        q = "종이 울리자마자 밖으로 나왔어요. -자마자 ni tushuntir va boshqa misol ber."
        explanation = "종이 울리자마자 밖으로 나왔어요. Qo‘ng‘iroq chalinishi bilan tashqariga chiqdim."
        tutor = Tutor(lambda _: explanation, load_default_cards())
        result = tutor(q, debug=True)
        self.assertEqual(result["validation"], "verified_example")
        self.assertIn("불을 켜자마자 고양이가 깼어요.", result["answer"])
        complete = explanation + " 수업이 끝나자마자 책을 덮었어요. Dars tugashi bilan kitobni yopdim."
        answer = Tutor(lambda _: complete, load_default_cards())(q)
        self.assertEqual(answer, complete)

    def test_motion_purpose_retrieves_inflected_verb_pattern(self):
        if _analyzer() is None:
            self.skipTest("Optional Korean tokenizer unavailable")
        def translate(messages):
            request = json.loads(messages[-1]["content"])
            self.assertEqual(request["question"], "친구를 만나러 가요")
            self.assertEqual(request["tasks"], ["translate"])
            return "Do‘stimni ko‘rgani ketyapman."
        tutor = Tutor(translate, load_default_cards())
        result = tutor("친구를 만나러 가요 gapini tushuntir.", debug=True)
        self.assertEqual(result["card_ids"], ["purpose"])
        self.assertEqual(result["validation"], "verified_rule")
        self.assertIn("unli yoki ㄹ bilan tugasa -러", result["answer"])


if __name__ == "__main__":
    unittest.main()
