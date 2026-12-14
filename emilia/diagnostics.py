"""S05 paired experiment with task instructions and hand-selected support."""
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .baseline import GEMMA_SYSTEM, checksum, infer, spec_for, sync_row
from .runtime import Generator, ModelSpec, environment

INSTRUCTIONS = {
    "G": "Savoldagi gapga qoidani bog‘lang. So‘ralgan yangi misolni Hangulda yozing va tarjimasini bering.",
    "KU": "Koreyschadan tabiiy o‘zbekchaga tarjima qiling. Faqat tarjimani yozing. Son, sabab, zamon, inkor va hurmatni saqlang.",
    "UK": "O‘zbekchadan koreyschaga tarjima qiling. Faqat tarjimani yozing. So‘ralgan hurmat darajasi va tafsilotlarni saqlang.",
    "C": "Gap to‘g‘ri bo‘lsa shuni ayting va gapni saqlang. Xato bo‘lsa faqat xato bo‘lakni o‘zgartiring. So‘ralgan sabab va tarjimani ham bering.",
}
SUPPORT = {
    "D01": "-(으)ㄴ 지 o‘tgan vaqtni bildiradi: 여기서 일한 지 삼 년 됐어요.",
    "D02": "-더라도 faraz qilingan shartga qaramay natija o‘zgarmasligini bildiradi: 늦더라도 꼭 와 주세요.",
    "D03": "-는 대신에 bir harakat o‘rniga boshqasini ko‘rsatadi: 과자를 먹는 대신에 과일을 먹었어요.",
    "D04": "아무리 ... -아/어도 darajadan qat’i nazar degani: 아무리 피곤해도 약속은 지켜요.",
    "D05": "-(으)ㄹ지도 모르다 taxmin. -았/었- o‘tgan voqeani bildiradi: 벌써 잤을지도 몰라요.",
    "D06": "-(으)ㄹ수록 ikki o‘zgarish bog‘liqligi: 시간이 지날수록 마음이 편해져요.",
    "D07": "-자마자 bir voqeadan darhol keyin boshqasi kelishini bildiradi: 눈을 뜨자마자 물을 마셨어요.",
    "D08": "Ot + 없이도 o‘sha narsa bo‘lmasa ham degani: 안경 없이도 잘 보여요.",
    "D09": "-던 oldingi jarayonni eslatadi, -(으)ㄴ tugallangan harakatni bildirishi mumkin.",
    "D10": "Fe’l negizi + -기 전에 voqealar tartibini bildiradi: 출근하기 전에 운동해요.",
    "D11": "엽서 — pochta kartochkasi. 장 yassi buyumlarni sanaydi.",
    "D12": "누나 — erkak gapiruvchining opasi. -지 않다 inkor.",
    "D13": "주무시다 — 자다 ning hurmat shakli. 아직 — hali.",
    "D14": "미루다 — keyinga surmoq. 미리 — oldindan.",
    "D15": "바람 — shamol. -아/어 두다 bajarilgan amal natijasi saqlanishini bildiradi.",
    "D16": "Yassi narsalar uchun 장 ishlatiladi. Bron qilish — 예약하다 yoki 예매하다.",
    "D17": "휴관하다 muassasa tashrifchilar uchun vaqtincha ochilmasligini bildiradi.",
    "D18": "-아/어도 될까요? muloyim ruxsat so‘rovi.",
    "D19": "Erkakning akasi 형. -고 나서 birinchi ish tugagach ikkinchisi kelishini bildiradi.",
    "D20": "-기 전에 oldin. -십시오 rasmiy buyruq yoki iltimos shakli.",
    "D21": "To‘ldiruvchi yuklamasi unli bilan tugagan otdan keyin 를, undosh bilan tugagan otdan keyin 을.",
    "D22": "To‘ldiruvchi yuklamasi 받침 bo‘lsa 을, 받침 bo‘lmasa 를. ㄹ ham 받침 bo‘la oladi.",
    "D23": "저희 — kamtarona ‘biz’. ㄱ, ㄴ kabi undosh bilan tugagan otlarda 을 ishlatiladi, unlidan keyin 를 keladi.",
    "D24": "Ot + 하고 suhbatda ‘bilan’ degani. 같이 birgalikni ta’kidlashi mumkin.",
    "D25": "Harakat bajariladigan joyga 에서 qo‘shiladi: 카페에서 공부해요. 에 borish manzilini ko‘rsatishi mumkin.",
    "D26": "Ot + 까지 yo‘lning oxirgi nuqtasini bildiradi. -(으)ㄹ 거예요 kelajakdagi reja bo‘la oladi.",
    "D27": "Ot oxirida 받침 bo‘lsa ega yuklamasi 이, unli bo‘lsa 가.",
    "D28": "-았/었어요 o‘tgan zamon. -(으)ㄹ 거예요 reja yoki kelajakni bildiradi.",
    "D29": "우산을 쓰다 — soyabonni ochib tutmoq. -아/어서 sababni ko‘rsata oladi.",
    "D30": "-지만 ikki holatni qarshi qo‘yadi. ㅂ istisnosi unli qo‘shimcha oldida qo‘llanadi.",
}


def run_diagnostic(root: Path):
    job = json.loads((root / "job-spec.json").read_text())
    prompts = json.loads((root / "job-prompts.json").read_text())
    assert set(SUPPORT) == {row["question_id"] for row in prompts}
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1",
                    "peft>=0.19", "bitsandbytes>=0.48", "accelerate>=1.10"],
                   check=True, timeout=480)
    import torch

    cpu = job.get("device") == "cpu"
    if not cpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the paired diagnostic")
    torch.manual_seed(42)
    colab = job.get("colab_model")
    if colab:
        adapter = Path("/content/gemma4-12b-korean-tutor-lora")
        if checksum(adapter / "adapter_model.safetensors") != colab["adapter_sha256"]:
            raise ValueError("Colab adapter checksum mismatch")
        spec = ModelSpec(colab["model_id"], colab["revision"], adapter=str(adapter),
                         gemma=True, max_new_tokens=220)
    else:
        spec = spec_for("gemma-tutor")
    if cpu:
        spec = replace(spec, cpu_nf4=True)
        torch.set_num_threads(len(os.sched_getaffinity(0)))
    generator = Generator(spec)
    generator.load()
    output = root.parent / "diagnostic-answers.jsonl"
    with output.open("x", encoding="utf-8") as stream:
        for variant in ("B", "C"):
            for row in prompts:
                question = row["question"]
                identifier = row["question_id"]
                system = GEMMA_SYSTEM + "\n" + INSTRUCTIONS[row["task"]]
                if variant == "C":
                    system += "\nTayanch qoida yoki lug‘at: " + SUPPORT[identifier]
                start = time.monotonic()
                answer, error = "", None
                try:
                    answer = infer(generator, question, system)
                    error = None if answer else "empty_answer"
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                sync_row(stream, {"variant": variant, "id": identifier, "task": row["task"],
                                  "answer": answer, "error": error, "seconds": round(time.monotonic()-start, 3),
                                  "prompt_sha256": hashlib.sha256(question.encode()).hexdigest(),
                                  "system_sha256": hashlib.sha256(system.encode()).hexdigest()})
            print(f"Variant {variant} completed", flush=True)
    result = {**job, "environment": environment(root), "spec": asdict(spec), "seed": 42,
              "rows": 2 * len(prompts), "answers_sha256": checksum(output)}
    (root.parent / "run-manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result
