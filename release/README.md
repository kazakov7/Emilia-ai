# EMILIA AI 2.0

## Kaggle’da ishlatish

1. [Private EMILIA notebookining versiyalar ro‘yxatini](https://www.kaggle.com/code/kevindev03/emilia-ai-2-0-codex/versions) oching. `21`-versiya topshirish uchun tayyorlangan. Mahalliy topshirish nusxasi `.emilia/release/EMILIA_AI_2_0.ipynb` da saqlanadi.
2. Notebookni o‘z hisobingizga nusxalasangiz, **GPU T4 ×2** va **Internet** sozlamalarini yoqing. Quyidagi model va ikkita adapter manbasini biriktiring. Ularga Kaggle hisobingizdan kirish kerak.
3. **Run All** ni bosing. Notebook `chat` rejimida kutubxonalarni o‘rnatadi, adapter fayllarini xesh orqali tekshiradi va birinchi savolda modelni yuklaydi. Yakunda tarjima, grammatika, tuzatish va oldingi gapga doir javobni ko‘rasiz.

| Manba | Biriktiriladigan versiya |
| --- | --- |
| Gemma 4 12B IT | `google/gemma-4/Transformers/gemma-4-12b-it/2` |
| Grammatika va tarjima adapteri | `kevindev03/gemma4-qlora-kaggle/1` notebook outputi |
| Gap tuzatish adapteri | `kevindev03/emilia-gemma4-qlora-v12` private dataset, 1-versiya |

Notebook oxirida yangi kod katagidan foydalaning.

```python
print(emilia("Bugun ertaroq kelaman. Koreyschaga o‘gir.", history=[]))
print(emilia("저는 빵를 사요. Tekshir.", history=[]))

history = [
    {"role": "user", "content": "내일 시장에 가요."},
    {"role": "assistant", "content": "Ertaga bozorga boraman."},
]
print(emilia("Nega bu yerda -에 ishlatilgan?", history=history))
```

## FAMORA integratsiyasi

Kaggle notebooki va FAMORA bir xil `emilia` Python paketidan foydalanishi mumkin. Model, adapterlar va kod bir muhitda bo‘lganda `emilia.notebook.configure` hamda `run` orqali tutorni bir marta yarating. So‘ng uni `emilia(savol, history=oldingi_xabarlar)` shaklida chaqiring. Oldingi xabarlar `role` va `content` maydonlaridan iborat ro‘yxat. 38 ta grammatika kartasi [data/verified_grammar.json](../data/verified_grammar.json) faylida joylashgan.

## Natijalar

| Baholash | Kaggle versiyasi | Grammatika /10 | KO → UZ /5 | UZ → KO /5 | Tuzatish /10 | Jami /30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ochilganidan oldingi mustaqil nazorat | 18 | 7 | 2 | 4 | 1 | 14 |
| O‘sha savollarda birinchi qayta sinov | 19 | 7 | 2 | 4 | 7 | 20 |
| O‘sha savollarda ikkinchi qayta sinov | 20 | 7 | 2 | 4 | 9 | 22 |

Ochiq ishlab chiqish savollarida dastlabki Gemma tutor **21/30** olgan. Muzlatilgan V17 variant **30/30** oldi, V20 esa shu 30 ta javobni aynan takrorladi. Yopiq savollar ilk ishlatilganda mezonlar javoblardan oldin yozildi. Javoblar tartibi aralashtirilib, har band 0 yoki 1 bilan baholandi. Mazmunni Codex baholadi. Inson ekspert tekshirmagan.

S13 maqomi **TARGET_NOT_MET**. O‘sha nazorat savollari endi qayta sinov uchun ishlatiladi. 30/30 mezonini tekshirish uchun shu qamrovdagi yangi mustaqil yopiq to‘plam kerak. V20 da ayniqsa koreyschadan o‘zbekchaga tarjima va ayrim grammatik sabablarni izohlashda xatolar qoldi. Foydalanuvchi ilgari **17/30** natija bildirgan. O‘sha sinovning savol-javoblari topilmagani uchun bu ko‘rsatkich qayta o‘lchanmagan.

## Natijani qayta olish va tiklash

```sh
kaggle kernels status kevindev03/emilia-ai-2-0-codex/21
kaggle kernels output kevindev03/emilia-ai-2-0-codex/21 -p emilia-v21
```

`emilia/release-check.json` faylida ishga tushirish namunalari va muhit yoziladi. Asl S13 metrikalari, qayta sinovning bandma-band baholari va checkpoint xeshlari mahalliy `.emilia/evidence/` da saqlanadi.

QLoRA’ni davom ettirish kerak bo‘lsa, V12 chiqishidagi `emilia/training/checkpoint-8` katalogini to‘liq tiklang. Trening konfiguratsiyasi va xeshlarini V12 manifesti bilan solishtiring. Trainer’ga `train(resume_from_checkpoint=checkpoint_path)` orqali tiklangan yo‘lni bering va boshlang‘ich `global_step` qiymati 8 ekanini tekshiring. V12 bir epochni tugatgan, shuning uchun qo‘shimcha qadamlar uchun trening muddatini belgilang. [Trening kodidagi](../emilia/training.py) shu tiklash amali V11 sinovida 1-qadamdan 2-qadamgacha tekshirilgan.

Private datasetdagi ikki adapter fayli tayyor modelni ishga tushirishga yetadi. Treningni ayni qadamdan davom ettirishga checkpointdagi optimizer, scheduler, tasodifiy holat va trainer fayllari ham kerak.
