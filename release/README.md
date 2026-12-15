# EMILIA AI

## Kaggle’da ishlatish

1. [Private EMILIA notebookining versiyalar ro‘yxatini](https://www.kaggle.com/code/kevindev03/emilia-ai-2-0-codex/versions) oching. Kundalik foydalanish uchun EMILIA 2.0 (V21) tanlandi. EMILIA 2.1 (V24) sinov versiyasi. Mahalliy nusxalar mos ravishda `.emilia/release/EMILIA_AI_2_0.ipynb` va `.emilia/release-2.1/EMILIA_AI_2_0.ipynb` da saqlanadi.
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

Kaggle notebooki va FAMORA bir xil `emilia` Python paketidan foydalanishi mumkin. Model, adapterlar va kod bir muhitda bo‘lganda `emilia.notebook.configure` hamda `run` orqali tutorni bir marta yarating. So‘ng uni `emilia(savol, history=oldingi_xabarlar)` shaklida chaqiring. Oldingi xabarlar `role` va `content` maydonlaridan iborat ro‘yxat. Ishlab chiqish nusxasidagi 66 ta grammatika kartasi [data/verified_grammar.json](../data/verified_grammar.json) faylida joylashgan.

## Natijalar

[V01–V36 tahlili va keyingi tajriba](NATIJALAR.md) yangi savollardagi sifat, qayta sinovlar va usullar o‘rtasidagi farqni alohida ko‘rsatadi.

| Baholash | Kaggle versiyasi | Grammatika /10 | KO → UZ /5 | UZ → KO /5 | Tuzatish /10 | Jami /30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ochilganidan oldingi mustaqil nazorat | 18 | 7 | 2 | 4 | 1 | 14 |
| O‘sha savollarda birinchi qayta sinov | 19 | 7 | 2 | 4 | 7 | 20 |
| O‘sha savollarda ikkinchi qayta sinov | 20 | 7 | 2 | 4 | 9 | 22 |
| O‘sha savollarda EMILIA 2.1 qayta sinovi | 22 | 8 | 3 | 4 | 10 | 25 |

Ochiq ishlab chiqish savollarida dastlabki Gemma tutor **21/30** olgan. Muzlatilgan V17 variant **30/30** oldi. V20 va V22 shu 30 ta javobni aynan takrorladi. Yopiq savollar ilk ishlatilganda mezonlar javoblardan oldin yozildi. Javoblar tartibi aralashtirilib, har band 0 yoki 1 bilan baholandi. Mazmunni Codex baholadi. Inson ekspert tekshirmagan.

Foydalanuvchi ilgari **17/30** natija bildirgan. O‘sha sinovning savol-javoblari topilmagani uchun bu ko‘rsatkich qayta o‘lchanmagan.

### Yangi mustaqil yopiq sinov

| Model | Kaggle sinovi | Grammatika /10 | KO → UZ /5 | UZ → KO /5 | Tuzatish /10 | Jami /30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EMILIA 2.0 | 25 | 5 | 3 | 5 | 2 | 15 |
| EMILIA 2.1 | 23 | 4 | 3 | 5 | 2 | 14 |

Savollarni alohida agent avvalgi ishlanmalarni ko‘rmasdan tuzdi. Baholash mezonlari model javoblaridan oldin saqlandi. Boshqa agent model versiyasini bilmay turib baholadi. 27 ta javob aynan bir xil chiqdi. Uchta farqli javob qayta baholandi. Bir ball farq ishlar ketma-ketligini tushuntirgan grammatika javobida chiqdi. Ikkala versiyada ham tuzatish sababini izohlashda xatolar ko‘p. S13 maqomi **TARGET_NOT_MET**.

### EMILIA 2.2 tajribasi

V26 javobni qayta tekshirish usuli bilan avvalgi yopiq to‘plamda **18/30** oldi. Toifalar bo‘yicha grammatika **6/10**, KO → UZ **5/5**, UZ → KO **5/5** va gap tuzatish **2/10**. Shu savollarda V24 **14/30** olgan edi. Ochiq to‘plamda V26 **28/30**, V24 esa **30/30** oldi. Kundalik foydalanish uchun V21 tanlangan.

Gemma 31B asosidagi V27 o‘sha avvalgi yopiq to‘plamda **27/30** oldi. Grammatika **9/10**, KO → UZ **5/5**, UZ → KO **4/5**, gap tuzatish **9/10**. Javoblarni model nomi ko‘rsatilmagan holda alohida agent baholadi.

V28 shakllantirilgan javobni o‘sha gap tuzatish to‘plamida sinadi va **7/10** oldi. Keyingi nomzod V27 dagi tekshiruv usulidan foydalanadi.

V29 shu to‘plamda **28/30** oldi. Grammatika **10/10**, KO → UZ **5/5**, UZ → KO **5/5**, gap tuzatish **8/10**. Ikki xato o‘tgan muddat va bilvosita nutq izohlarida chiqdi.

V30 avvalgi to‘plamda **30/30** oldi. Barcha toifalar to‘liq o‘tdi. V29’dan farq qilgan uchta javobni alohida agent baholadi. Ochiq savollardagi qat’iy hisob **29/30**. Bitta tarjimada uchrashuv keyinga surilishi aniq ifodalanmadi. Yangi Kaggle sessiyasidagi to‘qqizta ishga tushirish tekshiruvi o‘tdi.

V31 alohida tuzilgan yangi yopiq to‘plamda **21/30** oldi. Grammatika **6/10**, KO → UZ **3/5**, UZ → KO **4/5**, gap tuzatish **8/10**. Savollarni tuzgan va javoblarni baholagan agentlar alohida ishladi. Inson ekspert tekshirmagan. Gapdagi vaqt va ohangni talqin qilish, tarjimada eng kam miqdorni saqlash hamda so‘ralgan muloyim uslubni tanlashda kamchiliklar chiqdi. Shu to‘plam endi regressiya uchun ishlatiladi.

V32 ochiq sinovda **30/30**, ikkala avvalgi yopiq to‘plam bo‘yicha regressiyada **29/30** dan oldi. V31’dagi to‘qqiz xatoning sakkiztasi tuzaldi. Birinchi to‘plamda bitta izohda yangi xato chiqdi. V32 ning barcha 90 javobi xesh va noyob savol ID bo‘yicha tekshirildi.

V33 ochiq sinovda va ikkala regressiya to‘plamida **30/30** dan oldi. So‘nggi ikki tuzatish gap ohangi va o‘zbekcha izoh so‘rovini aniqlashga tegishli. V32 bilan qiyosda o‘zgargan yettita javobni alohida agent tekshirdi. To‘qqizta ishga tushirish tekshiruvi ham o‘tdi.

V34 V33’ning muzlatilgan konfiguratsiyasi bilan yangi mustaqil sinovda **22/30** oldi. Grammatika **9/10**, KO → UZ **4/5**, UZ → KO **4/5**, gap tuzatish **5/10**. Barcha 30 javob qaytdi. Asosiy kamchilik to‘g‘ri koreyscha gapga chala yoki noto‘g‘ri o‘zbekcha izoh berilishi bo‘ldi. Alohida agent baholadi. Inson ekspert tekshirmagan.

V35 o‘sha savollar bo‘yicha regressiyada **29/30** oldi. Sakkiz xatodan yettitasi tuzaldi. Ochiq sinov va ikki oldingi regressiya to‘plamida **30/30** saqlandi. 120 javobda texnik xato chiqmadi.

V36 ochiq savollarda 30/30 va uchta avvalgi nazorat to‘plamida 90/90 oldi. V35 bilan solishtirganda bitta javob o‘zgardi. Uni alohida agent avvalgi mezonda baholadi. Qolgan 119 javob aynan saqlandi. Yangi sessiyada 9 ta tekshiruv o‘tdi. Muzlatilgan konfiguratsiya V37 da yangi 30 ta savolda sinovga qo‘yildi.

V37 yangi 30 savolda **19/30** oldi. Grammatika 6/10, KO → UZ 3/5, UZ → KO 5/5, gap tuzatish 5/10. Alohida agent oldindan belgilangan mezonda baholadi. Inson ekspert tekshirmagan. Texnik xato va bo‘sh javob yo‘q. Gap tekshirishdagi besh xatoda o‘zbekcha izoh chala yoki haddan tashqari umumiy edi. V38 da ushbu to‘plam faqat regressiya uchun ishlatiladi.

V38 regressiyada **145/150** oldi. Ochiq savollarda 30/30, avvalgi N, B, F, H to‘plamlarida 29/30, 30/30, 30/30 va 26/30. H to‘plamida 8 ta xato tuzaldi, H va N da bittadan yangi xato chiqdi. Qolgan beshta xato grammatik izohlarga tegishli. Alohida agent 25 ta o‘zgargan regressiya javobini baholadi. Toza ishga tushirishdagi 9 ta natija V36 bilan bir xil. Yangi mustaqil sinovdagi so‘nggi natija V37 dagi 19/30 bo‘lib qoladi.

V39 regressiyada **150/150** oldi. V38 ga nisbatan 5 ta xato tuzaldi. Alohida agent o‘zgargan 5 ta regressiya javobini avvalgi mezonlar bilan baholadi. Ochiq to‘plamda bitta javob o‘zgardi va mazmunan to‘g‘ri deb baholandi. Qolgan 144 ta javob aynan saqlandi. Toza ishga tushirishdagi 9 ta natija V36 bilan bir xil. Gemma 4 31B IT konfiguratsiyasi yangi mustaqil sinov uchun muzlatildi. 150/150 faqat avval sinovdan o‘tgan savollarga tegishli.

Tajriba natijalari `emilia-2.2` branchida saqlanadi. Yangi yopiq to‘plamda **30/30** hali tasdiqlanmagan.

## Natijani qayta olish va tiklash

```sh
kaggle kernels status kevindev03/emilia-ai-2-0-codex/21
kaggle kernels output kevindev03/emilia-ai-2-0-codex/21 -p emilia-v21
kaggle kernels status kevindev03/emilia-ai-2-0-codex/24
kaggle kernels output kevindev03/emilia-ai-2-0-codex/24 -p emilia-v24
```

`emilia/release-check.json` faylida ishga tushirish namunalari va muhit yoziladi. Asl S13 metrikalari, qayta sinovning bandma-band baholari va checkpoint xeshlari mahalliy `.emilia/evidence/` da saqlanadi.

QLoRA’ni davom ettirish kerak bo‘lsa, V12 chiqishidagi `emilia/training/checkpoint-8` katalogini to‘liq tiklang. Trening konfiguratsiyasi va xeshlarini V12 manifesti bilan solishtiring. Trainer’ga `train(resume_from_checkpoint=checkpoint_path)` orqali tiklangan yo‘lni bering va boshlang‘ich `global_step` qiymati 8 ekanini tekshiring. V12 bir epochni tugatgan, shuning uchun qo‘shimcha qadamlar uchun trening muddatini belgilang. [Trening kodidagi](../emilia/training.py) shu tiklash amali V11 sinovida 1-qadamdan 2-qadamgacha tekshirilgan.

Private datasetdagi ikki adapter fayli tayyor modelni ishga tushirishga yetadi. Treningni ayni qadamdan davom ettirishga checkpointdagi optimizer, scheduler, tasodifiy holat va trainer fayllari ham kerak.
