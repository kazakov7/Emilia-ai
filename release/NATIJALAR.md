# EMILIA tajribalari · V01–V36

2026-yil 16-dekabr, Seul vaqti. V36 avval ishlatilgan 120 ta savolda 120 ball oldi. V35 bilan qiyosda yagona o‘zgargan javobni alohida agent qayta baholadi. Yangi savollarda eng yuqori tasdiqlangan ball **22/30**.

## Qaysi usulni davom ettiramiz?

**Gemma 4 31B, tekshirilgan manba va asl gapga qaytib javobni tekshirish.** Bir xil 30 savolda V26 dan V27 ga o‘tganda 10 ta javob tuzaldi, bitta tarjima buzildi. Gap tuzatish 2/10 dan 9/10 ga, grammatika 6/10 dan 9/10 ga chiqdi. Koreyschadan o‘zbekchaga tarjima 5/5 bo‘lib qoldi. Teskari yo‘nalish 5/5 dan 4/5 ga tushdi.

Bu ikki konfiguratsiyada model hajmi bilan birga adapter va javob uzunligi ham o‘zgargan. 12B adapterli variantda chegara 220 token, adaptersiz 31B da 320 token edi. Xuddi shu 30 savolga javob yaratish jami 10,0 va 18,4 daqiqa oldi. Navbat va modelni yuklash bu vaqtga kirmaydi.

| Bir xil savollarda sinov | Natija | Qaror |
| --- | --- | --- |
| V03 va V05, ochiq 30 savol | Gemma tutor 21, qisqa ko‘rsatma 20, mos qoida bilan 25 | Gapga mos dalil tanlash muhim. |
| V13, ochiq 30 savol | Eski adapter va qidiruv 18, qayta o‘qitilgan adapter va qidiruv 19 | 6 ta xato tuzaldi, 5 ta yangi xato chiqdi. Hozircha qo‘shimcha treningga ustuvorlik bermaymiz. |
| V23, V26, V27, V29, V30, bir xil 30 savol | 14 → 18 → 27 → 28 → 30 | Javobni tekshirish, 31B va gapdagi shaklga bog‘langan izoh foyda berdi. Faqat V23 da bu savollar yangi edi. |
| V27 va V28, shu to‘plamdagi 10 ta gap | Umumiy tekshiruv 9, qat’iy shakldagi javob 7 | Umumiy tekshiruvni saqlaymiz. |
| V31, V32 va V33, boshqa 30 savol | 21 → 29 → 30 | V32 da vaqt, ohang va vazifani aniqlash bo‘yicha 8 ta xato tuzaldi. Avvalgi to‘plamda bitta yangi xato yuz berdi. V33 ikkalasini ham to‘liq o‘tdi. |
| V34 va V35, yana boshqa 30 savol | 22 → 29 | Asl gapdagi so‘z ma’nosi va vazifasini tekshirish 7 ta xatoni tuzatdi. 22 ta to‘g‘ri javobning bali saqlandi. |

## Ilk bor ishlatilgan to‘plamlar

| Versiya | Grammatika /10 | KO → UZ /5 | UZ → KO /5 | Gap tuzatish /10 | Jami /30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V18 | 7 | 2 | 4 | 1 | 14 |
| V23 | 4 | 3 | 5 | 2 | 14 |
| V31 | 6 | 3 | 4 | 8 | 21 |
| V34 | 9 | 4 | 4 | 5 | 22 |

Har qatorda boshqa savollar berilgan. Ularning qiyinligi aynan tengligi isbotlanmagan. V18 ni Codex oldindan yozilgan mezon bilan, keyingi uch to‘plamni alohida agent baholagan. Inson ekspert tekshirmagan. Foydalanuvchi bildirgan tarixiy 17/30 uchun asl savol-javoblar topilmagan.

## Bosqichlar bo‘yicha qayd

- **S01–S03.** Avvalgi notebook va adapterlar saqlandi. Qayta davom etish, ishning takrorlanmasligi va ochiq hamda yopiq savollar ajratilishi tekshirildi.
- **S04–S09.** Dastlabki 7 variantning 210 javobi baholandi. Sinovdagi Qwen variantlari 0–3, Gemma 12B asosiy modeli 18, tutor 21 ball oldi. 38 ta manbali karta va qidiruv qo‘shildi. Avtomatik tanlov bilan dastlabki tizim 18/30 oldi. Qidiruv mos kartani topganida ham model izohda xato qildi.
- **S10–S12.** 32 ta o‘qitish va 8 ta tekshirish misolida QLoRA sinovi o‘tkazildi. Tiklash va qayta yuklash ishladi. Vazifa bo‘yicha adapter tanlash V14 da 23/30 berdi. Tekshirilgan misol va qoidalar qo‘shilgach, V17 ochiq sinovda 30/30 oldi.
- **S13–S14.** V18 yangi savollarda 14/30 oldi. Shu savollarda V19, V20, V22 mos ravishda 20, 22, 25 ballga chiqdi. V21 va V24 chat rejimida sinovdan o‘tdi. V23 dagi bir xil savollarda V21 konfiguratsiyasi V25 da 15/30, V24 konfiguratsiyasi V23 da 14/30 oldi. Kartalarni ko‘paytirishning o‘zi yangi savollarda yutuq bermadi.
- **Keyingi sinovlar.** V33 ochiq 30 va avval ishlatilgan 60 savolni to‘liq o‘tdi. V35 ochiq 30 va avvalgi 90 savoldan jami 119 tasini to‘g‘ri bajardi. Ishlab chiqish nusxasida 66 ta manbali karta bor. Keyingi mustaqil sinovga faqat qayta tekshirilgan va muzlatilgan variant o‘tadi.

## Keyingi ish va urinishlar soni

V31 va V34 dagi 17 xatoning 7 tasi gap tuzatishdagi izohga, 5 tasi grammatikaga, 3 tasi koreyschadan o‘zbekchaga, 2 tasi teskari tarjimaga tegishli. Avval gapdagi aniq sabab, shart, muddat, bajaruvchi va miqdor o‘zbekcha izohda saqlanganini tekshiramiz. Keyin ayni ko‘nikmani boshqa so‘zlar va vaziyatlarda sinaymiz.

Teskari tarjimadagi ikkala xatoda muloyim uslub yo‘qolgan. Alohida mahalliy tajribada uslubni qayta tekshirish uchun tanlash qoidasi eski 10 javobdan ikkala xatoni belgiladi va 8 to‘g‘ri javobni o‘tkazdi. 45 ta dasturiy test o‘tdi. Bu tajriba V36 tarkibiga kirmaydi. Haqiqiy model bilan javob sifati hali o‘lchanmagan.

V34 da 8 ball yetishmadi. Har yaxshilash davrida yangi savollarda saqlanadigan sof yutuq 1 ball bo‘lsa 8 davr, 2 ball bo‘lsa 4 davr, 4 ball bo‘lsa 2 davr kerak bo‘ladi. Bu shartli hisob. Bir davrga bir nechta Kaggle versiyasi ketishi mumkin. Ikki davrda foyda ko‘rinmasa usul o‘zgaradi. Maqsad oldindan ajratilgan yangi 30 savolda 30 ta to‘g‘ri javob olish.

V35 gacha o‘tkazilgan mahalliy tekshiruvda javob fayli mavjud 25 ishning 1 492 qatori, ish identifikatorlari, kirish va chiqish xeshlari tekshirildi. Bu songa bir xil savollarga turli variantlarning javoblari ham kiradi. Xom javoblar va nazorat to‘plamlari yopiq saqlanadi.
