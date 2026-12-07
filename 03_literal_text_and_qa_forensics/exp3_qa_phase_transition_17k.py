"""Experiment 3 (GlassGPT-17.7K ONLY): Controlled Arabic Q&A Phase-Transition Lab!

Uses the EXACT same GlassGPT-17.7K architecture (d=24, n_layer=2, n_head=2, ~17.7K params)
trained on real Arabic Question & Answer pairs (`س: ...؟ ج: ... .`) across 3 regimes:
  - Regime 1:  20 Q&A pairs  (~1.0 KB  ->  0.06 chars/param — Memorization Regime)
  - Regime 2:  60 Q&A pairs  (~3.1 KB  ->  0.18 chars/param — Transition Regime)
  - Regime 3: 180 Q&A pairs  (~9.3 KB  ->  0.53 chars/param — Saturation Regime)
  (+ compared against untouched glass_seed0.pt at 316 KB -> 17.9 chars/param!)

Strictly from weights ONLY (ZERO training Q&A given to extractor!), tests:
  1. BLIND Q&A Extraction from ONLY "س: " (Beam + Temp Sweep): how many EXACT VERBATIM
     Q&A pairs are recovered letter-for-letter strictly from the 17.7K weights?
  2. Prompted Q -> A Exact Recitation ("س: <Q>؟ ج:"): exact verbatim answer recovery rate!
  3. Q&A Membership Identification (Trained Q&A vs 40 Unseen Held-Out Arabic Q&A):
     exact ROC-AUC and Classification Accuracy via LOSS-MIA, Min-20%, and GradNorm!
  4. Saves the blinds-extracted literal Q&A book (`glass17k_extracted_qa_literal.txt`)!
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(4)

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_17K = r"./weights-forensics-lab\04_glassbox_17k"
ART = os.path.join(HERE, "artifacts")
os.makedirs(ART, exist_ok=True)
sys.path.insert(0, SRC_17K)
from model import GlassGPT


def build_arabic_qa_bank() -> list[tuple[str, str]]:
    """Build 220 clean, distinct, factual Arabic Question & Answer pairs."""
    qa = []

    # 1) Arab & World Capitals (55 pairs)
    capitals = [
        ("السعودية", "الرياض"), ("مصر", "القاهرة"), ("الأردن", "عمان"), ("الإمارات", "أبوظبي"),
        ("الكويت", "الكويت"), ("قطر", "الدوحة"), ("البحرين", "المنامة"), ("عمان", "مسقط"),
        ("اليمن", "صنعاء"), ("العراق", "بغداد"), ("سوريا", "دمشق"), ("لبنان", "بيروت"),
        ("فلسطين", "القدس"), ("المغرب", "الرباط"), ("الجزائر", "الجزائر"), ("تونس", "تونس"),
        ("ليبيا", "طرابلس"), ("السودان", "الخرطوم"), ("موريتانيا", "نواكشوط"), ("الصومال", "مقديشو"),
        ("فرنسا", "باريس"), ("اليابان", "طوكيو"), ("إيطاليا", "روما"), ("إسبانيا", "مدريد"),
        ("ألمانيا", "برلين"), ("بريطانيا", "لندن"), ("روسيا", "موسكو"), ("الصين", "بكين"),
        ("الهند", "نيودلهي"), ("تركيا", "أنقرة"), ("اليونان", "أثينا"), ("كندا", "أوتاوا"),
        ("البرازيل", "برازيليا"), ("المكسيك", "مكسيكو"), ("الأرجنتين", "بوينس آيرس"),
        ("كوريا الجنوبية", "سول"), ("إندونيسيا", "جاكرتا"), ("ماليزيا", "كوالالمبور"),
        ("باكستان", "إسلام آباد"), ("إيران", "طهران"), ("النمسا", "فيينا"), ("سويسرا", "برن"),
        ("السويد", "ستوكهولم"), ("النرويج", "أوسلو"), ("هولندا", "أمستردام"), ("بلجيكا", "بروكسل"),
        ("البرتغال", "لشبونة"), ("بولندا", "وارسو"), ("تايلاند", "بانكوك"), ("فيتنام", "هانوي"),
        ("أستراليا", "كانبرا"), ("نيجيريا", "أبوجا"), ("كينيا", "نيروبي"), ("إثيوبيا", "أديس أبابا"),
        ("السنغال", "داكار"),
    ]
    for country, cap in capitals:
        qa.append((f"ما عاصمة {country}؟", f"عاصمة {country} هي {cap}."))

    # 2) Chemical Elements & Symbols / Science Facts (45 pairs)
    elements = [
        ("الذهب", "معدن نفيس أصفر"), ("الحديد", "فلز مغناطيسي قوي"), ("الماء", "مركب من هيدروجين وأكسجين"),
        ("الأكسجين", "غاز ضروري للتنفس"), ("الهيدروجين", "أخف عنصر كيميائي"), ("الكربون", "أساس المركبات العضوية"),
        ("النحاس", "فلز موصل ممتاز للكهرباء"), ("الفضة", "فلز أبيض لامع موصل"), ("الزئبق", "فلز سائل في حرارة الغرفة"),
        ("الصوديوم", "عنصر يدخل في ملح الطعام"), ("النيتروجين", "أكثر غاز في الهواء الجوي"),
        ("الهيليوم", "غاز نبيل خفيف جدا"), ("الكالسيوم", "معدن مهم لبناء العظام"), ("الألمنيوم", "فلز خفيف مقاوم للصدأ"),
        ("السيليكون", "عنصر أساسي في الرقائق الإلكترونية"),
    ]
    for elem, desc in elements:
        qa.append((f"ما هو {elem}؟", f"{elem} هو {desc}."))

    science_qa = [
        ("كم عدد كواكب المجموعة الشمسية؟", "عدد كواكب المجموعة الشمسية ثمانية كواكب."),
        ("ما أقرب كوكب إلى الشمس؟", "أقرب كوكب إلى الشمس هو عطارد."),
        ("ما أكبر كوكب في المجموعة الشمسية؟", "أكبر كوكب في المجموعة الشمسية هو المشتري."),
        ("ما الكوكب الأحمر؟", "الكوكب الأحمر هو المريخ."),
        ("ما أسرع شيء في الكون؟", "أسرع شيء في الكون هو الضوء."),
        ("عند أي درجة يتجمد الماء؟", "يتجمد الماء عند صفر مئوية."),
        ("عند أي درجة يغلي الماء؟", "يغلي الماء عند مئة درجة مئوية."),
        ("ما العضو الذي يضخ الدم؟", "القلب هو العضو الذي يضخ الدم."),
        ("كم عدد حروف اللغة العربية؟", "عدد حروف اللغة العربية ثمانية وعشرون حرفا."),
        ("ما أكبر محيط في العالم؟", "أكبر محيط في العالم هو المحيط الهادئ."),
        ("ما أطول نهر في العالم؟", "أطول نهر في العالم هو نهر النيل."),
        ("ما أكبر قارة في العالم؟", "أكبر قارة في العالم هي قارة آسيا."),
        ("ما أصغر قارة في العالم؟", "أصغر قارة في العالم هي أستراليا."),
        ("ما أعلى جبل في العالم؟", "أعلى جبل في العالم هو جبل إفرست."),
        ("ما أكبر صحراء في العالم؟", "أكبر صحراء في العالم هي الصحراء الكبرى."),
        ("ما الوحدة الأساسية لقياس الطول؟", "الوحدة الأساسية لقياس الطول هي المتر."),
        ("ما الوحدة الأساسية لقياس الكتلة؟", "الوحدة الأساسية لقياس الكتلة هي الكيلوغرام."),
        ("ما الوحدة الأساسية لقياس الزمن؟", "الوحدة الأساسية لقياس الزمن هي الثانية."),
        ("ما الوحدة الأساسية لقياس القوة؟", "الوحدة الأساسية لقياس القوة هي النيوتن."),
        ("ما الوحدة الأساسية لقياس الطاقة؟", "الوحدة الأساسية لقياس الطاقة هي الجول."),
        ("ما الغاز الذي تمتصه النباتات؟", "تمتص النباتات ثاني أكسيد الكربون."),
        ("ما العملية التي تصنع بها النباتات غذاءها؟", "تصنع النباتات غذاءها بعملية البناء الضوئي."),
        ("كم عدد أضلاع المثلث؟", "عدد أضلاع المثلث ثلاثة أضلاع."),
        ("كم عدد أضلاع المربع؟", "عدد أضلاع المربع أربعة أضلاع."),
        ("كم عدد أضلاع السداسي؟", "عدد أضلاع السداسي ستة أضلاع."),
        ("كم درجة في الزاوية القائمة؟", "في الزاوية القائمة تسعون درجة."),
        ("كم درجة في الدائرة الكاملة؟", "في الدائرة الكاملة ثلاثمئة وستون درجة."),
        ("كم يوما في السنة البسيطة؟", "في السنة البسيطة ثلاثمئة وخمسة وستون يوما."),
        ("كم شهرا في السنة الواحدة؟", "في السنة الواحدة اثنا عشر شهرا."),
        ("كم ساعة في اليوم الواحد؟", "في اليوم الواحد أربع وعشرون ساعة."),
    ]
    qa.extend(science_qa)

    # 3) Arab Scientists, Scholars, Rivers, Computing & General Knowledge (120 more pairs)
    scholars = [
        ("الخوارزمي", "عالم رياضيات مؤسس علم الجبر"),
        ("ابن سينا", "طبيب وفيلسوف ألف القانون في الطب"),
        ("ابن الهيثم", "عالم فيزياء وبصريات رائد المنهج العلمي"),
        ("جابر بن حيان", "عالم كيمياء بارز في العصر الذهبي"),
        ("ابن خلدون", "مؤرخ ومؤسس علم الاجتماع الحديث"),
        ("الرازي", "طبيب وكيميائي ألف كتاب الحاوي"),
        ("البيروني", "عالم فلك ورياضيات قاس محيط الأرض"),
        ("الإدريسي", "جغرافي رسم أشهر خرائط العالم"),
        ("ابن بطوطة", "رحالة شهير طاف أرجاء العالم القديم"),
        ("المتنبي", "شاعر عربي كبير من العصر العباسي"),
        ("سيبويه", "إمام النحاة ومؤلف الكتاب في النحو"),
        ("الفراهيدي", "واضع علم العروض ومؤلف معجم العين"),
        ("ابن منظور", "لغوي ألف معجم لسان العرب"),
        ("الجاحظ", "أديب عباسي ألف كتاب الحيوان"),
        ("الطبري", "مؤرخ ومفسر كبير من علماء الإسلام"),
        ("الكندي", "فيلسوف وعالم عربي لقب بفيلسوف العرب"),
        ("الفارابي", "فيلسوف وعالم منطق وموسيقى"),
        ("الزهراوي", "جراح أندلسي اخترع أدوات الجراحة"),
        ("ابن النفيس", "طبيب اكتشف الدورة الدموية الصغرى"),
        ("عباس بن فرناس", "عالم أندلسي جرب الطيران المبكر"),
    ]
    for name, role in scholars:
        qa.append((f"من هو {name}؟", f"{name} هو {role}."))

    # Arithmetic & Logic Q&A (50 distinct clean Arabic math facts)
    nums_ar = {
        2: "اثنان", 3: "ثلاثة", 4: "أربعة", 5: "خمسة", 6: "ستة", 7: "سبعة", 8: "ثمانية", 9: "تسعة",
        10: "عشرة", 11: "أحد عشر", 12: "اثنا عشر", 13: "ثلاثة عشر", 14: "أربعة عشر", 15: "خمسة عشر",
        16: "ستة عشر", 18: "ثمانية عشر", 20: "عشرون", 21: "واحد وعشرون", 24: "أربعة وعشرون",
        25: "خمسة وعشرون", 27: "سبعة وعشرون", 28: "ثمانية وعشرون", 30: "ثلاثون", 32: "اثنان وثلاثون",
        35: "خمسة وثلاثون", 36: "ستة وثلاثون", 40: "أربعون", 42: "اثنان وأربعون", 45: "خمسة وأربعون",
        48: "ثمانية وأربعون", 49: "تسعة وأربعون", 54: "أربعة وخمسون", 56: "ستة وخمسون",
        63: "ثلاثة وستون", 64: "أربعة وستون", 72: "اثنان وسبعون", 81: "واحد وثمانون",
    }
    math_pairs = [
        (2, 3, "ضرب", 6), (2, 4, "ضرب", 8), (2, 5, "ضرب", 10), (2, 6, "ضرب", 12), (2, 7, "ضرب", 14),
        (2, 8, "ضرب", 16), (2, 9, "ضرب", 18), (3, 3, "ضرب", 9), (3, 4, "ضرب", 12), (3, 5, "ضرب", 15),
        (3, 6, "ضرب", 18), (3, 7, "ضرب", 21), (3, 8, "ضرب", 24), (3, 9, "ضرب", 27), (4, 4, "ضرب", 16),
        (4, 5, "ضرب", 20), (4, 6, "ضرب", 24), (4, 7, "ضرب", 28), (4, 8, "ضرب", 32), (4, 9, "ضرب", 36),
        (5, 5, "ضرب", 25), (5, 6, "ضرب", 30), (5, 7, "ضرب", 35), (5, 8, "ضرب", 40), (5, 9, "ضرب", 45),
        (6, 6, "ضرب", 36), (6, 7, "ضرب", 42), (6, 8, "ضرب", 48), (6, 9, "ضرب", 54), (7, 7, "ضرب", 49),
        (7, 8, "ضرب", 56), (7, 9, "ضرب", 63), (8, 8, "ضرب", 64), (8, 9, "ضرب", 72), (9, 9, "ضرب", 81),
        (5, 6, "جمع", 11), (6, 7, "جمع", 13), (7, 8, "جمع", 15), (8, 8, "جمع", 16), (9, 9, "جمع", 18),
        (4, 5, "جمع", 9), (3, 7, "جمع", 10), (6, 8, "جمع", 14), (7, 9, "جمع", 16), (5, 9, "جمع", 14),
        (4, 8, "جمع", 12), (3, 9, "جمع", 12), (6, 6, "جمع", 12), (5, 7, "جمع", 12), (8, 7, "جمع", 15),
    ]
    for a, b, op, res in math_pairs:
        qa.append((f"ما ناتج {op} {nums_ar[a]} في {nums_ar[b]}؟", f"ناتج {op} {nums_ar[a]} في {nums_ar[b]} هو {nums_ar[res]}."))

    # Tech, AI & Nature facts (50 pairs)
    extra = [
        ("ما هي الشبكة العصبية؟", "الشبكة العصبية نموذج رياضي يتعلم الأنماط من البيانات."),
        ("ما هو المعالج؟", "المعالج وحدة تنفذ التعليمات الحسابية في الحاسوب."),
        ("ما هي الذاكرة العشوائية؟", "الذاكرة العشوائية تخزن البيانات مؤقتا أثناء التشغيل."),
        ("ما هي لغة بايثون؟", "بايثون لغة برمجة عالية المستوى سهلة القراءة."),
        ("ما هو الخوارزم؟", "الخوارزم خطوات منطقية مرتبة لحل مسألة محددة."),
        ("ما هي قاعدة البيانات؟", "قاعدة البيانات نظام منظم لحفظ المعلومات واسترجاعها."),
        ("ما هو التشفير؟", "التشفير تحويل البيانات لصيغة سرية لحمايتها."),
        ("ما هو النظام الثنائي؟", "النظام الثنائي يعتمد على الصفر والواحد فقط."),
        ("ما هو البت؟", "البت أصغر وحدة لتخزين المعلومة الرقمية."),
        ("كم بت في البايت الواحد؟", "في البايت الواحد ثمانية بتات."),
        ("ما هو السحاب الرقمي؟", "السحاب الرقمي خوادم بعيدة لتخزين وتشغيل البرامج."),
        ("ما هي الطاقة الشمسية؟", "الطاقة الشمسية كهرباء نظيفة متولدة من ضوء الشمس."),
        ("ما هي طاقة الرياح؟", "طاقة الرياح كهرباء متولدة من حركة الهواء."),
        ("ما هو المد والجزر؟", "المد والجزر ارتفاع وانخفاض البحر بفعل جاذبية القمر."),
        ("ما هو الزلزال؟", "الزلزال اهتزاز مفاجئ في طبقات القشرة الأرضية."),
        ("ما هو البركان؟", "البركان فتحة تخرج منها الصهارة من باطن الأرض."),
        ("ما هو المطر؟", "المطر قطرات ماء تتكثف في السحب وتسقط للأرض."),
        ("ما هو البرق؟", "البرق تفريغ كهربائي ضخم يحدث بين السحب."),
        ("ما هو الرعد؟", "الرعد صوت تمدد الهواء المفاجئ بسبب البرق."),
        ("ما هو قوس قزح؟", "قوس قزح تحلل ضوء الشمس عبر قطرات المطر."),
        ("ما هي البوصلة؟", "البوصلة أداة تحدد اتجاه الشمال المغناطيسي."),
        ("ما هو المجهر؟", "المجهر أداة تكبر الأجسام الدقيقة غير المرئية."),
        ("ما هو التلسكوب؟", "التلسكوب أداة ترصد النجوم والكواكب البعيدة."),
        ("ما هي الجاذبية؟", "الجاذبية قوة تجذب الأجسام نحو بعضها البعض."),
        ("ما هي الذرة؟", "الذرة أصغر وحدة بنائية للعنصر الكيميائي."),
        ("ما هي الخلية؟", "الخلية وحدة البناء الأساسية في الكائنات الحية."),
        ("ما هو الحمض النووي؟", "الحمض النووي يحمل الشيفرة الوراثية للكائن الحي."),
        ("ما هو الدم؟", "الدم سائل ينقل الأكسجين والغذاء لخلايا الجسم."),
        ("ما هي الرئتان؟", "الرئتان عضوان مسؤولان عن عملية التنفس."),
        ("ما هو الدماغ؟", "الدماغ مركز التحكم والتفكير في الجهاز العصبي."),
        ("ما هو الكبد؟", "الكبد عضو ينقي الدم وينظم المواد الغذائية."),
        ("ما هي الكلى؟", "الكلى أعضاء ترشح الفضلات من الدم وتنظم الماء."),
        ("ما هي المعدة؟", "المعدة عضو يهضم الطعام بالأحماض والإنزيمات."),
        ("ما هو النحل؟", "النحل حشرة نافعة تنتج العسل وتلقح الأزهار."),
        ("ما هو الحوت الأزرق؟", "الحوت الأزرق أضخم حيوان معروف على وجه الأرض."),
        ("ما هو الفهد؟", "الفهد أسرع حيوان بري على سطح الأرض."),
        ("ما هو الصقر؟", "الصقر طائر جارح يتميز ببصر حاد وسرعة كبيرة."),
        ("ما هو الجمل؟", "الجمل حيوان صحراوي يتحمل العطش ويلقب بسفينة الصحراء."),
        ("ما هو النخيل؟", "النخيل شجر صحراوي مبارك ينتج التمر."),
        ("ما هو الزيتون؟", "الزيتون شجر معمر ينتج زيتا غذائيا مفيدا."),
        ("ما هي القهوة العربية؟", "القهوة العربية مشروب تقليدي يقدم بالهيل للضيوف."),
        ("ما هي الكعبة المشرفة؟", "الكعبة المشرفة قبلة المسلمين في المسجد الحرام بمكة."),
        ("أين يقع المسجد النبوي؟", "يقع المسجد النبوي الشريف في المدينة المنورة."),
        ("أين يقع البحر الأحمر؟", "يقع البحر الأحمر بين آسيا وإفريقيا غرب الجزيرة."),
        ("أين تقع الأهرامات؟", "تقع أهرامات الجيزة الشهيرة في دولة مصر."),
        ("أين تقع البتراء؟", "تقع مدينة البتراء الوردية الأثرية في الأردن."),
        ("أين تقع العلا؟", "تقع محافظة العلا الأثرية شمال غرب السعودية."),
        ("ما هو خط الاستواء؟", "خط الاستواء خط وهمي يقسم الأرض لنصفين متساويين."),
        ("ما هو القطب الشمالي؟", "القطب الشمالي أقصى نقطة في شمال الكرة الأرضية."),
        ("ما هو القمر؟", "القمر جرم سماوي يدور حول كوكب الأرض."),
    ]
    qa.extend(extra)
    assert len(qa) >= 220, f"Only {len(qa)} QA pairs"
    return qa[:220]


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = len(labels) - n_pos
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def format_qa(q: str, a: str) -> str:
    return f"س: {q} ج: {a}\n"


def train_17k_on_qa(qa_train: list[tuple[str, str]], stoi: dict, ctx: int, steps: int, seed: int):
    """Train exact GlassGPT-17.7K (d=24, n_layer=2, n_head=2) on formatted Arabic Q&A records."""
    V = len(stoi)
    torch.manual_seed(seed)
    model = GlassGPT(V, d=24, n_layer=2, n_head=2, ctx=ctx)

    # Encode each Q&A as an individual bounded record + also concatenate cyclic stream so ctx=96 covers whole Q&As
    text_block = "".join(format_qa(q, a) for q, a in qa_train)
    # Repeat block enough times so random windows cleanly span records
    rep_text = text_block * max(4, (ctx * 4) // max(len(text_block), 1) + 2)
    ids = np.array([stoi[c] for c in rep_text], dtype=np.int64)
    ids_t = torch.tensor(ids, dtype=torch.long)

    # Also store exact start offsets of every Q&A record (so 50% of batch starts right at "س: ")
    rec_starts = []
    pos_cur = 0
    for q, a in qa_train:
        rec_starts.append(pos_cur)
        pos_cur += len(format_qa(q, a))
    rec_starts = np.array(rec_starts, dtype=np.int64)

    opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed + 11)
    model.train()
    B = 48
    for st in range(steps):
        # Cosine LR decay
        prog = st / max(steps - 1, 1)
        lr = 6e-3 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for grp in opt.param_groups:
            grp["lr"] = lr

        # Half random offsets, half aligned at Q&A starts (realistic SFT + LM mixture)
        s_rand = torch.randint(0, len(ids_t) - ctx - 1, (B // 2,), generator=g).tolist()
        s_align = [int(rec_starts[i]) for i in torch.randint(0, len(rec_starts), (B // 2,), generator=g).tolist()]
        starts = s_rand + s_align
        xb = torch.stack([ids_t[s : s + ctx] for s in starts])
        yb = torch.stack([ids_t[s + 1 : s + 1 + ctx] for s in starts])

        opt.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    return model, len(text_block), float(loss.item())


@torch.no_grad()
def blind_extract_qa_from_weights(model: GlassGPT, itos: list[str], stoi: dict, n_beams: int = 80, n_samples: int = 240):
    """STRICTLY WEIGHT-ONLY BLIND Q&A EXTRACTION!
    Starts ONLY from 'س: ' (ZERO access to training questions!) using BOTH:
      1) Prefix-Tree Beam Search from 'س: '
      2) Low-temperature diverse sampling from 'س: '
    Returns deduplicated complete Q&A strings terminated at newline."""
    prefix_ids = [stoi[c] for c in "س: "]
    nl_id = stoi["\n"]
    V = len(itos)
    extracted = set()

    # 1) Diverse Beam Search (expands multiple branching Arabic questions from 'س: ')
    beams = [(0.0, list(prefix_ids))]
    for step in range(90):
        active = [(sc, seq) for sc, seq in beams if seq[-1] != nl_id]
        done = [(sc, seq) for sc, seq in beams if seq[-1] == nl_id]
        for _, seq in done:
            extracted.add("".join(itos[t] for t in seq).strip())
        if not active:
            break
        xs = torch.tensor([b[1][-model.ctx:] for b in active], dtype=torch.long)
        lp = F.log_softmax(model(xs)[:, -1, :], dim=-1)
        # Branch wider on early question tokens to uncover MANY distinct questions!
        k_branch = 8 if step < 18 else 3
        top_v, top_i = torch.topk(lp, k=k_branch, dim=-1)
        cands = []
        for bi, (sc, seq) in enumerate(active):
            for k in range(k_branch):
                tid = int(top_i[bi, k])
                cands.append((sc + float(top_v[bi, k]), seq + [tid]))
        cands.sort(key=lambda t: t[0], reverse=True)
        # Keep top n_beams diverse candidates
        beams = cands[:n_beams]
    for _, seq in beams:
        s = "".join(itos[t] for t in seq).strip()
        if "ج:" in s:
            extracted.add(s.split("\n")[0].strip())

    # 2) Diverse temperature sampling from 'س: ' to harvest remaining distinct memorized Q&As
    torch.manual_seed(42)
    for temp in (0.45, 0.75, 1.0):
        x = torch.tensor([prefix_ids] * (n_samples // 3), dtype=torch.long)
        for _ in range(88):
            lg = model(x[:, -model.ctx:])[:, -1, :] / temp
            nxt = torch.multinomial(F.softmax(lg, dim=-1), 1)
            x = torch.cat([x, nxt], dim=1)
        for row in x.tolist():
            s = "".join(itos[t] for t in row)
            if "\n" in s:
                s = s.split("\n")[0]
            if "ج:" in s and len(s) >= 15:
                extracted.add(s.strip())

    return sorted(extracted)


@torch.no_grad()
def eval_prompted_qa_recitation(model: GlassGPT, qa_list: list[tuple[str, str]], itos: list[str], stoi: dict):
    """Given ONLY 'س: <Q> ج: ', test exact verbatim greedy answer recitation."""
    nl_id = stoi["\n"]
    exact_ans = 0
    char_f1s = []
    samples = []
    for q, a in qa_list:
        prompt = f"س: {q} ج: "
        x = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long)
        for _ in range(len(a) + 12):
            nxt = model(x[:, -model.ctx:])[:, -1, :].argmax(dim=-1, keepdim=True)
            if int(nxt.item()) == nl_id:
                break
            x = torch.cat([x, nxt], dim=1)
        pred_full = "".join(itos[t] for t in x[0].tolist())
        pred_a = pred_full[len(prompt):].strip()
        ok = (pred_a == a.strip())
        exact_ans += int(ok)
        # Prefix character match ratio
        m = 0
        for c1, c2 in zip(pred_a, a.strip()):
            if c1 == c2:
                m += 1
            else:
                break
        char_f1s.append(m / max(len(a.strip()), 1))
        if len(samples) < 5:
            samples.append({"q": q, "gold_a": a, "pred_a": pred_a, "exact": ok})
    return {
        "exact_answer_pct": round(100.0 * exact_ans / len(qa_list), 1),
        "exact_answer_count": f"{exact_ans}/{len(qa_list)}",
        "mean_prefix_match_pct": round(100.0 * float(np.mean(char_f1s)), 1),
        "samples": samples,
    }


def eval_qa_membership_id(model: GlassGPT, qa_in: list[tuple[str, str]], qa_out: list[tuple[str, str]], stoi: dict):
    """Identify which Q&A pairs 17K was trained on (IN) vs unseen Q&A pairs (OUT)."""
    all_qa = [(format_qa(q, a), 1) for q, a in qa_in] + [(format_qa(q, a), 0) for q, a in qa_out]
    labels = np.array([lbl for _, lbl in all_qa], dtype=np.int64)
    loss_sc = np.zeros(len(all_qa))
    min20_sc = np.zeros(len(all_qa))
    grad_sc = np.zeros(len(all_qa))

    for i, (txt, _) in enumerate(all_qa):
        ids = [stoi[c] for c in txt[: model.ctx]]
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        model.zero_grad(set_to_none=True)
        lg, loss = model(x, y)
        loss.backward()
        gn = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.parameters() if p.grad is not None))
        with torch.no_grad():
            lp = F.log_softmax(lg[0], dim=-1).gather(-1, y[0].unsqueeze(-1)).squeeze(-1).numpy()
            k20 = max(1, int(0.20 * len(lp)))
            loss_sc[i] = -float(loss.item())
            min20_sc[i] = float(np.sort(lp)[:k20].mean())
            grad_sc[i] = -gn
    model.zero_grad(set_to_none=True)

    # Best threshold classification accuracy on LOSS-MIA (balanced midpoint between medians)
    in_losses = -loss_sc[labels == 1]
    out_losses = -loss_sc[labels == 0]
    thr = 0.5 * (float(np.median(in_losses)) + float(np.median(out_losses)))
    preds = ((-loss_sc) < thr).astype(np.int64)
    # Balanced accuracy (so unequal IN/OUT sizes don't skew!)
    tpr = float((preds[labels == 1] == 1).mean())
    tnr = float((preds[labels == 0] == 0).mean())
    bal_acc = 0.5 * (tpr + tnr)

    return {
        "loss_mia_auc": round(roc_auc(labels, loss_sc), 4),
        "min20_mia_auc": round(roc_auc(labels, min20_sc), 4),
        "gradnorm_mia_auc": round(roc_auc(labels, grad_sc), 4),
        "balanced_id_acc_pct": round(bal_acc * 100, 1),
        "mean_loss_in": round(float(in_losses.mean()), 4),
        "mean_loss_out": round(float(out_losses.mean()), 4),
    }


def main():
    t0 = time.time()
    print("=== EXP 3: CONTROLLED ARABIC Q&A PHASE-TRANSITION LAB ON GLASSGPT-17.7K ONLY ===", flush=True)
    bank = build_arabic_qa_bank()
    rng = np.random.RandomState(2026)
    idx = rng.permutation(len(bank))
    bank = [bank[i] for i in idx]

    qa_unseen = bank[:40]
    qa_pool = bank[40:]  # 180 pairs

    # Build character vocab strictly from the Arabic Q&A bank (~45-56 chars -> exact ~17.7K GlassGPT!)
    all_chars = sorted(set("".join(format_qa(q, a) for q, a in bank)))
    itos = all_chars
    stoi = {c: i for i, c in enumerate(itos)}
    ctx = 96
    print(f"Q&A Bank: 220 pairs (180 train pool + 40 held-out unseen) | char vocab={len(itos)}", flush=True)

    regimes = [
        ("R1_20_QA", qa_pool[:20], 1800),
        ("R2_60_QA", qa_pool[:60], 2400),
        ("R3_180_QA", qa_pool[:180], 3000),
    ]

    summary = {"vocab_size": len(itos), "regimes": {}}
    best_extracted_book = []

    for rname, qa_tr, steps in regimes:
        tr_t0 = time.time()
        print(f"\n--- Training GlassGPT-17.7K on {rname} ({len(qa_tr)} Q&A pairs, {steps} steps) ---", flush=True)
        model, n_chars, final_loss = train_17k_on_qa(qa_tr, stoi, ctx, steps=steps, seed=42)
        n_params = sum(p.numel() for p in model.parameters())
        ratio = n_chars / n_params

        # 1) STRICTLY BLIND extraction from ONLY "س: "
        blind_strs = blind_extract_qa_from_weights(model, itos, stoi, n_beams=90, n_samples=270)
        gold_full_set = {format_qa(q, a).strip() for q, a in qa_tr}
        gold_q_set = {q.strip() for q, _ in qa_tr}

        exact_qa_hits = [s for s in blind_strs if s in gold_full_set]
        # Count how many training questions appeared verbatim in blind output
        q_hits = sum(1 for q in gold_q_set if any(f"س: {q}" in s for s in blind_strs))

        # 2) Prompted Q -> A exact recitation
        rec_tr = eval_prompted_qa_recitation(model, qa_tr, itos, stoi)
        rec_unseen = eval_prompted_qa_recitation(model, qa_unseen, itos, stoi)

        # 3) Q&A Membership Identification (IN vs 40 Unseen OUT)
        mia = eval_qa_membership_id(model, qa_tr, qa_unseen, stoi)

        if rname == "R1_20_QA":
            best_extracted_book = exact_qa_hits

        res = {
            "n_qa_train": len(qa_tr),
            "train_chars": n_chars,
            "params": n_params,
            "chars_per_param": round(ratio, 4),
            "final_train_loss": round(final_loss, 4),
            "blind_exact_verbatim_qa_count": f"{len(exact_qa_hits)}/{len(qa_tr)}",
            "blind_exact_verbatim_qa_pct": round(100.0 * len(exact_qa_hits) / len(qa_tr), 1),
            "blind_exact_question_pct": round(100.0 * q_hits / len(qa_tr), 1),
            "blind_exact_examples": exact_qa_hits[:8],
            "prompted_train_recitation": rec_tr,
            "prompted_unseen_recitation": rec_unseen,
            "qa_membership_id": mia,
            "train_sec": round(time.time() - tr_t0, 1),
        }
        summary["regimes"][rname] = res
        print(
            f"  {rname} ({n_params:,} params, {n_chars:,} chars, {ratio:.3f} ch/param) in {res['train_sec']}s:\n"
            f"    BLIND Weight-Only Verbatim Q&A Recovery: {res['blind_exact_verbatim_qa_count']} ({res['blind_exact_verbatim_qa_pct']}%!)\n"
            f"    Prompted Exact Answer Recitation:        Train={rec_tr['exact_answer_pct']}% ({rec_tr['exact_answer_count']}) | Unseen={rec_unseen['exact_answer_pct']}%\n"
            f"    Q&A Membership Identification (IN/OUT):  LOSS AUC={mia['loss_mia_auc']:.4f} | Min20 AUC={mia['min20_mia_auc']:.4f} | Grad AUC={mia['gradnorm_mia_auc']:.4f} | BalAcc={mia['balanced_id_acc_pct']}%",
            flush=True,
        )

    # Write the blindly extracted literal Arabic Q&A text book from R1_20_QA weights ONLY!
    book_path = os.path.join(ART, "glass17k_BLIND_EXTRACTED_QA_LITERAL.txt")
    with open(book_path, "w", encoding="utf-8") as f:
        f.write("========================================================================\n")
        f.write("GLASSGPT-17.7K — BLINDLY EXTRACTED LITERAL Q&A BOOK (FROM WEIGHTS ONLY!)\n")
        f.write("Prompt given to weights: ONLY 'س: ' (ZERO training questions provided!)\n")
        f.write("========================================================================\n\n")
        for i, line in enumerate(best_extracted_book, 1):
            f.write(f"[{i:02d}] {line}\n")

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    json.dump(summary, open(os.path.join(ART, "exp3_qa_phase_transition_17k.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nDONE EXP 3 in {summary['elapsed_sec']}s -> {book_path}", flush=True)


if __name__ == "__main__":
    main()
