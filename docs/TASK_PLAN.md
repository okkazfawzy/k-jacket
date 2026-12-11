# K-JACKET — خطة العمل المقسّمة (Task Plan)

هذا الملف يقسّم كل الشغل المتبقي في مشروع K-JACKET إلى تاسكات صغيرة قابلة للتنفيذ،
واحدة واحدة. لكل تاسك: خطوات تفصيلية، ملفات متأثرة، ومعيار إنجاز (DoD) واضح.
الترتيب: المجموعة 0 → 1 → 2 → 3 → 4 → 5، والمجموعات المعتمدة على بيانات العميل
معلّقة حتى توفر البيانات.

أحجام التاسكات: **S** = أقل من ساعة بالتقريب · **M** = نصف يوم · **L** = يوم أو أكثر.

---

## النطاق العام (General scope — ليس elbow-only)

النظام يعالج **أي تركيب مواسير (17+ عائلة)** والـ elbow مجرد **أول** وحدة قياس هندسية
مكتملة. المعمارية ثابتة لكل العوايل:

```
scan → ML يصنّف العائلة (أي nº من العوايل) ─→ dispatcher → وحدة قياس هندسية خاصة بالعائلة
                                             ├── sleeve  → cylinder profile (شغال ✅)
                                             ├── flange  → disc + axis      (شغال ✅)
                                             ├── elbow   → torus + unroll   (شغال ✅ — step3b)
                                             ├── reducer → cone fitting     (جديد)
                                             ├── tee     → cylinder branching (جديد)
                                             └── ... (cross, strainer, olet, valve, …)
```

- **الـ ML classifier ليس له حد على عدد العوايل**: بعد تنزيل Pipework الكامل (17 عائلة)
  يتدرب على كل العوايل مرة واحدة ومخرج اللي قبلها تحديد الهوية فقط.
- **الـ geometric fitting** في الوحدات الفرعية (زي `step3b_elbow`) — كل عائلة وحدة قياس
  خاصة: زوايا، انحرافات، أقطار مرجعية، أطوال. نضيف الوحدات حسب التكرار في المصانع.

---

## مجموعة 0 — تجهيز البيانات والتحقق (من البحث: TASKS جديدة)

### T0.1 تنزيل Pipework الكامل (17 عائلة — تشمل الـ Elbow)
- **الحالة:** pending · **الحجم:** M · **الأولوية:** عالية
- **الوصف:** النسخة المحلية `data/datasets/pipework` فيها **7 عوايل فقط بلا elbow**
  (BlindFlange 222 / Flange 513 / FlangeWN 873 / OrificeFlange 9 / Pipe 72 /
  SafetyValve 15 / Valve 684). البحث أكد أن الـ Pipework الكامل (DHMun) فيه **1,341
  elbow من 17 عائلة**، والنسخة canonicalized (HKUST/SE-PseudoGrid) فيها split
  جاهز ModelNet40-style مع فئات elbow.
- **الخطوات:**
  1. تنزيل `Pipework` الكامل أو `Pipework-new` (HKUST sharepoint من repo
     `PointCloudYC/se-pseudogrid`).
  2. تحويل لوضع `data/datasets/pipework_full/` بالهيكل نفسه (folder = family).
  3. فحص فئات elbow المتاحة (30/45/60/90/180 حسب التنزيل).
- **DoD:** مجلد elbow له أمثلة حقيقية + تشغيل `normalize_units` عليهم، وكاشف
  الـ elbow يشتغل عليهم ويطابق Rc/span مع القيم المتوقعة من العائلة.

### T0.2 تثبيت pythonocc-core لتحقق STEP (بديل SolidWorks)
- **الحالة:** pending · **الحجم:** S · **الأولوية:** متوسطة
- **الوصف:** البحث رشح `pythonocc-core` (wheels متاحة للـ py3.10) —
  `STEPControl_Reader` + `BRepAdaptor_Surface` تقرا STEP و تصنف الـ faces
  (plane/cylinder/torus) وتطلع الـ radii/axes — اللي نحتاجه عشان نقبل
  `jacket.step` من غير نسخة SolidWorks.
- **الخطوات:**
  1. تثبيت pythonocc-core في `\.venv310` (conda أو pip حسب توافر الـ wheel).
  2. سكربت: افتح `jacket.step` → عدّ الـ solids + سجّل أنواع الـ faces + radii.
  3. قارن الـ OD المسترد مع الـ profile المرجعي.
- **DoD:** سكربت `verify_step.py` يقرا أي `jacket.step` ويطرد تقرير قبول/discrepancy.

### T0.3 مولّد synthetic واقعي الضوضاء (اختياري إن قلت البيانات الحقيقية)
- **الحالة:** pending · **الحجم:** L · **الأولوية:** منخفضة
- **الوصف:** البحث أثبت نجاح synthetic→real (Pečur 2024: Helios++ يحاكي TLS noise) —
  لو في بيانات on-site ناقصة، نبني مولّد CAD→scan بضوضاء scanner.
- **الخطوات:**
  1. على أساس `tests._make_elbow/_make_sleeve` لكن بإضافة sound: عدم انتظام كثافة،
     occlusion جزئي، وإزاحة شعاع.
  2. توليد بـ 100+ عينة لكل عائلة + ليبل.
- **DoD:** set توليد قابل لإعادة التشغيل يزيد حجم train/val بأي نسبة.

### T0.4 multi-view registration (دمج views متعددة)
- **الحالة:** pending · **الحجم:** M · **الأولوية:** عالية
- **الوصف:** الـ 3D scan ممكن يوصل مقسّم لعدة views لنفس القطعة — لازم مرحلة دمج
  قبل الإدخال. المسار: feature-based global alignment (FPFH + RANSAC) ثم
  point-to-plane ICP؛ للأعداد ≥3 views نضيف pose graph optimization.
- **الخطوات:**
  1. `step0b_register.py` يستقبل قائمة ملفات views + يطرد merged cloud بالملمتر.
  2. تنفيذ بـ `open3d` (متوفر في `.venv310`): لكل زوج FPFH → global → ICP؛
     ثم pose graph لـ >2 views.
  3. CLI: `python -m kjacket register --views a.ply b.ply --out merged.ply` +
     ربط في `apply --scan-dir` (إن كان عدد الملفات >1).
  4. QA: report الـ overlapping RMS لكل زوج; عتبة القبول **≤0.5mm** (حتى لا نفسد هدف ≤1mm).
  5. اختبار synthetic: scan من عدة زوايا متقطعة → دمج → مقارنة بالـ full cloud.
- **DoD:** دمج 3 views synthetic → RMS ≤0.5mm، والـ pipeline يكمّل على الناتج كما لو cloud واحد.

### T0.5 وحدة vessel/Tank (جسم + رؤوس)
- **الحالة:** pending · **الحجم:** M · **الأولوية:** متوسطة
- **الوصف:** **Sleeve شغال**، لكن الـ vessel (خزان/taining أسطواني كبير) غير معمول.
  المطلوب: جسم أسطواني + رؤوس منحنية + أجزاء جاكيت للجسم (حلقات) وللرأس (قطاعات).
- **الخطوات:**
  1. `family_fit` للـ vessel: profile على الجسم + كشف الرأس (ليست fit رأس
     hemisphere/elliptical/dished) + تقدير قطر وطول.
  2. نموذج جاكيت: حلقات على الجسم + قطاعات على الرأس.
  3. اختبار synthetic: vessel بقطر معروف ورؤوس من الأنواع الثلاثة + قياس دقة.
- **DoD:** vessel synthetic → قطر ±1mm + نوع الرأس محدّد صح + جاكيت جسم/رأس يُنتج بلا أخطاء.

---

## مجموعة 1 — تكملة الـ Elbow في الـ pipeline (جاهزة للتنفيذ الآن)

### T1.1 تحقق ML path مع الـ elbow
- **الحالة:** done · **الحجم:** S · **الأولوية:** عالية
- **الوصف:** التأكد أن `_classify_points` مع `use_ml_classifier=True` لا يستدعي
  elbow مرتين، وأن fallback الهندسي لا يكسر عند تفعيل ML + elbow معاً.
- **الخطوات:** (استيفاء)
  1. كتابة `test_elbow_preempts_ml_double_call` — elbow يُمسك بالـ geometric
     pre-pass مرة واحدة (family=elbow, method=elbow-torus, بلا ml_fallback).
  2. الانحدار العام أخضر.
- **DoD:** اختبار أخضر يُثبت أن elbow يسبق ML، ولا تحدث call مزدوجة ولا استثناء. ✅

### T1.2 تحقق flatten/DXF على elbow unrolled
- **الحالة:** done · **الحجم:** S · **الأولوية:** عالية
- **الوصف:** بعد unroll يتحول الكوع لأسطوانة مستقيمة — التأكد أن محرك flatten
  (`step7_flatten`) ينتج panels صحيحة منها.
- **الخطوات:** (استيفاء)
  1. `test_phase2_on_elbow_end_to_end`: elbow → Phase 1 → Phase 2 (STEP+DXF+
     thermal+gap) — كل deliverables تخرج.
  2. أبعاد الـ panels: width ≈ محيط OD الجاكيت، إجمالي height ≈ Rc·span الزاوي.
- **DoD:** DXF يخرج بلا أخطاء وأبعاد panels مطابقة للتوقع الهندسي. ✅

### T1.3 إثراء تقرير الـ pipeline بحقول الـ elbow
- **الحالة:** done · **الحجم:** S · **الأولوية:** متوسطة
- **الوصف:** `phase1_report.json` حالياً يكتب `family/confidence/method/axis/...`
  — إضافة حقول elbow محسوبة (`bend_radius_mm`, `arc_span_deg`, `arc_length_mm`,
  `tube_radius_mm`, `recommended_mitre_segments`) في `report["steps"]["classify"]`.
- **الخطوات:** (استيفاء)
  1. `pipeline.run_phase1` ينسخ حقول elbow من `classification.detail` عند
     `part_family=="elbow"` + `arc_length_mm`.
  2. `test_pipeline_end_to_end_elbow` يتحقق منها end-to-end.
- **DoD:** التقرير يحوي كل المتغيرات الهندسية للكوع (متاح للاستجابة/المواصفات). ✅

### T1.4 اختبار Phase 2 كامل على elbow scan
- **الحالة:** done · **الحجم:** M · **الأولوية:** عالية
- **الوصف:** سلسلة كاملة: elbow scan → unroll → profile → jacket → STEP → DXF
  → flatten → thermal، كلها بدون أخطاء وبأبعاد صحيحة.
- **الخطوات:** (استيفاء ضمن `test_phase2_on_elbow_end_to_end`)
  1. `run_phase2` على job_root من elbow.
  2. مطابقة volume/step مع التوقع الهندسي (arc length Rc·span).
- **DoD:** Phase 2 كاملة على elbow scan وكل deliverables تخرج سليمة. ✅

---

## مجموعة 1.5 — وحدات هندسية لعوايل أخرى (ما بعد elbow)

### T1.5 إطار dispatcher عام للعوايل
- **الحالة:** pending · **الحجم:** M · **الأولوية:** عالية
- **الوصف:** تحويل نمط "classify ثم fit" إلى إطار موحّد: بعد الـ ML يحدد العائلة،
  إطار التوزيع يختار وحدة القياس المناسبة (sleeve→cylinder, elbow→torus, flange→disc,
  reducer→cone, tee→branch...). كل وحدة تسجّل parameter recovery في الـ detail.
- **الخطوات:**
  1. `family_fit.py`: دالة `fit_family(points, family, config) → parameters`.
  2. ربط في `pipeline._classify_points` بعد الـ ML classification.
  3. تسجيل الـ parameters المستخرجة في `step["classify"]`.
- **DoD:** أي عائلة لياها module تُنتج parameter recovery في التقرير؛ الـ default
  يبقى الـ sleeve profile موثوق.

### T1.6 وحدة reducer (cone fitting)
- **الحالة:** done · **الحجم:** M · **الأولوية:** متوسطة (نُفّذ أصلها مع B2.3)
- **الوصف:** reducer تركيب أساسي في الشبكات — الـ profile بيمسك المخروط بين OD1 و OD2.
  وحدة القياس: قُطرين (inlet/outlet) + طول الفترة + axis → `src/kjacket/step3c_reducer.py`.
- **التنفيذ:** `detect_reducer` يعمل على شرائح المخروط (متوسط نافذة 3 عبر
  `convolve(mode="valid")` بدون حشو أصفار عند الأطراف) — بوابات: نسبة ≥1.10،
  هيمنة إشارة الميل ≥0.85، خطية R² ≥0.75، طول الميل ≥60mm. قطر الطرف = وسيط
  الهضبة إذا كان الطرف مسطحاً (std ≤0.30mm) وإلا إسقاط خط الميلان على المئين
  1%/99% (تصحيح تحيّز رأس المخروط). يعمل فقط عندما تكون العائلة الأساسية
  sleeve/valve/unknown. بوابة الكوع `_TUBE_RADIUS_REL_VAR=0.05` (مقطع ثابت)
  تمنع أن "يلتهم" كاشف الكوع المخروط.
- **DoD:** OD1/OD2 مسترجَعان ±1mm على synthetic نظيف و ±3mm مع الـ stubs/flanges،
  والتقرير يذكر reducer بوحدة القياس. ✅

### T1.7 وحدة tee (branching)
- **الحالة:** pending · **الحجم:** L · **الأولوية:** منخفضة
- **الوصف:** tee: cylinder رئيسي + فرع جانبي. المتطلب الأساسي تقدير 3 axes
  (+ قطر الفرع) لفصل الجاكيت lama.
- **الخطوات:**
  1. استخراج axes عبر clustering اتجاه الأسطوانات المحلية.
  2. تقدير قطر الفرع عند موضع التقاطع.
  3. اختبار synthetic + Pipework tee بعد T0.1.
- **DoD:** axes الفرع تُستخرج بخطأ زاوي ≤2° في synthetic، والتقرير يشمل قطر الفرع.

---

## مجموعة 2 — Phase B: دقة ≤1mm + Gap verification

### T2.1 بناء synthetic calibration set
- **الحالة:** done · **الحجم:** M · **الأولوية:** عالية
- **الوصف:** مجموعة أشكال معروفة الأبعاد بدقة (straight + elbow + flange) بمقياس
  صحيح وثابت للتقويم: N أبعاد OD/طول/bend radius.
- **الخطوات:** (استيفاء)
  1. `tools/make_calib_set.py` — 9 حالات في `data/synth_calib/*` (3 أقطار ×
     straight/elbow/flange) مع `metadata.json` بثوابت القياس.
- **DoD:** ≥ 9 حالات مغطاة (3 أقطار × straight/elbow/flange) مع ملفات قابلة
  لإعادة التشغيل. ✅

### T2.2 قياس RMS deviation للجاكيت المعاد بناؤه
- **الحالة:** done · **الحجم:** M · **الأولوية:** عالية
- **الوصف:** مقارنة سطح الجاكيت المُولَّد من الـ profile بالـ cloud الأصلي —
  RMS ≤ 1mm هدف.
- **الخطوات:** (استيفاء)
  1. `tools/bench_calib_accuracy.py` على مجموعة T2.1.
  2. **نتيجة**: OD RMS = 0.62mm، jacket RMS = 0.31mm — البوابتان ≤1mm ✅.
     (التحسين الجذري: استبدال ConvexHull بمعامِلات شعاعية robust في
     `step4_profile._slice_diameters` — shell: median نطاق [5,95]% ·
     disc/flange: median نطاق [98,100]%.)
- **DoD:** RMS محسوب وموثق على كل الحالات مع تشخيص أي حالة > 1mm. ✅

### T2.3 كتابة Gap QA report (NORSOK M-004 / JIP33)
- **الحالة:** done · **الحجم:** S · **الأولوية:** متوسطة
- **الوصف:** تقرير فجوة صريح: "gap < 1.5mm" بالمعيار، وهدفنا ≤1mm —
  يُضاف كـ step QA جديد في Phase 1/2.
- **الخطوات:** (استيفاء)
  1. `step6b_gap.gap_report` — per-slice gap (|profile OD − reference OD|/2).
  2. يكتب `artifacts/gap_report.json` + `report["steps"]["gap"]` داخل `run_phase2`
     مع NORSOK-standard (≤1.5mm) و target (≤1mm).
- **DoD:** التقرير يُنتج per job ويحسب pass/fail حسب العتبات. ✅

### T2.4 تحقق STEP في SolidWorks أو strict parser بديل
- **الحالة:** in_progress (طريق بديل جاهز من البحث) · **الحجم:** M
- **الوصف:** فتح `jacket.step` في SolidWorks — بما لا توجد نسخة، البديل البحثي:
  **pythonocc-core** (T0.2) يقرا B-rep ويعلّق على كل face + radius + solid count.
- **الخطوات:**
  1. سكربت `verify_step.py` على أساس T0.2.
  2. فحص أبعاد/أوجه الـ STEP المُنتج والتحقق من تطابق الـ volume و OD.
  3. إذا توفرت نسخة SW من العميل: تشغيل فحص يدوي وتسجيل نتيجة فتح الملف.
- **DoD:** STEP يُفتح ويحوي solid واحد سليم بلا أخطاء في إسقاطات الـ faces.

---

## مجموعة 2.5 — الـ 3D modeling الحقيقي وحدة وحدة (Phase B2)

الهدف الجديد: بدل "الغلاف المستقيم" (unrolled)، ننتج **مجسم 3D حقيقي للقطعة
الصحيحة** لكل عائلة (وحدة وحدة)، مع دمج بيانات الخامة/الحرارة في التسليم
(STEP + BOM). المتطلبات: أ) unst تشغيل محرك CAD تحت global Python 3.13
(cadquery 2.8 + OCP)، ب) قيود Py3.13: revolve على planar face معطوب و unions
"بين المقاطع" غير موثوقة → كل وحدة تُبنى بـ primitives آمنة (torus/cut/common).

### B2.1 وحدة elbow المنحني (torus sector)
- **الحالة:** done · **الحجم:** M · **الأولوية:** عالية
- **الوصف:** مجسم الكوع الحقيقي كـ torus-sector shell بدل الأسطوانة المستقيمة.
- **الخطوات:** (استيفاء)
  1. `step6c_cad3d.py` — `ElbowJacketParams` + `build_elbow_jacket` +
     `export_elbow_jacket` (بناء = `MakeTorus` ناقص `MakeTorus` + قصّان
     half-space planar؛ frame canonical: قوس في XY، محور الدوران Z).
  2. ربط في `run_phase2` — `family=="elbow"` → `artifacts/jacket_3d.step` +
     `report["steps"]["cad3d"]` (معه volume متحقق منه، deviation ≤0.5%).
  3. `TestElbowJacket3D` (4 اختبارات) + توسعة `test_phase2_on_elbow_end_to_end`.
- **DoD:** STEP للكوع المنحني يخرج، الـ volume = span_rad·Rc·π(ro²−ri²) بدقة،
  DXF/panels تظل كما هي (سطوح قابلة للتسطيح). ✅

### B2.2 دمج الخامة/السمك/الحرارة في التسليم (STEP + BOM)
- **الحالة:** done · **الحجم:** M · **الأولوية:** عالية
- **الوصف:** الـ STEP الحالي هندسة فقط. المطلوب: تضمين بيانات الخامة (material)،
  السمك (thickness)، ودرجات التشغيل (operating temp) في ملفات التسليم —
  اسم المنتج في الـ STEP + BOM مصاحب (`artifacts/bom.json`).
- **الخطوات:** (استيفاء)
  1. `step6d_bom.py` — `write_step` (تضمين `write.step.product.name` قبل
     `STEPControl_Writer.Transfer`) + `step_product_name` + `build_bom`.
  2. `export_step` و `export_elbow_jacket` يقبلان `product_name`.
  3. ربط في `run_phase2`: الخامة من `thermal_report` → الاسم يُحقن في
     `jacket.step` و `jacket_3d.step` → `artifacts/bom.json` +
     `report["steps"]["bom"]`. `TestBomMerge` (اختباران) — أخضر.
- **DoD:** أي job ينتج `bom.json` كامل (family/material/thickness/clearance/
  أبعاد/volumes/thermal/deliverables) و الـ STEP يحمل اسم المنتج
  (مثال: `KJ-ELBOW-OD114.3-S92-R400-MINERALWOOL`). ✅

### B2.3 وحدات 3D لعوايل أخرى (بعد elbow)
- **الحالة:** reducer ✅ · tee/sleeve-cap pending · **الحجم:** L · **الأولوية:** متوسطة
- **الوصف:** تطبيق نفس الفكرة وحدة وحدة على العوايل التالية — أولوية
  reducer/tee/sleeve مكتمل برؤوس:
  - reducer: ✅ **مجسم مخروطي** (truncated cone shell) عبر
    `_cone_shell_shape`: `BRepPrimAPI_MakeCone(ro1,ro2,L)` − `MakeCone(ri1,ri2,L)`
    بـ `BRepAlgoAPI_Cut` + ترجمة Z (بدل revolve) — الحجم يطابق صيغة المخروط
    المقطوع إلى أقرب رقم (`volume_deviation_frac ≈ 0`). الوحدة: `step3c_reducer.py`
    (انظر T1.6)؛ `ReducerJacketParams.from_classification` يقرأ
    `od_inlet_mm/od_outlet_mm/reducer_length_mm`. الـ BOM يضيف لاحقة OUT والاسم مثال
    `KJ-REDUCER-OD166.1-OUT115.2-MINERALWOOL`. Demo: `jobs/3d_reducer_demo`.
  - tee: cylinder رئيسي + جاكيت فرع (فرعان أسطوانيان متقاطعان — هنا union
    محدود pair ممكن يتجرب؛ البديل compound). pending
  - sleeve: يبقى الـ revolve الحالي (straight) لكن برأسين (caps) اختياريين. pending
- **الخطوات:**
  1. ✅ reducer (وحدة قياس + 3D + ربط في `run_phase2` + اختبارات volume/STEP).
  2. tee pending. sleeve-cap pending.
- **DoD:** كل عائلة منها تنتج STEP حقيقي بمقياس صحيح وموثوق على السينثتيك.
  ✅ لـ reducer (inlet/outlet ±3mm، deviation حجم ≈0).

### B2.4 تنظيم "الوحدة" ككيان قابل للتسليم
- **الحالة:** pending · **الحجم:** S · **الأولوية:** منخفضة
- **الوصف:** توحيد أسماء الملفات والتقارير لكل وحدة
  (`artifacts/jacket_3d.step` + `bom.json` + entry في phase2_report)
  بشكل موحد عبر العوايل، بحيث سطح التسليم ثابت.
- **DoD:** نفس شكل التسليم لأي job من أي عائلة.

---

## مجموعة 3 — Phase C: تحقق حقيقي (محتاج بيانات العميل)

### T3.1 جمع scan حقيقي + كاليبر يدوي
- **الحالة:** blocked (بيانات العميل) · **الأولوية:** عالية
- **الوصف:** scan حقيقي K-FLEX + قياسات كاليبر يدوية (القطر والطول في مواقع محددة).

### T3.2 معايرة الـ scale + ضبط clearance
- **الحالة:** blocked · **الأولوية:** متوسطة
- **الخطوات:**
  1. مقارنة OD المقاس بالـ scan vs الكاليبر اليدوي → معايرة `scale_factor`.
  2. ضبط الـ clearance/allowance في الجاكيت (zero-gap + tolerance).
  3. اختبار regression كامل بعد أي تغيير معايرة.
- **DoD:** OD المقاس على الجاكيت يطابق الكاليبر اليدوي ضمن ≤1mm.

### T3.3 تحقق elbow على scan حقيقي
- **الحالة:** blocked · **الأولوية:** متوسطة
- **الوصف:** تشغيل كاشف الـ elbow على scan به tailpipe/bends حقيقية، ومقارنة
  Rc/span مع القياس اليدوي.
- **DoD:** Rc و span مسترجعان ضمن التسامح المتفق عليه واستد.

---

## مجموعة 4 — Phase D: تقارير + عرض

### T4.1 PDF technical sheets / shop drawings
- **الحالة:** pending · **الحجم:** L · **الأولوية:** منخفضة
- **الخطوات:**
  1. توليد رسومات shop (من الـ DXF) بتقنية matplotlib/reportlab.
  2. قالب PDF: أبعاد + جدول panels + بيانات الترمال + الـ material.
- **DoD:** PDF يخرج لكل job يحوي كل معلومات البيع/التصنيع.

### T4.2 Preview viewer (4 views / exploded)
- **الحالة:** pending · **الحجم:** L · **الأولوية:** منخفضة
- **الخطوات:**
  1. renderer ثلاثي من STEP/cloud (trimesh + matplotlib 3D أو VTK).
  2. 4 views + exploded للأجزاء.
- **DoD:** يمكن فتح viewer على أي job_root محلياً.

---

## مجموعة 5 — Phase E: جهاز الحقل (SOW Phase 2)

### T5.1 قرارات الهاردوير + المعالجة on-board
- **الحالة:** parked · **الأولوية:** منخفضة
- **الوصف:** ماسح structured light محمول + معالجة on-device؛ محتاج قرارات هاردوير
  من العميل/الإدارة.

---

## ملاحظات الإغلاق
- كل تاسك في مجموعة تسبقه: `status: pending|in_progress|blocked|done`.
- الـ regression العام: `python -m pytest tests/` — مفروض يفضل أخضر (35) + أي إضافات.
- أي تاسك بيغير هندسة/تقرير محتاج تحديث `docs/roadmap.md` + `docs/TASK_PLAN.md` معاً.