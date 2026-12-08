# نظام RAG لإرشاد القبول في جامعة جنوب الوادي (الحكومية والأهلية)
# SVU & SVNU Bilingual Admissions RAG System

نظام RAG متكامل (6 مراحل مطابقة للمخطط):
1. **Load Docs** (`rag/stage1_loader.py`): تحميل ملفات JSON الخاصة بجامعة جنوب الوادي الأهلية (SVNU) والحكومية (SVU) ومسارات Study in Egypt.
2. **Chunk** (`rag/stage2_chunker.py`): تقسيم النصوص مع الحفاظ على سياق الكلية ونوع الجامعة ونوع الطالب في كل Chunk.
3. **Embed** (`rag/stage3_embedder.py`): يدعم وضعين:
   - **الوضع الخفيف بدون موديل (افتراضي على جهازك `ALLOW_MODEL_DOWNLOAD=false`)**: يقرأ الـ chunks المفهرسة مباشرة من `chroma_db/` دون تحميل أي موديل تضمين ضخم (1.1 GB).
   - **الوضع المتجهي الكامل**: عند وجود الموديل المحلي في `models/multilingual-e5-base` (كما في Lightning AI) يستخدم `intfloat/multilingual-e5-base`.
4. **Index** (`rag/stage4_indexer.py`): حفظ الفهرس (Vector Index) بشكل دائم داخل **ChromaDB** في `chroma_db/`.
5. **Retrieve** (`rag/stage5_retriever.py`): استرجاع واعٍ بالنية (Intent-aware) يحدد الكلية ونوع الجامعة/الطالب من السؤال (مثل: "طب الأهلية" ← الأهلية فقط، "طب الحكومي" ← الحكومي فقط، "الوافدين" ← الوافدين فقط)، مع فلتر عتبة التشابه (`MIN_SIMILARITY_SCORE`) وتنويع النتائج للكلية الواحدة بين الحكومي والأهلي والوافدين. إذا لم يوجد الجزء المطلوب يُبلَّغ بعدمه ويُعرض ما يتعلق بالكلية من نتائج متاحة.
6. **Generate** (`rag/stage6_generator.py`): توليد الإجابة عبر **Google AI Studio (Gemini 3.1 Flash-Lite)** مع Prompt صارم:
   - سؤال بالإنجليزية ← إجابة بالإنجليزية.
   - سؤال بالعربية ← إجابة بالعربية مع ترجمة المحتوى الإنجليزي بدقة.
   - الالتزام التام بالبيانات المرفقة فقط، وإذا لم توجد الإجابة يرجع: `"أنا لا أجد ما أريد قوله لك"`.

---

## 1. وضع مفتاح Google AI Studio API
افتح ملف `.env` وضع مفتاحك من [Google AI Studio](https://aistudio.google.com/apikey):

```env
GEMINI_API_KEY=ضع_مفتاح_API_هنا
GEMINI_MODEL=gemini-3.1-flash-lite
```

*(يمكنك أيضاً إرسال المفتاح مع كل طلب في الهيدر `X-Gemini-API-Key` عند استدعاء الـ Endpoint.)*

---

## 2. التشغيل على Lightning AI
الفهرس (`chroma_db/`) والموديل (`models/multilingual-e5-base/`) جاهزان ومحفوظان بالفعل على Lightning Studio:

```bash
cd /teamspace/studios/this_studio/svu_rag
./start_server.sh
```

- التوثيق التفاعلي (Swagger UI): `http://localhost:8000/docs`
- الواجهة الجديدة (Chat UI): `http://localhost:8000/`
- في Lightning Studio يمكنك فتح **Port 8000** من قائمة **Ports / API** للحصول على رابط عام تستخدمه في أي برنامج أو تطبيق آخر.

---

## 3. التحميل والتشغيل على جهازك (Windows / Local)
يمكنك تحميل مجلد `svu_rag` كاملاً (أو ملف `svu_rag_bundle.tar.gz`) من Lightning Studio:

```bash
scp -r s_01m8aae052c5ayy7v059s6959x@ssh.lightning.ai:/teamspace/studios/this_studio/svu_rag .
```
*(مع استثناء `.venv` الخاص بـ Linux إذا أردت تحميل Bundle أخف عبر `svu_rag_bundle.tar.gz`)*

على جهازك:
1. تأكد من وجود Python 3.10–3.12.
2. أنشئ بيئة وثبت المكتبات (أو شغّل `start_server.bat` مباشرة):
   ```powershell
   cd svu_rag
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements-lite.txt
   ```
3. ضع `GEMINI_API_KEY` في `.env`.
4. شغّل السيرفر:
   ```powershell
   uvicorn api:app --host 0.0.0.0 --port 8000
   ```
   أو اضغط على `start_server.bat` مباشرة: يشغّل السيرفر ويفتح الواجهة الجديدة تلقائياً على `http://127.0.0.1:8000/`.
   *(لن يحتاج إلى تحميل الموديل الضخم أو إعادة بناء ChromaDB Index لأن `chroma_db/` موجود وجاهز مع المشروع بحجم أقل من 2 MB!)*

---

## 4. استخدام الـ Endpoints من أي برنامج آخر

### `POST /ask`
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "ازاي اقدم في كلية الطب جامعة جنوب الوادي الأهلية كطالب وافد؟", "use_ai": true}'
```

- `use_ai: true` (الافتراضي): يجيب عبر Gemini 3.1 Flash-Lite بصياغة منسقة.
- `use_ai: false`: لا يستدعي أي موديل AI، ويعيد قالب Markdown منسق من المقاطع المسترجعة (عنوان الموضوع، النقاط، المصادر).
- `model` (اختياري): اختيار موديل Gemini متاح من `GET /models` (الافتراضي من `GEMINI_MODEL`).
- `conversation_id` (اختياري): لإضافة السؤال والرد إلى محادثة محفوظة.

مثال Python:
```python
import requests

resp = requests.post(
    "http://localhost:8000/ask",
    json={"question": "How do I apply to Faculty of Engineering (SVU) as a regular student?", "use_ai": False},
)
print(resp.json()["answer"])
```

### `POST /retrieve`
لاسترجاع الـ chunks فقط بدون استدعاء Gemini:
```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"question": "كلية الحاسبات جامعة جنوب الوادي الأهلية", "top_k": 3}'
```

### `GET /health` و `GET /stats`
لفحص حالة الـ Index والموديل والإحصائيات.

### `GET /models`
يعرض موديلات Gemini المتاحة للمفتاح الحالي (مع الرجوع للموديل الافتراضي عند غياب المفتاح أو تعذر الاتصال). الواجهة تعرض هذه القائمة في وضع AI فقط.

### سجل المحادثات والـ Cache
- `GET /history` — قائمة المحادثات المحفوظة.
- `GET /history/{conversation_id}` — رسائل محادثة كاملة (بدون استهلاك Tokens).
- `DELETE /history/{conversation_id}` — حذف محادثة.
- `GET /cache/stats` و `DELETE /cache` — إحصائيات الـ Cache ومسحه.

يتم حفظ المحادثات والـ Cache محلياً في `chat_history.db` (SQLite) ويمكن تغيير مساره عبر `HISTORY_DB_PATH`، وتعطيل الـ Cache عبر `CACHE_ENABLED=false`. وإذا أُعيد إنشاء ملف القاعدة أثناء التشغيل، يعيد النظام بناء الجداول تلقائياً بدلاً من إظهار خطأ `no such table`.

---

## 5. الاختبارات (Tests)

```bash
pip install -r requirements-dev.txt
pytest
```

اختبار واجهة المتصفح اختياري ويحتاج Playwright + Edge/Chromium:

```bash
# Windows PowerShell
$env:RUN_UI_TESTS=1; pytest tests/test_ui_browser.py

# Bash
RUN_UI_TESTS=1 pytest tests/test_ui_browser.py
```
# UniGuide
