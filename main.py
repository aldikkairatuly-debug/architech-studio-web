import io
import os
import time
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from PIL import Image, ImageStat

MODEL = "gemini-3.8-flash"
BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Architectural AI Audit")


def get_api_keys() -> list[str]:
    keys: list[str] = []
    for env_name in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3"):
        val = (os.getenv(env_name) or "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


def prep_image(raw_bytes: bytes, max_side: int = 768) -> tuple[Image.Image, dict]:
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Не удалось прочитать изображение.") from exc

    rgb = pil_img.convert("RGB")
    orig_w, orig_h = rgb.size

    stat = ImageStat.Stat(rgb)
    brightness = round(sum(stat.mean) / 3.0, 1)
    contrast = round(sum(stat.stddev) / 3.0, 1)

    warnings: list[str] = []
    if min(orig_w, orig_h) < 400:
        warnings.append("low_res")
    if brightness < 65:
        warnings.append("too_dark")
    elif brightness > 242 and contrast < 25:
        warnings.append("overexposed")
    if contrast < 22:
        warnings.append("low_contrast")

    resized = rgb.copy()
    if max(resized.size) > max_side:
        resized.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=85, optimize=True)
    clean_img = Image.open(io.BytesIO(buf.getvalue()))
    clean_img.load()

    meta = {
        "width": orig_w,
        "height": orig_h,
        "brightness": brightness,
        "contrast": contrast,
        "warnings": warnings,
    }
    return clean_img, meta


def _is_retryable(err: Exception) -> bool:
    if isinstance(err, genai_errors.ServerError):
        return True
    msg = str(err).upper()
    return any(code in msg for code in ("500", "502", "503", "504", "UNAVAILABLE", "OVERLOADED"))


def _is_quota(err: Exception) -> bool:
    msg = str(err).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


def generate_gemini_text(contents: list, temperature: float = 0.25) -> str:
    keys = get_api_keys()
    if not keys:
        raise HTTPException(
            status_code=500,
            detail="На сервере не задан GEMINI_API_KEY.",
        )

    quota_hit = False
    last_err: Exception | None = None

    for key in keys:
        client = genai.Client(api_key=key)
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=MODEL,
                    contents=contents,
                    config=types.GenerateContentConfig(temperature=temperature),
                )
                text = (getattr(resp, "text", None) or "").strip()
                if text:
                    return text
                raise RuntimeError("Модель вернула пустой ответ.")
            except Exception as exc:
                last_err = exc
                if _is_quota(exc):
                    quota_hit = True
                    break
                if _is_retryable(exc) and attempt == 0:
                    time.sleep(0.25)
                    continue
                raise HTTPException(status_code=502, detail=f"Ошибка запроса к ИИ: {exc}") from exc

    if quota_hit:
        raise HTTPException(
            status_code=429,
            detail="Исчерпан лимит запросов (429 RESOURCE_EXHAUSTED) по ключу на сервере.",
        )
    raise HTTPException(
        status_code=503,
        detail=f"Сервис ИИ временно недоступен ({type(last_err).__name__}).",
    )


@app.get("/", response_class=HTMLResponse)
def index_page() -> HTMLResponse:
    html_file = BASE_DIR / "index.html"
    if not html_file.exists():
        return HTMLResponse("<h1>index.html не найден</h1>", status_code=404)
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.post("/api/audit")
async def api_audit(
    image: UploadFile = File(...),
    object_type: str = Form(...),
    focus_area: str = Form(...),
    lang: str = Form("ru"),
):
    raw_bytes = await image.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Файл изображения пустой.")

    clean_img, meta = prep_image(raw_bytes, max_side=768)
    out_lang = "казахском" if lang == "kz" else "русском"

    prompt = (
        f"Эксперт-архитектор по нормам РК (СНиП, ҚНжЕ, ҚР ЕЖ). Отвечай строго на {out_lang} языке. "
        f"Объект: {object_type}. Фокус проверки: {focus_area}. "
        "Дай краткий и чёткий разбор в 4 пунктах: "
        "1) что изображено на плане, 2) ошибки и несоответствия нормам, 3) что улучшить, 4) чего не хватает. "
        "Размеры не выдумывай, если они не подписаны на чертеже."
    )

    report = generate_gemini_text([prompt, clean_img], temperature=0.25)
    return {"report": report, "meta": meta}


@app.post("/api/chat")
async def api_chat(
    message: str = Form(...),
    lang: str = Form("ru"),
    history_text: str = Form(""),
    audit_context: str = Form(""),
    image: UploadFile | None = File(None),
):
    q = (message or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Введите вопрос.")

    out_lang = "казахском" if lang == "kz" else "русском"
    aud_part = f"\nКраткий контекст аудита:\n{audit_context[:650]}" if audit_context.strip() else ""
    hist_part = f"\nИстория диалога:\n{history_text[:900]}" if history_text.strip() else ""

    prompt = (
        f"Ты ИИ-ассистент архитектора (нормы РК: СНиП, ҚНжЕ, ҚР ЕЖ). "
        f"Отвечай строго на {out_lang} языке, кратко и по делу.{aud_part}{hist_part}\n"
        f"Вопрос пользователя: {q}"
    )

    payload: list = [prompt]
    if image is not None:
        raw_bytes = await image.read()
        if raw_bytes:
            clean_img, _ = prep_image(raw_bytes, max_side=768)
            payload.append(clean_img)

    answer = generate_gemini_text(payload, temperature=0.4)
    return {"answer": answer}
