import asyncio
import os
import sys
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image as PILImage
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

app = FastAPI(title="YES Bank Content Generator API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.75,
)

parser = StrOutputParser()
chain = llm | parser

# ── Template paths ────────────────────────────────────────────────────────────

_BACKEND_DIR = Path(__file__).parent
TEMPLATES = {
    "email":    str(_BACKEND_DIR / "templates" / "Email.png"),
    "whatsapp": str(_BACKEND_DIR / "templates" / "Whatsapp.png"),
    "twitter":  str(_BACKEND_DIR / "templates" / "Twitter.png"),
}

# ── Prompts ───────────────────────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    target_role: str
    product_name: str
    context: Optional[str] = ""


SLOGAN_PROMPT = """\
Act as a premium banking copywriter and marketing strategist.

Generate a marketing slogan for our "{product_name} for {target_role}" product. \
The audience consists of highly educated, busy professionals who value efficiency, \
premium service, and financial recognition for their profession.

Because this is for the strictly regulated banking sector, you MUST adhere to these constraints:
1. No "Guaranteed", "Assured", or "100%".
2. No "Cheapest", "Lowest", or "Free".
3. Do not mention specific interest rate percentages or processing fee waivers.
4. Tone must be premium, respectful, professional, and institutional.
5. Organically weave in the word "YES" or the concept of saying yes — keep it subtle and elegant.

Output requirements:
- Exactly ONE slogan.
- Strictly 6 to 10 words maximum.
- Output ONLY the final slogan string — no intro, explanation, quotes, or extra text.\
"""

SMS_PROMPT = """\
Act as a premium banking copywriter and marketing strategist for YES BANK (a major private sector bank).

Generate a marketing text for an SMS campaign promoting our "{product_name}" product aimed at {target_role}s.
{context_block}
Strictly follow these constraints:
1. No "Guaranteed", "Assured", or "100%".
2. No "Cheapest", "Lowest", or "Free".
3. Do not mention specific interest rate percentages or processing fee waivers.
4. Tone must be premium, respectful, professional, and institutional.
5. Organically weave in the word "YES" or the concept of saying yes.

Output requirements:
- Exactly ONE SMS text.
- NO MORE THAN 160 WORDS.
- Output ONLY the final SMS text — no headings, quotes, bullet points, or explanations.\
"""

EMAIL_PROMPT = """\
Act as a premium banking copywriter and marketing strategist for YES BANK (a major private sector bank).

Generate a complete marketing email for our "{product_name}" product aimed at {target_role}s. \
The audience is highly educated, busy professionals who value efficiency, premium service, and financial recognition.
{context_block}
Strictly follow these constraints:
1. No "Guaranteed", "Assured", or "100%".
2. No "Cheapest", "Lowest", or "Free".
3. No specific interest rate percentages — use concepts like "preferential rates" or "concessionary terms".
4. Tone must be premium, respectful, professional, and institutional.
5. Organically weave in the word "YES" or the concept of saying yes — keep it subtle and elegant.

Output ONLY in this exact format (no extra text):
SUBJECT: <crisp subject line, 8-12 words>
BODY: <professional email body, 150-250 words, clear CTA at the end>\
"""

# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/generate/sms")
async def generate_sms(req: GenerateRequest):
    context_block = f"\nAdditional context from the marketer: {req.context}\n" if req.context else ""
    prompt = SMS_PROMPT.format(
        product_name=req.product_name,
        target_role=req.target_role,
        context_block=context_block,
    )
    try:
        sms_text = await chain.ainvoke(prompt)
        sms_text = sms_text.strip()
        return {"sms_text": sms_text, "character_count": len(sms_text)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate/email")
async def generate_email(req: GenerateRequest):
    context_block = f"\nAdditional context from the marketer: {req.context}\n" if req.context else ""
    prompt = EMAIL_PROMPT.format(
        product_name=req.product_name,
        target_role=req.target_role,
        context_block=context_block,
    )
    try:
        output = await chain.ainvoke(prompt)
        output = output.strip()

        subject, body = "", output
        if "SUBJECT:" in output and "BODY:" in output:
            parts = output.split("BODY:", 1)
            subject = parts[0].replace("SUBJECT:", "").strip()
            body = parts[1].strip()

        return {"subject": subject, "body": body}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate/ad")
async def generate_ad(
    image: UploadFile = File(...),
    target_audience: str = Form(...),
    product_type: str = Form(...),
    ad_type: str = Form(...),
):
    if ad_type not in TEMPLATES:
        raise HTTPException(
            status_code=400,
            detail=f"ad_type must be one of: {list(TEMPLATES.keys())}"
        )

    # Read upload and convert to PNG so the ad-generator always receives PNG
    image_bytes = await image.read()
    try:
        pil_img = PILImage.open(BytesIO(image_bytes)).convert("RGB")
        png_buf = BytesIO()
        pil_img.save(png_buf, format="PNG")
        png_bytes = png_buf.getvalue()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as img_tmp:
        img_tmp.write(png_bytes)
        img_path = img_tmp.name

    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as out_tmp:
        output_path = out_tmp.name

    # Generate slogan via LangChain
    slogan_prompt = SLOGAN_PROMPT.format(
        product_name=product_type,
        target_role=target_audience,
    )
    try:
        slogan = await chain.ainvoke(slogan_prompt)
        slogan = slogan.strip()
    except Exception as e:
        for p in (img_path, output_path):
            try: os.unlink(p)
            except OSError: pass
        raise HTTPException(status_code=500, detail=f"Slogan generation failed: {e}")

    # Run bridge in a thread (subprocess.run is blocking; asyncio.to_thread keeps the
    # event loop free and avoids Windows asyncio subprocess limitations)
    bridge = str(_BACKEND_DIR / "ad_generator_bridge.py")
    cmd = [
        sys.executable, bridge,
        "--image",       img_path,
        "--template",    TEMPLATES[ad_type],
        "--output",      output_path,
        "--headline",    product_type.upper(),
        "--subheadline", slogan,
        "--highlight",   target_audience.upper(),
        "--cta",         "APPLY NOW",
    ]

    try:
        proc_result = await asyncio.to_thread(
            subprocess.run, cmd, capture_output=True, text=True
        )
    except Exception as e:
        for p in (img_path, output_path):
            try: os.unlink(p)
            except OSError: pass
        raise HTTPException(status_code=500, detail=f"Bridge launch failed: {e}")

    try:
        os.unlink(img_path)
    except OSError:
        pass

    if proc_result.returncode != 0:
        try: os.unlink(output_path)
        except OSError: pass
        raise HTTPException(
            status_code=500,
            detail=f"Ad generation failed:\n{proc_result.stderr}"
        )

    # Read and return the generated PNG, then clean up
    def iter_file():
        try:
            with open(output_path, "rb") as f:
                yield from iter(lambda: f.read(65536), b"")
        finally:
            try: os.unlink(output_path)
            except OSError: pass

    return StreamingResponse(iter_file(), media_type="image/png")
