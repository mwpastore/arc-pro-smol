"""Open WebUI "External Document Extraction" adapter.

Speaks Open WebUI's contract (PUT /process, raw bytes in, {page_content,
metadata} or a list of those out) and translates to a vision model: images
go straight to it, PDFs are rasterized with poppler and sent one page at a
time, so each page becomes its own retrievable Document.

The OCR call goes to marv, the lab's model router (which resolves the model
to the `vision` service), rather than to the engine directly: routing, a
revocable per-client credential, `:local-only` enforcement and a decision
record per page. Point VLM_URL at the vision service instead and this still
works standalone -- llama.cpp ignores the model field, so the default name
below simply goes unread.

Configuration (environment):
  EXTRACT_API_KEY  bearer key Open WebUI must send (required)
  VLM_KEY          bearer key for the OCR endpoint (required); through marv
                   this is a virtual key, not the engine's own
  VLM_URL          OCR base URL, without the /v1 suffix
                   (default http://vision:8080, this compose's vision service)
  VLM_MODEL        model named on the request (default virtual/vision).
                   Required through marv: a missing model is a 400.
  SSL_CERT_FILE    trust file for the internal CA marv's TLS cert chains to,
                   set in compose. httpx verifies against certifi, which
                   knows nothing about a lab CA, and the Python image has no
                   system store of its own.
"""

import base64
import glob
import os
import subprocess
import tempfile

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

VLM_URL = os.environ.get("VLM_URL", "http://vision:8080")
VLM_KEY = os.environ["VLM_KEY"]
VLM_MODEL = os.environ.get("VLM_MODEL", "virtual/vision")
API_KEY = os.environ["EXTRACT_API_KEY"]

# For RAG the goal is faithful text, not commentary: Open WebUI chunks and
# embeds whatever comes back.
PROMPT = (
    "Extract all text from this document page as plain text, preserving the "
    "layout and structure. Render tables as Markdown. Do not summarize, "
    "translate, or add commentary."
)

IMAGE_TYPES = {
    "image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp",
    "image/tiff", "image/heic", "image/heif",
}

app = FastAPI()


async def ocr(data: bytes, mime: str) -> str:
    """One VLM call through the router; returns the extracted text."""
    b64 = base64.b64encode(data).decode()
    payload = {
        "model": VLM_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]}],
        "max_tokens": 4096,
        "temperature": 0,
    }
    async with httpx.AsyncClient(timeout=900) as client:
        response = await client.post(
            f"{VLM_URL}/v1/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {VLM_KEY}"},
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


def pdf_pages(data: bytes):
    """Rasterize a PDF at 150 dpi; yields (page_number, png_bytes)."""
    with tempfile.TemporaryDirectory() as tmp:
        pdf = os.path.join(tmp, "doc.pdf")
        with open(pdf, "wb") as fh:
            fh.write(data)
        subprocess.run(
            ["pdftoppm", "-png", "-r", "150", pdf, os.path.join(tmp, "page")],
            check=True,
        )
        for path in sorted(glob.glob(os.path.join(tmp, "page-*.png"))):
            with open(path, "rb") as fh:
                yield int(os.path.splitext(path)[0].rsplit("-", 1)[1]), fh.read()


@app.put("/process")
async def process(request: Request):
    if request.headers.get("authorization") != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="bad or missing API key")

    data = await request.body()
    if not data:
        raise HTTPException(status_code=422, detail="empty body")

    filename = request.headers.get("x-filename", "document")
    content_type = (request.headers.get("content-type") or "").split(";")[0].strip()
    # Fall back to the filename's extension when the MIME type is missing or
    # generic (application/octet-stream).
    if content_type in ("", "application/octet-stream", "binary/octet-stream"):
        lowered = filename.lower()
        content_type = {
            ".pdf": "application/pdf", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".webp": "image/webp", ".gif": "image/gif",
            ".tif": "image/tiff", ".tiff": "image/tiff",
        }.get(os.path.splitext(lowered)[1], content_type)

    metadata = {"source": filename, "content_type": content_type}

    if content_type in IMAGE_TYPES:
        return JSONResponse({
            "page_content": await ocr(data, content_type),
            "metadata": metadata,
        })

    if content_type == "application/pdf":
        documents = []
        for page, png in pdf_pages(data):  # sequential: one page at a time on the GPU
            documents.append({
                "page_content": await ocr(png, "image/png"),
                "metadata": {**metadata, "page": page},
            })
        if not documents:
            raise HTTPException(status_code=422, detail="PDF has no pages")
        return JSONResponse(documents)

    raise HTTPException(
        status_code=415,
        detail=f"unsupported content type {content_type!r}; this loader handles images and PDFs",
    )