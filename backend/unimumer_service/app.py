import io
import os
import secrets
from contextlib import asynccontextmanager
from functools import lru_cache
from threading import Lock
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool


MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 60_000_000
MODEL_LOCK = Lock()


@lru_cache(maxsize=1)
def load_model() -> tuple[Any, Any]:
    model_id = os.getenv(
        "UNIMUMER_MODEL_ID",
        "phxember/Uni-MuMER-Qwen2.5-VL-3B",
    ).strip()
    if not model_id:
        raise RuntimeError("UNIMUMER_MODEL_ID must not be empty.")

    import torch
    from transformers import AutoProcessor
    from transformers import Qwen2_5_VLForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def _recognize_image(image: Image.Image) -> str:
    model, processor = load_model()
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image.convert("RGB")},
                {
                    "type": "text",
                    "text": (
                        "Recognize the handwritten or printed mathematical expression "
                        "in this image. Return only valid LaTeX, with no prose or "
                        "Markdown code fences."
                    ),
                },
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[text],
        images=[image.convert("RGB")],
        return_tensors="pt",
    ).to(device)
    with MODEL_LOCK, torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=int(os.getenv("UNIMUMER_MAX_NEW_TOKENS", "512")),
            do_sample=False,
        )
    prompt_length = inputs["input_ids"].shape[-1]
    output = processor.batch_decode(
        generated[:, prompt_length:],
        skip_special_tokens=True,
    )[0]
    latex = output.strip()
    if latex.startswith("```"):
        latex = "\n".join(
            line for line in latex.splitlines()
            if not line.strip().startswith("```")
        ).strip()
    if not latex:
        raise RuntimeError("Uni-MuMER 3B returned an empty prediction.")
    return latex


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    load_model()
    yield


app = FastAPI(title="MathMitra Uni-MuMER 3B OCR", lifespan=lifespan)


def require_api_key(authorization: str | None = Header(default=None)) -> None:
    api_key = os.getenv("UNIMUMER_OCR_API_KEY", "").strip()
    if not api_key:
        return
    expected = f"Bearer {api_key}"
    if authorization is None or not secrets.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Missing or invalid OCR API key.")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": "uni-mumer-3b"}


@app.post("/recognize")
async def recognize(
    request: Request,
    _: None = Depends(require_api_key),
) -> JSONResponse:
    image_bytes = await request.body()
    if not image_bytes:
        raise HTTPException(status_code=422, detail="The image is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="The image must be 10 MB or smaller.",
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Image resolution exceeds the allowed limit.",
                )
            image.load()
            source_image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail="The request is not a readable image.",
        ) from exc

    latex = await run_in_threadpool(_recognize_image, source_image)
    return JSONResponse({"latex": latex})
