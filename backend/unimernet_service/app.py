import io
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, AsyncIterator

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from .normalization import normalize_formula_polarity


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(WORKSPACE_ROOT / ".env")

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 60_000_000
MODEL_LOCK = Lock()


@lru_cache(maxsize=1)
def load_recognizer() -> tuple[Any, Any, Any]:
    model_path_value = os.getenv("UNIMERNET_MODEL_PATH", "").strip()
    if not model_path_value:
        raise RuntimeError("Set UNIMERNET_MODEL_PATH to the local UniMERNet checkpoint.")

    model_path = Path(model_path_value).expanduser().resolve()
    weights_path = model_path / "pytorch_model.pth"
    if not model_path.is_dir() or not weights_path.is_file():
        raise RuntimeError(
            f"UniMERNet checkpoint must contain pytorch_model.pth: {model_path}"
        )

    try:
        cpu_threads = int(os.getenv("UNIMERNET_CPU_THREADS", "2"))
        max_seq_len = int(os.getenv("UNIMERNET_MAX_SEQ_LEN", "384"))
    except ValueError as exc:
        raise RuntimeError("UniMERNet CPU thread and sequence settings must be integers.") from exc
    if not 1 <= cpu_threads <= 32:
        raise RuntimeError("UNIMERNET_CPU_THREADS must be between 1 and 32.")
    if not 1 <= max_seq_len <= 1536:
        raise RuntimeError("UNIMERNET_MAX_SEQ_LEN must be between 1 and 1536.")

    import torch
    from omegaconf import OmegaConf
    from unimernet.models import UniMERModel
    from unimernet.processors import load_processor

    torch.set_num_threads(cpu_threads)
    model_config = OmegaConf.create(
        {"model_name": str(model_path), "max_seq_len": max_seq_len}
    )
    tokenizer_config = OmegaConf.create({"path": str(model_path)})
    model = UniMERModel(
        model_name=str(model_path),
        model_config=model_config,
        tokenizer_name=str(model_path),
        tokenizer_config=tokenizer_config,
    )

    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise RuntimeError("UniMERNet checkpoint has an unsupported format.")
    state_dict = checkpoint.get("model", checkpoint)
    if not isinstance(state_dict, dict):
        raise RuntimeError("UniMERNet checkpoint does not contain model weights.")
    model.load_state_dict(state_dict, strict=True)
    model.to(torch.device("cpu")).float().eval()

    processor = load_processor(
        "formula_image_eval",
        OmegaConf.create({"image_size": [192, 672]}),
    )
    return model, processor, torch


def _recognize_image(image: Image.Image) -> str:
    model, processor, torch = load_recognizer()
    gray_image = np.asarray(image.convert("L"))
    prepared_image = Image.fromarray(normalize_formula_polarity(gray_image)).convert("RGB")
    image_tensor = processor(prepared_image).unsqueeze(0).to(torch.device("cpu"))

    with MODEL_LOCK, torch.inference_mode():
        output = model.generate({"image": image_tensor})
    predictions = output.get("pred_str")
    if (
        not isinstance(predictions, (list, tuple))
        or not predictions
        or not isinstance(predictions[0], str)
    ):
        raise RuntimeError("UniMERNet returned an invalid prediction.")
    return predictions[0].strip()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    load_recognizer()
    yield


app = FastAPI(title="MathMitra UniMERNet OCR", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": "unimernet"}


@app.post("/recognize")
async def recognize(request: Request) -> JSONResponse:
    image_bytes = await request.body()
    if not image_bytes:
        raise HTTPException(status_code=422, detail="The image is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="The image must be 10 MB or smaller.")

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
        raise HTTPException(status_code=422, detail="The request is not a readable image.") from exc

    latex = await run_in_threadpool(_recognize_image, source_image)
    return JSONResponse({"latex": latex})
