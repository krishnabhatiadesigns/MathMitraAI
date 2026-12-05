"""Fine-tune TrOCR on a prepared PDF handwriting bundle.

The PDF bundle is weakly aligned. Training is fail-closed unless the caller
explicitly opts in with --allow-weak-supervision. CUDA is required.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)

ROOT = Path(__file__).resolve().parents[2]


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, 1):
        current = [row]
        for column, right_char in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


class OCRDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        indices: list[int],
    ) -> None:
        self.images = images
        self.labels = labels
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> dict:
        index = self.indices[position]
        image = Image.fromarray(self.images[index]).convert("RGB")
        return {"image": image, "text": str(self.labels[index])}


def build_collate(processor: TrOCRProcessor, max_target_length: int):
    def collate(batch: list[dict]):
        pixel_values = processor(
            images=[item["image"] for item in batch],
            return_tensors="pt",
        ).pixel_values
        encoded = processor.tokenizer(
            [item["text"] for item in batch],
            padding=True,
            truncation=True,
            max_length=max_target_length,
            return_tensors="pt",
        )
        labels = encoded.input_ids
        labels[labels == processor.tokenizer.pad_token_id] = -100
        return pixel_values, labels

    return collate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune TrOCR on a prepared handwriting bundle."
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=ROOT / "ml" / "artifacts" / "pdf_weak_handwriting_ocr.npz",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument(
        "--allow-weak-supervision",
        action="store_true",
        help="Explicitly permit training on heuristic page-line alignment.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "ml" / "artifacts" / "pdf_trocr_finetuned",
    )
    args = parser.parse_args()

    if not args.bundle.is_file():
        raise FileNotFoundError(f"Bundle not found: {args.bundle}")

    with np.load(args.bundle, allow_pickle=False) as bundle:
        required = {"images", "text", "splits", "sample_ids", "sources", "metadata"}
        missing = required - set(bundle.files)
        if missing:
            raise ValueError(f"Bundle is missing arrays: {sorted(missing)}")
        images = bundle["images"].astype(np.uint8, copy=False)
        labels = bundle["text"].astype(str)
        splits = bundle["splits"].astype(str)
        metadata = json.loads(str(bundle["metadata"]))

    if not args.allow_weak_supervision:
        raise RuntimeError(
            "Refusing to train on weak supervision. Manually review and verify "
            "line crops and labels, then rebuild with verified=true."
        )
    if metadata.get("supervision") != "weak_page_line_alignment":
        raise RuntimeError("The bundle is not the expected weak PDF bundle.")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required. Run this script in a GPU Colab runtime "
            "or on a CUDA-enabled workstation."
        )

    row_count = len(images)
    if not all(len(values) == row_count for values in (labels, splits)):
        raise ValueError("Bundle arrays have inconsistent row counts.")
    if set(splits) != {"train", "valid", "test"}:
        raise ValueError(f"Unexpected splits: {sorted(set(splits))}")

    processor = TrOCRProcessor.from_pretrained(
        "microsoft/trocr-small-handwritten"
    )
    model = VisionEncoderDecoderModel.from_pretrained(
        "microsoft/trocr-small-handwritten"
    )
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.config.max_length = 256
    model.config.early_stopping = True
    model.config.no_repeat_ngram_size = 3
    model.config.num_beams = 4

    device = torch.device("cuda")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    indices = {
        split: np.flatnonzero(splits == split).tolist()
        for split in ("train", "valid", "test")
    }
    collate = build_collate(processor, 256)
    loaders = {
        split: DataLoader(
            OCRDataset(images, labels, indices[split]),
            batch_size=args.batch_size,
            shuffle=split == "train",
            collate_fn=collate,
        )
        for split in ("train", "valid", "test")
    }

    best_valid_loss = float("inf")
    history = []
    patience = 2
    waiting = 0
    best_model_path = args.output / "best_model.pt"
    args.output.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for pixel_values, target_ids in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            output = model(
                pixel_values=pixel_values.to(device),
                labels=target_ids.to(device),
            )
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(output.loss.detach().cpu()))

        model.eval()
        valid_losses = []
        with torch.no_grad():
            for pixel_values, target_ids in loaders["valid"]:
                output = model(
                    pixel_values=pixel_values.to(device),
                    labels=target_ids.to(device),
                )
                valid_losses.append(float(output.loss.cpu()))

        train_loss = float(np.mean(train_losses))
        valid_loss = float(np.mean(valid_losses))
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_loss": valid_loss,
            }
        )
        print(
            f"epoch={epoch:02d} "
            f"train_loss={train_loss:.4f} "
            f"valid_loss={valid_loss:.4f}"
        )
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(model.state_dict(), best_model_path)
            waiting = 0
        else:
            waiting += 1
        if waiting >= patience:
            break

    if not best_model_path.is_file():
        raise RuntimeError("No validation checkpoint was saved.")
    model.load_state_dict(torch.load(best_model_path, map_location="cpu"))
    model.to(device).eval()

    predictions: list[str] = []
    references: list[str] = []
    with torch.no_grad():
        for pixel_values, _ in loaders["test"]:
            generated = model.generate(
                pixel_values=pixel_values.to(device),
                num_beams=4,
                max_length=256,
            )
            predictions.extend(processor.batch_decode(generated, skip_special_tokens=True))

    test_indices = indices["test"]
    references = [str(labels[index]) for index in test_indices]
    exact_match = float(
        np.mean([reference == prediction for reference, prediction in zip(references, predictions)])
    )
    edit_total = sum(
        edit_distance(reference, prediction)
        for reference, prediction in zip(references, predictions)
    )
    reference_chars = sum(len(reference) for reference in references)

    report = {
        "model": "microsoft/trocr-small-handwritten",
        "bundle": str(args.bundle),
        "supervision": "weak_page_line_alignment",
        "verified": False,
        "training_allowed_explicitly": True,
        "test_examples": len(references),
        "exact_match": exact_match,
        "character_error_rate": edit_total / max(reference_chars, 1),
        "history": history,
        "limitations": (
            "Experimental weak-supervision run; line/crop alignment was heuristic "
            "and labels were not independently verified."
        ),
    }
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)
    report_path = args.output / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
