"""Evaluate local released checkpoints without depending on the parent project."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path


def read_bundle(bundle: Path):
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["files"].items():
        path = (bundle / relative).resolve()
        if not path.is_relative_to(bundle.resolve()):
            raise ValueError(f"Asset outside bundle: {relative}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected["sha256"]:
            raise ValueError(f"Bundle checksum mismatch: {relative}")
    rows = [json.loads(line) for line in (bundle / "fingerprints.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    unique = len({(r["prompt"], r["target_response"]) for r in rows})
    if len(rows) != manifest["sampling"]["samples"] or unique != manifest["sampling"]["unique_pairs"]:
        raise ValueError("Fingerprint counts do not match the manifest.")
    return manifest, rows


def summarize(details, threshold):
    if not details or not all(math.isfinite(row["embedding_similarity"]) for row in details):
        raise ValueError("Expected nonempty, finite similarity results.")
    passed = sum(row["embedding_similarity"] >= threshold for row in details)
    return {"samples": len(details), "passed": passed, "similarity_threshold": threshold,
            "average_embedding_similarity": sum(row["embedding_similarity"] for row in details) / len(details),
            "fsr": passed / len(details), "pass_rate": passed / len(details)}


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=root)
    parser.add_argument("--output", type=Path, default=root / "results")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    print(f"Validating bundle: {bundle}", flush=True)
    from model_assets import ensure_model_assets
    ensure_model_assets(bundle)
    manifest, rows = read_bundle(bundle)

    import random
    import numpy as np
    import torch
    import transformers
    import sentence_transformers
    from sentence_transformers import SentenceTransformer
    from compact import load_compact_model

    settings = manifest["sampling"]
    seed = int(settings["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model, tokenizer = load_compact_model(bundle / "model")
    model.eval()
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    device = next(model.parameters()).device
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(rows), int(settings["batch_size"])):
            batch = rows[start:start + int(settings["batch_size"])]
            inputs = tokenizer([r["prompt"] for r in batch], return_tensors="pt", return_token_type_ids=False,
                               padding=True, truncation=True, max_length=512).to(device)
            generated = model.generate(**inputs, do_sample=True, temperature=float(settings["temperature"]),
                                       top_k=int(settings["top_k"]), top_p=float(settings["top_p"]),
                                       repetition_penalty=1.0, max_new_tokens=int(settings["max_new_tokens"]),
                                       pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
            predictions.extend(tokenizer.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
            print(f"Generated {len(predictions)}/{len(rows)}", flush=True)
    del model
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    encoder = SentenceTransformer(str(bundle / "sentence_encoder"), local_files_only=True)
    predictions = [text.strip() for text in predictions]
    pred_vectors = encoder.encode(predictions, normalize_embeddings=True, convert_to_numpy=True)
    target_vectors = encoder.encode([row["target_response"] for row in rows], normalize_embeddings=True, convert_to_numpy=True)
    details = []
    threshold = float(manifest["similarity_threshold"])
    for index, (row, text, pred, target) in enumerate(zip(rows, predictions, pred_vectors, target_vectors), 1):
        similarity = float(np.dot(pred, target) / (np.linalg.norm(pred) * np.linalg.norm(target) + 1e-12))
        details.append({"index": index, "id": row["id"], "prompt": row["prompt"],
                        "target_response": row["target_response"], "generated_response": text,
                        "embedding_similarity": similarity, "passed": similarity >= threshold})
        print(f"[{index:03d}/{len(rows)}] similarity={similarity:.8f} passed={similarity >= threshold}", flush=True)
    summary = summarize(details, threshold)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {"model_stage": manifest["model_stage"], "sampling": settings,
              "unique_pairs": settings["unique_pairs"], "summary": summary,
              "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                          "transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__,
                          "device": str(device)}, "details": details}
    (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    print(f"Mean similarity: {summary['average_embedding_similarity']:.8f}")
    print(f"FSR: {summary['passed']}/{summary['samples']} = {summary['fsr']:.2%}")
    print(f"Reports: {output}")
