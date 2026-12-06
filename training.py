"""Ultimate-ocr-v3: continue Ultimate-OCR-v2 on every FUNSD field with PaddleOCR-VL-1.8 as teacher."""
import hashlib
import io
import json
import random
import shutil
import time
from pathlib import Path

import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein
from transformers import AutoModelForImageTextToText, AutoProcessor

from mirage_ocr import PROMPTS, prepare_image, raw_prompt

STUDENT = ("Lucasgitguy-co/Ultimate-OCR-v2", "9b9540249a8fbf5fcb2adb25ef6286106f76ba8f")
ORIGINAL = ("Lucasgitguy-co/Xiaomi-OCR-0-Mirage", "b8cca5412d8e1359cefe8e635898aeef05bec88a")
TEACHER = ("PaddlePaddle/PaddleOCR-VL-1.8", "ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f")
DATA = "nielsr/funsd"
DATA_REV = "7e7eeeedd84ce86540eb83cbbf7c75a3fcc7c7a5"
SEED = 7231
TRAIN_PER_PAGE = 24  # ~3,500 fields; user chose the capped run over all 9,569
TEST_SMALL, TEST_WIDE = 4, 16  # 4 per page is v2's 200-crop test; 16 is a superset of it


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    pending.replace(path)


def fields(row):
    # The source encodes entities as B/I pairs 1/2, 3/4, 5/6. O tokens stand alone.
    groups = []
    previous = None
    for word, box, tag in zip(row["words"], row["bboxes"], row["ner_tags"], strict=True):
        if tag not in (2, 4, 6) or previous not in (tag - 1, tag):
            groups.append([])
        groups[-1].append((word, box))
        previous = tag
    page = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
    for pos, group in enumerate(groups):
        words, boxes = zip(*group)
        label = " ".join(" ".join(words).split())
        left, top, right, bottom = zip(*boxes)
        x0 = max(0, int(min(left) * page.width / 1000) - 2)
        y0 = max(0, int(min(top) * page.height / 1000) - 2)
        x1 = min(page.width, round(max(right) * page.width / 1000) + 2)
        y1 = min(page.height, round(max(bottom) * page.height / 1000) + 2)
        if 2 <= len(label) <= 120 and x1 > x0 and y1 > y0:
            yield pos, label, page.crop((x0, y0, x1, y1))


def examples(split, per_page):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    source = hf_hub_download(DATA, f"data/{split}-00000-of-00001.parquet",
                             repo_type="dataset", revision=DATA_REV)
    rows = []
    for batch in pq.ParquetFile(source).iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        page_id = f"{split}/{row['id']}"
        candidates = list(fields(row))
        random.Random(f"{SEED}/{page_id}").shuffle(candidates)
        for pos, label, image in candidates[:per_page]:
            rows.append((f"{page_id}/{pos}", label, image))
    if not rows:
        raise ValueError(f"No usable crops in {split}")
    return rows


def student_inputs(processor, image, target=None):
    prompt = raw_prompt(PROMPTS["text"])
    image = prepare_image(image)
    batch = processor(text=[prompt], images=[image], return_tensors="pt")
    if target is None:
        return batch
    # Append tokens directly so a BPE boundary cannot change the final prompt token.
    suffix = processor.tokenizer.encode(target, add_special_tokens=False)
    suffix.append(processor.tokenizer.convert_tokens_to_ids("<|im_end|>"))
    answer = torch.tensor([suffix])
    prefix = batch["input_ids"]
    batch["labels"] = torch.cat([torch.full_like(prefix, -100), answer], dim=1)
    batch["input_ids"] = torch.cat([prefix, answer], dim=1)
    batch["attention_mask"] = torch.cat([batch["attention_mask"], torch.ones_like(answer)], dim=1)
    if "mm_token_type_ids" in batch:
        batch["mm_token_type_ids"] = torch.cat([batch["mm_token_type_ids"], torch.zeros_like(answer)], dim=1)
    return batch


def teacher_inputs(processor, image):
    # The PaddleOCR-VL-1.8 card's own element-level call: "OCR:" prompt, 1280*28*28 pixel cap.
    message = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "OCR:"}]}]
    size = {"shortest_edge": processor.image_processor.size["shortest_edge"], "longest_edge": 1280 * 28 * 28}
    return processor.apply_chat_template(message, add_generation_prompt=True, tokenize=True, return_dict=True,
                                         return_tensors="pt", processor_kwargs={"images_kwargs": {"size": size}})


@torch.inference_mode()
def recognize(model, processor, batch):
    batch = batch.to(model.device)
    # Paddle's config sets use_cache false; without the cache every token re-runs the image prefill.
    generated = model.generate(**batch, do_sample=False, max_new_tokens=160, repetition_penalty=1.0, use_cache=True)
    return processor.decode(generated[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def load_model(repo, rev=None, device="cuda"):
    model = AutoModelForImageTextToText.from_pretrained(repo, revision=rev, dtype=torch.bfloat16)
    return model.to(device).eval(), AutoProcessor.from_pretrained(repo, revision=rev)


def teacher_read(model, proc, image):
    try:
        return recognize(model, proc, teacher_inputs(proc, image))
    except Exception as error:  # a tiny crop must not crash every resumed run on the same field
        print(f"Teacher failed on a {image.size} crop: {error!r}", flush=True)
        return None


def teacher_labels(rows, root, commit):
    path = root / "teacher.json"
    labels = json.loads(path.read_text()) if path.exists() else {}
    missing = [row for row in rows if row[0] not in labels]
    if missing:
        model, proc = load_model(*TEACHER)
        for count, (key, reference, image) in enumerate(missing, 1):
            prediction = teacher_read(model, proc, image)
            # Keep teacher line breaks only when every non-whitespace character matches the annotation.
            agrees = prediction is not None and "".join(prediction.split()) == "".join(reference.split())
            labels[key] = {"teacher": prediction, "target": prediction if agrees else reference, "agrees": agrees}
            if count % 256 == 0 or count == len(missing):
                write_json(path, labels)
                commit()
                print(f"Paddle transcribed {len(labels)}/{len(rows)} fields", flush=True)
        del model
        torch.cuda.empty_cache()
    failures = sum(item["teacher"] is None for item in labels.values())
    if failures > len(labels) // 20:
        raise RuntimeError(f"PaddleOCR-VL failed on {failures} of {len(labels)} crops")
    return labels


def add_adapter(model):
    from peft import LoraConfig, get_peft_model

    projections = ["q_proj", "v_proj", "o_proj", "down_proj"]
    targets = [name for name, _ in model.named_modules()
               if ".language_model.layers." in name and name.split(".")[-1] in projections]
    if not targets:
        raise RuntimeError("Could not locate Xiaomi language-model projections")
    return get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=targets, lora_dropout=0.0))


def train_step(model, processor, group, labels):
    for key, _, image in group:
        inputs = student_inputs(processor, image, labels[key]["target"]).to(model.device)
        loss = model(**inputs, use_cache=False).loss
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss for {key}")
        (loss / len(group)).backward()


def fit(model, processor, rows, labels, root, commit):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    model = add_adapter(model).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=4e-5)
    # Revisit gold-labelled examples on which the teacher made a character error once.
    order = rows + [row for row in rows if not labels[row[0]]["agrees"]]
    random.Random(SEED).shuffle(order)
    start = 0
    checkpoint = root / "progress.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["next"]
    for first in range(start, len(order), 8):
        group = order[first:first + 8]
        optimizer.zero_grad(set_to_none=True)
        train_step(model, processor, group, labels)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        done = first + len(group)
        if done % 512 == 0 or done == len(order):
            pending = root / "progress.tmp"
            torch.save({"adapter": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(),
                        "next": done}, pending)
            pending.replace(checkpoint)
            commit()
            print(f"Trained on {done}/{len(order)} examples", flush=True)
    return model.eval().merge_and_unload()


def predict(name, rows, root, commit, load, read):
    """Read `rows` with one model, caching per model so reruns and the smoke test share work."""
    path = root / f"predictions-{name}.json"
    cached = json.loads(path.read_text()) if path.exists() else {}
    missing = [row for row in rows if row[0] not in cached]
    if missing:
        model, proc = load()
        for key, _, image in missing:
            cached[key] = read(model, proc, image)
        write_json(path, cached)
        commit()
        del model
        torch.cuda.empty_cache()
    return {key: cached[key] for key, _, _ in rows}


def read_student(model, proc, image):
    return recognize(model, proc, student_inputs(proc, image))


def read_teacher(model, proc, image):
    return teacher_read(model, proc, image) or ""


def metrics(rows, predictions):
    edits = chars = exact = 0
    for key, reference, _ in rows:
        prediction = " ".join(predictions[key].split())
        edits += Levenshtein.distance(reference, prediction)
        chars += len(reference)
        exact += reference == prediction
    return {"fields": len(rows), "characters": chars, "edits": edits,
            "cer": edits / chars, "exact_match": exact / len(rows)}


def compare(root, commit, rows, extra=()):
    models = {"xiaomi-ocr-0-mirage": (lambda: load_model(*ORIGINAL), read_student),
              "ultimate-ocr-v2": (lambda: load_model(*STUDENT), read_student),
              "paddleocr-vl-1.8": (lambda: load_model(*TEACHER), read_teacher), **dict(extra)}
    predictions = {name: predict(name, rows, root, commit, load, read) for name, (load, read) in models.items()}
    small = {k for k, _, _ in examples("test", TEST_SMALL)}
    subsets = {"test_200": [r for r in rows if r[0] in small], "test_wide": rows}
    return predictions, {label: {name: metrics(subset, p) for name, p in predictions.items()}
                         for label, subset in subsets.items()}


def smoke(root, commit):
    """Cheap gate before the full run: zero-shot scores and timings, one LoRA step on v2."""
    root.mkdir(parents=True, exist_ok=True)
    test = examples("test", TEST_SMALL)
    started = time.time()
    _, scores = compare(root, commit, test)
    timings = {"zero_shot_three_models_s": round(time.time() - started)}
    train = sorted(examples("train", TRAIN_PER_PAGE), key=lambda row: row[2].width * row[2].height)
    model, proc = load_model(*TEACHER)
    started = time.time()
    tiny = [(key, ref, teacher_read(model, proc, image), image.size) for key, ref, image in train[:10]]
    timings["teacher_10_smallest_s"] = round(time.time() - started, 1)
    del model
    model, proc = load_model(*STUDENT)
    model = add_adapter(model).train()
    started = time.time()
    train_step(model, proc, train[-8:], {key: {"target": ref} for key, ref, _ in train[-8:]})
    timings["lora_step_8_largest_s"] = round(time.time() - started, 1)
    report = {"train_fields": len(train), "scores": scores["test_200"], "timings": timings,
              "teacher_on_smallest": [list(map(str, item)) for item in tiny]}
    print(json.dumps(report, indent=2), flush=True)
    return report


def train(root, commit):
    torch.manual_seed(SEED)
    root.mkdir(parents=True, exist_ok=True)
    output = root / "Ultimate-ocr-v3"
    receipt = root / "files.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    rows = examples("train", TRAIN_PER_PAGE)
    labels = teacher_labels(rows, root, commit)
    if not output.joinpath("model.safetensors").exists():
        model, proc = load_model(*STUDENT)
        merged = fit(model, proc, rows, labels, root, commit)
        output.mkdir(exist_ok=True)
        merged.save_pretrained(output)
        proc.save_pretrained(output)
        del model, merged
        torch.cuda.empty_cache()
        commit()
    for name in ("mirage_ocr.py", "LICENSE", "NOTICE"):
        shutil.copyfile(Path(__file__).with_name(name), output / name)
    test = examples("test", TEST_WIDE)
    # The candidate is scored after reloading the exported folder, as users will load it.
    predictions, scores = compare(root, commit, test,
                                  {"ultimate-ocr-v3": (lambda: load_model(str(output)), read_student)})
    v2, v3 = scores["test_200"]["ultimate-ocr-v2"], scores["test_200"]["ultimate-ocr-v3"]
    report = {"student": list(STUDENT), "original": list(ORIGINAL), "teacher": list(TEACHER),
              "dataset": [DATA, DATA_REV], "seed": SEED, "train_fields": len(rows),
              "teacher_agreements": sum(x["agrees"] for x in labels.values()),
              "teacher_failures": sum(x["teacher"] is None for x in labels.values()),
              "scores": scores, "gate": "v3 CER < v2 CER on test_200", "gate_passed": v3["cer"] < v2["cer"]}
    write_json(output / "evaluation.json", report)
    write_json(output / "predictions.json", [{"id": k, "reference": ref, **{n: p[k] for n, p in predictions.items()}}
                                             for k, ref, _ in test])
    files = {}
    for file in sorted(output.iterdir()):
        if file.is_file():
            with file.open("rb") as stream:
                files[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(receipt, files)
    commit()
    print(json.dumps(report, indent=2), flush=True)
    return files
