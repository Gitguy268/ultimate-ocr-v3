<div align="center">

# Ultimate-ocr-v3

Ultimate-OCR-v2 trained further on FUNSD form fields, with PaddleOCR-VL-1.8 as teacher.

[![CI](https://github.com/Gitguy268/ultimate-ocr-v3/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/ultimate-ocr-v3/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-v3)

</div>
Ultimate-ocr-v3 continues training [Ultimate-OCR-v2](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-v2) on cropped fields from English scanned forms (FUNSD), with [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) as the labelling teacher.

PaddleOCR-VL-1.8 reads every training crop with its own `OCR:` prompt. When its text matches the human annotation after removing whitespace, the student learns Paddle's transcription, line breaks included. When they disagree, or Paddle fails on a crop, the student learns the human reference and sees that field a second time. The run uses up to 24 fields per FUNSD training page (about 3,500 fields, against 894 for v2) and rank-8 LoRA on the language layers, merged into the weights afterwards.

## Weights

The trained weights are on [Hugging Face](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-v3), with [GGUF](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-v3-GGUF), [MLX](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-v3-MLX) and [OpenVINO](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-v3-OpenVINO) versions. To download them (`pip install huggingface_hub` gives you `hf`):

```sh
hf download Lucasgitguy-co/Ultimate-OCR-v3 --local-dir Ultimate-ocr-v3
```

## Train on Modal

Run `./train-on-sd.sh --smoke` first. It scores Xiaomi-OCR-0-Mirage, Ultimate-OCR-v2 and PaddleOCR-VL-1.8 on the 200 test crops and times one training step, which costs a few cents. Then `./train-on-sd.sh` submits the full A10G job (six-hour timeout, resumable) and downloads the merged model, processor, inference script, evaluation and predictions into `runs/<run>/Ultimate-ocr-v3`, verifying file hashes. Stages and optimizer checkpoints live on the Modal volume `ultimate-ocr-v3`. If the client disconnects, run the same command again after the remote job ends.

## Measurement

All models are scored in the same image (Transformers 5.25.0) with greedy decoding. `test_200` is v2's held-out set: four fields per official FUNSD test page, seed 7231. `test_wide` takes sixteen fields per page and contains those 200. The report gives case-sensitive character error rate and exact match after whitespace normalisation. The release gate is a lower character error rate than v2 on `test_200`.

Results of run `f1b4cceb4c7a26cbc3d0` (3,541 training fields; Paddle agreed with the annotation on 2,992 and failed on none):

| Model | CER, test_200 | Exact, test_200 | CER, test_wide (797) | Exact, test_wide |
|---|---:|---:|---:|---:|
| Xiaomi-OCR-0-Mirage | 5.77% | 64.5% | 5.03% | 69.4% |
| Ultimate-OCR-v2 | 3.79% | 74.5% | 3.23% | 78.7% |
| PaddleOCR-VL-1.8 | 4.19% | 73.0% | 3.46% | 77.5% |
| Ultimate-ocr-v3 | 3.71% | 74.0% | 3.22% | 78.8% |

The gate passed, but only by 2 edits out of 2,721 characters (1 edit out of 9,979 on the wide set), so v3 and v2 are effectively tied. Their errors differ. On the 797 wide-set fields, comparing only fields where they score differently: where the letters and digits differ, v3 is better on 28 fields and worse on 11 ("12/" instead of "127", "YOU" instead of "YOG"). Where only punctuation differs, v3 is better on 14 and worse on 43, mostly by dropping a trailing colon, comma or full stop that v2 kept.

The likely cause is the revisit rule. Of the 549 training fields where Paddle disagreed with the annotation, 101 were Paddle reading a trailing punctuation mark that the FUNSD label leaves out. Those fields were trained on the label without the mark, and trained twice. A next run should accept Paddle's text when the two differ only in punctuation, or should not revisit those fields.

Paddle never changed a target character: its text is used only when its non-whitespace characters equal the annotation's. Its effect is line breaks and the choice of which fields to repeat, so most of the change from v2 comes from training on about four times as many human-labelled fields. PaddleOCR-VL-1.8 itself often picks up stray characters from the crop edges.

These numbers cover field transcription only. Full-page reading order, tables, formulas and multilingual OCR need their own benchmarks.

## Run inference

From the downloaded model folder: `python mirage_ocr.py scan.png --model . --backend transformers --task text --no-mirage`, with Torch 2.14.0, torchvision 0.29.0, Transformers 5.25.0 and Pillow. For Mirage bounding boxes, install rapidfuzz, huggingface_hub and cactus-compute 4.2.0 and replace `--no-mirage` with `--json`.

The model revisions and the dataset are pinned in `training.py`. Licences and sources are listed in NOTICE.
