# NEONpulse-Cataloger-9B

Writes the catalog note for one commercial: advertiser, product, offer, and the details an archivist
records. Part of the **NEONpulse Archivist** pipeline.

- **Built on:** [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0), QLoRA adapter (4-bit nf4, r16/α32).
- **Status:** v0.1, development. Not yet published.
- **Run name:** `notes-v1-q35-9b-nothink` (earlier runs: `notes-v0`, `notes-v1-1.5b`).
- Score and run with thinking off (`enable_thinking=False`): it was trained that way.

## What it reads
The spot's length, its Whisper transcript, line 21 captions when the tape has them, and tape context
(station, neighbouring spots). Qwen3.5 also reads images, which the on-screen text layer
(`ocr/local_ocr.py`) uses to read phone numbers and prices off the frames.

## Training data
The archive's own catalog notes, cleaned of pipeline bookkeeping (`train/build_sft.py`). A frozen 2%
benchmark (`train/bench_ids.txt`) is never trained on.

## Results (frozen benchmark)
| | Cataloger v0.1 (9B) | 1.5B v1 | 1.5B v0 |
|---|---|---|---|
| First word right (advertiser/station) | **0.848** | 0.717 | 0.72 |
| Word overlap (F1) | **0.615** | 0.483 | 0.39 |
| Exact match | **0.159** | 0.044 | - |

## Limits
- Phone numbers are mostly invented from the transcript alone. The on-screen text layer is the fix; numbers
  carry a confidence and low-confidence ones get a visual re-check (`ocr/recheck.py`).
- Where text can't be made out, it should say so rather than guess.

## Use
Commercials only. It must never recite film or TV dialogue.
