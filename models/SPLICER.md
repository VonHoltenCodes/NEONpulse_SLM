# NEONpulse-Splicer-1.5B

Finds the commercial breaks on a digitized broadcast tape: where each break starts and stops, and where
one spot ends and the next begins. Part of the **NEONpulse Archivist** pipeline.

- **Built on:** [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache-2.0), QLoRA adapter (r16/α32).
- **Status:** v0.1, development. Not yet published.
- **Run name:** `breaks-slide-1.5b` (earlier runs: `breaks-1.5b`, `breaks-q35-9b`).

## What it reads
It never sees the picture or hears the sound directly. It reads a timed log of signals for a 3-minute window:
black frames, silence, the Whisper transcript, line 21 captions and the heuristic's proposed breaks. It
answers with one `start-end label` line per segment (show, commercial, promo, bumper, ...). A whole tape is
read in overlapping windows and the answers are stitched into one timeline (`train/eval_tapes.py`).

## Training data
Sliding windows over the archive's hand-checked tapes, with the archivist's final cuts as the answers
(`train/eval_tapes.py build --split train --random-offset --show-keep 0.3`): 13,950 windows, 1 epoch.
Breaks fall anywhere in a window and many windows are plain show, so the model has to read the signals
rather than a layout. The 17 benchmark tapes (`train/bench_tapes_breaks.txt`) are never trained on.

## Results (17 held-out tapes, whole-tape pass)
| | Splicer v0.1 | Heuristic |
|---|---|---|
| Boundaries within 1.5 s (F1) | **0.60** | 0.39 |
| Tape time labelled correctly | **0.95** | 0.93 |
| Marked commercial time that is commercial (precision) | **0.73** | 0.45 |
| Commercial time found (recall) | 0.67 | **0.73** |
| Commercials with both ends right | 0.77 | **0.81** |

## Limits
- Cautious: misses about a third of the commercial time. Planned fix: fuse with the heuristic as a weighted layer.
- Weak on some tapes (Donated-TVH9A, Donated-TVH66C).
- Learned from US NTSC broadcasts of the 1980s-2000s.

## Use
Commercials only. It segments a recording; it does not transcribe, store or reproduce programme content.
