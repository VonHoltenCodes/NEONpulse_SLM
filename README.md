# NEONpulse Archivist

Open models for archiving TV commercials from digitized broadcast tapes, trained from the Neon Pulse
Archive workflow. Drop in one recording; the Archivist checks it, finds and carves the commercials, and
catalogs them. Commercials only: it never recites film or TV dialogue. Work in progress. GPLv3.

## The models
| Model | Job | Built on | Card |
|---|---|---|---|
| **NEONpulse-Splicer-1.5B** | Finds the breaks: where each commercial starts and stops | Qwen2.5-1.5B-Instruct | [models/SPLICER.md](models/SPLICER.md) |
| **NEONpulse-Cataloger-9B** | Writes each commercial's catalog note; reads on-screen text | Qwen3.5-9B | [models/CATALOGER.md](models/CATALOGER.md) |

Both are QLoRA adapters on open-weight base models and run on one consumer GPU. The pipeline around them
(`npslm/`: intake check, signal layers, captions, transcription) is the NEONpulse Archivist.

New training runs are named after the model: `splicer-<version>` and `cataloger-<version>`. Earlier runs
kept their old names (`breaks-*` = Splicer, `notes-*` = Cataloger).

## extract_corrections.py
Read-only over every `*.grab` folder (~/Videos/DVD_Projects + /media/devbase1/ARCHIVE_V0*/tapes,
deduped by real path). Rebuilds each tape's heuristic proposal exactly (`propose.build_segments`,
default params, verified against `breaks.md`), diffs it with the final `segments.json`, and writes
`dataset/` (segments.jsonl, boundaries.jsonl, tapes.jsonl, report.md). Re-run any time; ~1 min.

`dataset/` holds transcript text: keep it private until a release review.

## Session logs
Claude Code session logs (the reasoning behind corrections) are mirrored to
`/media/devbase1/ARCHIVE_V03/claude-sessions/devbase1/` (first copy 2026-11-27; logs before
2026-09-05 were already gone). Retention set to `cleanupPeriodDays: 36500`. Logs contain
secrets/personal data: NEVER publish raw; extract archive decisions only.
Refresh: `rsync -a ~/.claude/projects ~/.claude/history.jsonl ~/.claude/file-history /media/devbase1/ARCHIVE_V03/claude-sessions/devbase1/`

## Training (v0: spot → catalog note)
`train/` teaches the Cataloger to write the archivist's catalog note for a commercial from its
length, Whisper transcript and line 21 captions. Training runs on SkyTech's WSL (RTX 5070 Ti 16 GB) in
`~/neonpulse-slm/.venv` (uv, Python 3.12, torch cu128, transformers/peft/trl/bitsandbytes).

```sh
python3 extract_corrections.py          # dataset/   (all tapes)
python3 train/build_sft.py              # sft/train.jsonl + sft/bench.jsonl
train/skytech.sh python train/eval_bench.py --name base-qwen2.5-1.5b                 # stock baseline
train/skytech.sh python train/train_lora.py --name notes-v0                          # QLoRA fine-tune
train/skytech.sh python train/eval_bench.py --name notes-v0 --adapter runs/notes-v0/adapter
```

- **Note cleaning:** pipeline-state phrases the tape can't reveal ("not in library", "first airing", "keep",
  "checked 25/50/75%", black-frame counts) and clauses comparing with the clip library are removed;
  filename-only notes are dropped. Spot lengths stay (the model is given the length).
- **Frozen benchmark:** `train/bench_ids.txt` (spot ids only, no text) was drawn once by hash (~2%). It never
  changes, so runs stay comparable while new tapes keep adding training rows.
- **Metrics:** `lead_match` (first word = advertiser/station), `token_f1` (word overlap), `exact`.
- Runs land in `~/neonpulse-slm/runs/<name>/` on SkyTech: adapter, `run.json`, benchmark predictions + metrics.
- Base model default `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0). Mind licenses when swapping: Qwen2.5-3B is not Apache.

## Roadmap
- **On-screen text layer (OCR) per tape.** Phone numbers, prices, addresses, store names and taglines are
  often shown but never spoken, and only ~29% of commercial spots have line 21 captions. Sample a few frames
  per segment, read the text (OCR or a vision model; Qwen3.5 reads images natively) and store it per tape as
  `tape.grab/onscreen.json` with timings, next to `captions.json` and `transcript.json`. Then feed it to both
  tasks: catalog notes (real numbers instead of invented ones) and break review (end cards, "back to the show"
  bumpers). It also lays groundwork for the ad-history research (prices, CGI/visual style).
