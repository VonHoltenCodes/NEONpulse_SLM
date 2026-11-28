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

## Where it fits in the archive flow
The Neon Pulse Archive turns every donated tape into three permanent copies: the DVDs, one YouTube
video per unique spot, and the full tape on archive.org (complete films and episodes also go to Plex).
The flow has ten stages, from intake to archive.org. The Archivist automates the machine part of
stages 2 to 5 for one recording and hands its output to the same tools production uses. It never
publishes anything.

| Stage | Production | The Archivist |
|---|---|---|
| 1 Intake | Trent reports a disc (ID, drive, label notes) | `npslm.intake`: can this file be processed? ok / warn / repair / reject, with the reason |
| 2 Rip and build | rip, remux to `tape.mkv`, doctor, scan, captions, Whisper, proposal | `doctor`, `ffdetect`, `captions`, `transcribe`, `propose`, `layers` (same layers, same `tape.grab/` files) |
| 3 Quality fixes | drift > a few s: retime to 29.97 fps; mean < -34 dB: boost to about -30 dB (60 Hz high-pass, limiter), then transcribe again; retime first | `npslm.quality`, run by intake; the fixes come back as ordered repairs |
| 4 Triage | an agent maps the disc from the picture: breaks, spots, labels, titles, carve ranges, uncertain items | the Splicer finds the breaks; `npslm.fuse` checks its calls against the heuristic; `npslm.rules` applies the clip rules, numbers breaks and spots, and checks titles; the Cataloger writes each spot's note |
| 5 Clip post | cut rows, ClipMeta, staging, catalog | output is `segments.json` rows (start, end, duration, label, break, spot) that clip post reads unchanged |
| 6-10 | Plex, archive move, YouTube, filing, archive.org | not the Archivist's job; they stay with the production tools and Trent |

**Labels** are production's: `commercial` (a clip), `tag` (kept in the record, not uploaded), `show`,
`duplicate` and `skip` (seams, signal loss, music videos). The Splicer decides where spots are; the
rules decide clip or tag, the same way triage does. Under 9.5 s is a tag, except the first clean copy
of a station or network ID. A fragment at a seam or the recording's edge is a tag unless it runs
over 20 s and can be identified. So is an ad made before 1975, or one whose brand can't be identified;
those two facts come from the Cataloger. `duplicate` is a library decision, so new Splicer runs learn
`commercial` for it (`--merge-dups`) and the dedupe step decides.

**Measured against the archive's own records:**
- break numbering matches on 488 of 517 tapes;
- the length and edge rules get tags right 87% of the time and catch 61% of them (the rest need
  the Cataloger's facts);
- 97% of the 8,010 existing titles pass the title check.

**Guardrails, as in production.**
- Commercials only: never recite or describe film or TV dialogue.
- Adult material is mapped as a time range only. It is never described, clipped or uploaded.
- Names go in a note only when they are shown on screen or spoken; a face or voice that is only
  recognised stays unnamed.
- Titles are labelled by broadcast year and are at most 100 characters.
- Nothing goes public without Trent.
- Heavy jobs run at low priority, never on Starbase1, and not on SkyTech while it is busy.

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
