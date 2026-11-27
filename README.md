# NEONpulse SLM

Exploration toward an open, purpose-built **archivist model**: given the signal layers from a
commercial_grab capture (black frames, silence, line 21 CC, Whisper), make the decisions the
human + reasoning-model review makes today (breaks, spot boundaries, tag / duplicate / skip
labels, and a catalog note per spot). Commercials only; never trained to recite program dialogue.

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
