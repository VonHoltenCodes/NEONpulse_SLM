# NEONpulse SLM

An open, purpose-built archivist model for broadcast-tape commercial archiving, trained from the Neon Pulse Archive workflow (commercials only). Work in progress.

## Training (v0: spot → catalog note)
`train/` teaches a small instruct model to write the archivist's catalog note for a commercial from its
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
