#!/usr/bin/env bash
# Run before every commit: finds big files, secrets, stray checkpoints.
echo "== files over 50 MB (GitHub limit is 100 MB) =="; find . -path ./.git -prune -o -type f -size +50M -print
echo "== staged/untracked checkpoints or data =="; git status --porcelain | grep -E '\.(ckpt|pt|pth|npy|npz)$|^.. (runs|data|wandb)/' || echo none
echo "== possible secrets =="; grep -rInE "(WANDB_API_KEY|api[_-]?key|BEGIN (RSA|OPENSSH) PRIVATE|password)\s*[:=]" --include='*' --exclude-dir=.git --exclude-dir=prh-proof . | grep -v check_repo.sh || echo none
echo "== results CSVs present =="; ls results/*.csv 2>/dev/null || echo "MISSING: run summarize_runs.py"
