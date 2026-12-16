# EPFL / compute setup checklist

Do not assume IZAR allocation, partition names, reservation limits or GPU models until confirmed.

Before first GPU job:

- Confirm account, scheduler, GPU model/memory, queue limits and permissible wall time.
- Choose compatible pinned PyTorch/CUDA versions for that hardware.
- Identify scratch, datasets, checkpoints and durable results locations.
- Benchmark a CPU 10-batch smoke test and GPU 100-step run before any sweep.
- Log run config, git SHA, dataset version, seed, GPU type, elapsed time and GPU-hours.
- Plan resume/checkpoint behavior and ensure secrets or restricted datasets never enter GitHub.

Add a cluster-specific job script only after the actual compute environment is known.
