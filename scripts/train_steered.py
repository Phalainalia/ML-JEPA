"""Train a prh-proof text LeJEPA with EMD steering, without editing prh-proof.

Usage (from anywhere; prh-proof is found next to ML-JEPA by default):

    python scripts/train_steered.py --ot-teacher <good run>/checkpoints/epoch=9-....ckpt --ot-weight 1.0 \
        -- --modality text --arch small --epochs 10 ...  (the usual train.py arguments, unchanged)

What it adds to prh-proof's train.py, only for the run it launches:
    loss = LeJEPA loss + ot_weight * D(student cloud, frozen teacher cloud)
computed every step on the global views of the batch (the teacher sees the same views). Two choices of D:
  --ot-loss sliced      sliced Wasserstein-2: project both clouds on random directions, sort, compare.
                        Matches the *shape* of the two clouds, not which caption sits where.
  --ot-loss neighbours  KL between the two neighbour distributions (softmax of within-batch cosine similarities).
                        Matches *who is near whom*; rotation-free.
Everything else (data, views, optimizer, validation, embeddings written to disk, run directory) is prh-proof's own.
The --ot-* and --init-from values are stored in the run's hparams.

With --init-from <checkpoint> the run starts from an earlier run's weights instead of a random initialisation
(used for the warm-up experiment: one mixed epoch first, then bad views only); it works with or without steering.

How: prh-proof's train.py builds its networks in build_networks() and reads its arguments in parse_args().
This script imports train.py, wraps those two functions, and calls train.main(). No file of prh-proof changes.
"""

import argparse
import copy
import os
import sys
from pathlib import Path

import torch

DEFAULT_PRH = Path(__file__).resolve().parents[2] / "prh-proof"  # JEPA/ML-JEPA/scripts -> JEPA/prh-proof


def sliced_w2(x, y, n_dirs=256):
    """Sliced Wasserstein-2 (squared) between two clouds with the same number of points and the same width.

    On each random unit direction both clouds become 1-D; there the best matching pairs the sorted values,
    so W2^2 is the mean squared difference of the sorted projections. Averaged over the directions.
    """
    x, y = x.float(), y.float()
    theta = torch.randn(x.shape[1], n_dirs, device=x.device)
    theta = theta / theta.norm(dim=0, keepdim=True)
    xs = (x @ theta).sort(dim=0).values
    ys = (y @ theta).sort(dim=0).values
    return (xs - ys).square().mean()


def neighbour_kl(x, y, tau=0.1):
    """Neighbourhood steering: KL(teacher's neighbour distribution || student's), averaged over the batch.

    For each point, a softmax over its cosine similarities to the other points of the batch says "who are my
    neighbours, and how strongly". The loss asks the student to have the same neighbours as the teacher. It only
    uses similarities within each space, so it is rotation-free and needs no common coordinates.
    """
    x = torch.nn.functional.normalize(x.float(), dim=1)
    y = torch.nn.functional.normalize(y.float(), dim=1)
    eye = torch.eye(len(x), dtype=torch.bool, device=x.device)
    log_q = (x @ x.T / tau).masked_fill(eye, -1e9).log_softmax(dim=1)   # student
    log_p = (y @ y.T / tau).masked_fill(eye, -1e9).log_softmax(dim=1)   # teacher
    return (log_p.exp() * (log_p - log_q)).sum(dim=1).mean()


def make_steered_forward(plain_lejepa):
    """prh-proof's LeJEPA forward plus the steering term (training only; validation is the plain forward)."""

    def lejepa_steered(self, batch, stage):
        if stage != "fit":
            return plain_lejepa(self, batch, stage)
        # Same steps as stable-pretraining's LeJEPA.forward, written out because its `embedding` is detached:
        # here the global-view embeddings keep their gradient, so the steering term can train the encoder.
        m = self.model
        views = [v[self.key] for v in batch["views"]]
        g_views, l_views = views[: self.n_global], views[self.n_global :]
        g_feat = m.backbone(torch.cat(g_views))
        l_feat = m.backbone(torch.cat(l_views))
        proj = m.projector(torch.cat([g_feat, l_feat])).view(len(views), g_views[0].shape[0], -1)
        jepa_loss, inv_loss, sigreg_loss = m._compute_loss(proj, len(g_views), m.sigreg, m.lamb)
        with torch.no_grad():
            t_feat = self.teacher(torch.cat(g_views))
        if self.ot_loss == "neighbours":  # first global view only: the second is the same caption again
            n = g_views[0].shape[0]
            ot = neighbour_kl(g_feat[:n], t_feat[:n], self.ot_tau)
        else:
            ot = sliced_w2(g_feat, t_feat, self.ot_dirs)
        loss = jepa_loss + self.ot_weight * ot
        self.log_dict({"fit/loss": loss, "fit/inv": inv_loss, "fit/sigreg": sigreg_loss, "fit/ot": ot}, prog_bar=True)
        return {"loss": loss, "embedding": g_feat.detach()}

    return lejepa_steered


def load_teacher(student_backbone, ckpt_path):
    """A frozen copy of the student's encoder with the weights of a prh-proof LeJEPA checkpoint (model.backbone.*)."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
    prefix = "model.backbone."
    state = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    if not state:
        raise ValueError(f"{ckpt_path} has no {prefix}* weights: is it a text LeJEPA run of prh-proof?")
    teacher = copy.deepcopy(student_backbone)
    teacher.load_state_dict(state)  # fails loudly if the teacher's architecture differs from the student's
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher.eval()


def load_init(model, ckpt_path):
    """Start from the weights of an earlier prh-proof LeJEPA run (e.g. a warm-up): every model.* tensor it has."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
    state = {k[len("model.") :]: v for k, v in state.items() if k.startswith("model.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    lost = [k for k in missing if k.startswith(("backbone.", "projector."))]
    if lost or not state:
        raise ValueError(f"{ckpt_path} does not match this model (missing: {lost[:3]}...)")
    print(f"initialised from {ckpt_path} ({len(state)} tensors; not in it: {len(missing)}, ignored: {len(unexpected)})")


def install(prh_dir, ot_teacher, ot_weight, ot_dirs, ot_loss="sliced", ot_tau=0.1, init_from=None):
    """Import prh-proof's train.py and wrap parse_args / build_networks with the steering. Returns the module."""
    sys.path.insert(0, str(prh_dir))
    import train as prh_train  # prh-proof/train.py
    from prh import forward
    from stable_pretraining.backbone.utils import EvalOnly

    for name in ("parse_args", "build_networks", "main"):
        if not hasattr(prh_train, name):
            raise SystemExit(f"prh-proof's train.py has no {name}(): this wrapper needs a version that has it")
    steered = make_steered_forward(forward.lejepa)
    plain_parse, plain_build = prh_train.parse_args, prh_train.build_networks

    def parse_args(argv=None):
        args = plain_parse(argv)
        args.ot_teacher, args.ot_weight, args.ot_dirs = (str(ot_teacher) if ot_teacher else None), ot_weight, ot_dirs
        args.ot_loss, args.ot_tau = ot_loss, ot_tau
        args.init_from = str(init_from) if init_from else None
        return args  # stored in the run's hparams by train.main

    def build_networks(args, tok):
        nets, fwd, dim = plain_build(args, tok)
        if init_from:
            load_init(nets["model"], init_from)
        if not ot_teacher:
            return nets, fwd, dim
        if fwd is not forward.lejepa:
            raise SystemExit("--ot-teacher goes with a text LeJEPA run (--modality text, --objective lejepa)")
        teacher = EvalOnly(load_teacher(nets["model"].backbone, ot_teacher))
        steer = {"ot_weight": ot_weight, "ot_dirs": ot_dirs, "ot_loss": ot_loss, "ot_tau": ot_tau}
        return nets | {"teacher": teacher, **steer}, steered, dim

    prh_train.parse_args, prh_train.build_networks = parse_args, build_networks
    return prh_train


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], usage="%(prog)s [steering options] -- <train.py arguments>")
    p.add_argument("--prh-dir", type=Path, default=DEFAULT_PRH, help=f"prh-proof checkout (default {DEFAULT_PRH})")
    p.add_argument("--ot-teacher", type=Path, help="checkpoint of a frozen text LeJEPA run (e.g. a good-view run)")
    p.add_argument("--ot-weight", type=float, default=0.0, help="weight of the steering term (0: plain prh-proof run)")
    p.add_argument("--ot-dirs", type=int, default=256, help="random directions per step for sliced W2")
    p.add_argument("--ot-loss", choices=["sliced", "neighbours"], default="sliced",
                   help="sliced: match the shape of the cloud (sliced W2); neighbours: match who is near whom (KL)")
    p.add_argument("--ot-tau", type=float, default=0.1, help="temperature of the neighbour softmax (--ot-loss neighbours)")
    p.add_argument("--init-from", type=Path, help="start from the weights of an earlier run's checkpoint (e.g. a warm-up)")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    ours, train_argv = p.parse_args(argv[:cut]), argv[cut + 1 :]
    if ours.ot_weight > 0 and not ours.ot_teacher:
        p.error("--ot-weight needs --ot-teacher")
    if ours.ot_teacher and not ours.ot_teacher.is_file():
        p.error(f"teacher checkpoint not found: {ours.ot_teacher}")
    prh_dir = ours.prh_dir.resolve()
    teacher = ours.ot_teacher.resolve() if ours.ot_teacher else None
    os.chdir(prh_dir)  # run exactly as `python train.py ...` from inside prh-proof
    if ours.init_from and not ours.init_from.is_file():
        p.error(f"--init-from checkpoint not found: {ours.init_from}")
    init = ours.init_from.resolve() if ours.init_from else None
    prh_train = install(prh_dir, teacher, ours.ot_weight, ours.ot_dirs, ours.ot_loss, ours.ot_tau, init)
    sys.argv = [str(prh_dir / "train.py"), *train_argv]
    prh_train.main()


if __name__ == "__main__":
    main()