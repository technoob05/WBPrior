"""WBPrior smoke test (no dataset required).

Tests all 3 task families on synthetic data:
  1. UAV cross-view (WBPLoss)
  2. SBIR (SBIRLoss)
  3. ReID (ReIDLoss)

Usage:
    python scripts/smoke_test.py

Pass criteria: prints "SMOKE TEST OK" with no exception.
"""
import os
import sys
import traceback

# Make `wbprior` importable without `pip install -e .`
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from wbprior.config import load_config, CFG
from wbprior.models import WBPriorModel, DINOv2Teacher
from wbprior.losses import WBPLoss, SBIRLoss, ReIDLoss
from wbprior.engine import EMAModel, set_seed


def _synthetic(B, sz, num_classes, num_alts, device, keys=('drone', 'satellite')):
    out = {k: torch.randn(B, 3, sz, sz, device=device) for k in keys}
    out['label'] = torch.randint(0, num_classes, (B,), device=device)
    out['alt_idx'] = torch.randint(0, num_alts, (B,), device=device)
    out['alt_norm'] = torch.rand(B, device=device)
    return out


def test_uav(device):
    print("\n[Task 1/3] UAV cross-view (WBPLoss) ...")
    cfg = load_config("configs/sues200/default.yaml")
    cfg.NUM_CLASSES = 8
    cfg.NUM_EPOCHS = 1
    cfg.RECON_WARMUP = 0
    cfg.IMG_SIZE = 224
    cfg.N_PARTS = 8       # smaller K for smoke
    set_seed(cfg.SEED)

    model = WBPriorModel(cfg.NUM_CLASSES, cfg=cfg).to(device)
    teacher = None
    try:
        teacher = DINOv2Teacher(
            repo=cfg.DINOV2_REPO,
            model=cfg.DINOV2_TEACHER_MODEL,
        ).to(device); teacher.eval()
    except Exception as e:
        print(f"  [WARN] teacher: {e}")
    ema = EMAModel(model, decay=cfg.EMA_DECAY)
    loss_fn = WBPLoss(cfg.NUM_CLASSES, cfg.EMBED_DIM,
                       num_groups=cfg.NUM_LOSS_GROUPS, cfg=cfg).to(device)

    b = _synthetic(B=4, sz=cfg.IMG_SIZE, num_classes=cfg.NUM_CLASSES,
                   num_alts=max(cfg.NUM_ALTITUDES, 1), device=device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(loss_fn.parameters()), lr=1e-4)
    model.train(); opt.zero_grad()
    d_out = model(b['drone'], alt_idx=b['alt_idx'], return_parts=True)
    s_out = model(b['satellite'], alt_idx=None, return_parts=True)
    loss, ld = loss_fn(d_out, s_out, b['label'], model, teacher, ema,
                        b['drone'], b['satellite'],
                        b['alt_idx'], b['alt_norm'].float(),
                        epoch=1, device=device)
    loss.backward(); opt.step()
    print(f"  loss={loss.item():.4f}  align={ld.get('G_align',0):.3f}"
          f" dist={ld.get('G_distill',0):.3f} part={ld.get('G_part',0):.3f}"
          f" alt={ld.get('G_alt',0):.3f}")
    return model


def test_sbir(device):
    print("\n[Task 2/3] SBIR (SBIRLoss + sketch/photo/edge) ...")
    cfg = load_config("configs/fscoco/default.yaml")
    cfg.NUM_CLASSES = 4
    cfg.IMG_SIZE = 224
    cfg.N_PARTS = 8
    set_seed(cfg.SEED)

    model = WBPriorModel(cfg.NUM_CLASSES, cfg=cfg).to(device)
    loss_fn = SBIRLoss(temp=0.07, use_edge=True).to(device)

    b = _synthetic(B=4, sz=cfg.IMG_SIZE, num_classes=cfg.NUM_CLASSES,
                   num_alts=1, device=device, keys=('sketch', 'image', 'edge'))
    opt = torch.optim.AdamW(list(model.parameters()) + list(loss_fn.parameters()), lr=1e-4)
    model.train(); opt.zero_grad()
    sk = model.extract_embedding(b['sketch'], alt_idx=None)
    ph = model.extract_embedding(b['image'], alt_idx=None)
    ed = model.extract_embedding(b['edge'], alt_idx=None)
    # extract_embedding sets eval mode internally? No -- model.train() so it's a single forward.
    loss, ld = loss_fn(sk, ph, edge_emb=ed)
    loss.backward(); opt.step()
    print(f"  loss={loss.item():.4f}  align={ld.get('G_align',0):.3f}"
          f" edge={ld.get('G_edge',0):.3f}")


def test_reid(device):
    print("\n[Task 3/3] CARGO ReID (ReIDLoss + aerial/ground) ...")
    cfg = load_config("configs/cargo/default.yaml")
    cfg.NUM_CLASSES = 8
    cfg.IMG_SIZE = 224
    cfg.N_PARTS = 8
    set_seed(cfg.SEED)

    model = WBPriorModel(cfg.NUM_CLASSES, cfg=cfg).to(device)
    loss_fn = ReIDLoss(cfg.NUM_CLASSES, cfg.EMBED_DIM).to(device)

    b = _synthetic(B=4, sz=cfg.IMG_SIZE, num_classes=cfg.NUM_CLASSES,
                   num_alts=1, device=device, keys=('aerial', 'ground'))
    opt = torch.optim.AdamW(list(model.parameters()) + list(loss_fn.parameters()), lr=1e-4)
    model.train(); opt.zero_grad()
    a = model.extract_embedding(b['aerial'], alt_idx=None)
    g = model.extract_embedding(b['ground'], alt_idx=None)
    loss, ld = loss_fn(a, g, b['label'])
    loss.backward(); opt.step()
    print(f"  loss={loss.item():.4f}  id={ld.get('G_id',0):.3f}"
          f" tri={ld.get('G_tri',0):.3f} cd={ld.get('G_cd',0):.3f}")


def main():
    print("=" * 60)
    print("  WBPrior smoke test (synthetic data, no dataset needed)")
    print("=" * 60)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {device}")

    model = test_uav(device)
    print("\n[Eval] extract_embedding (single-pass, no TTA) ...")
    model.eval()
    with torch.no_grad():
        x = torch.randn(2, 3, 224, 224, device=device)
        emb = model.extract_embedding(x, alt_idx=None)
    print(f"  embedding shape: {tuple(emb.shape)}  norm: {emb.norm(dim=-1).mean():.4f}")
    del model; torch.cuda.empty_cache() if torch.cuda.is_available() else None

    test_sbir(device)
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    test_reid(device)

    print("\nSMOKE TEST OK")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n!!! SMOKE TEST FAILED !!!")
        traceback.print_exc()
        sys.exit(1)
