"""Train WBPrior on any of: SUES-200 / Uni-1652 / DenseUAV / FSCOCO / SketchyCOCO / CARGO.

Dispatched by `cfg.DATASET`. UAV benchmarks share the (drone, satellite, label,
altitude) batch interface; cross-domain benchmarks use their own loaders so
the trainer pipes raw kwargs through.

Usage:
    python scripts/train.py --config configs/sues200/default.yaml
    python scripts/train.py --config configs/cargo/default.yaml
"""
import argparse

import yaml
import datetime
import json
import os

import torch
from torch.utils.data import DataLoader

from wbprior.checkpoints import build_checkpoint
from wbprior.config import load_config, dump_config
from wbprior.data import (
    SUES200Dataset, University1652TrainDataset, University1652TestDataset,
    DenseUAVDataset, FSCOCODataset, SketchyCocoSceneDataset,
    CARGOTrainPairDataset, CARGOEvalDataset, CARGOPKSampler,
    HardNegativeMiner, HardPKSampler, PKSampler,
    get_drone_transforms, get_sat_transforms,
)
from wbprior.engine import (
    EMAModel, set_seed, train_one_epoch, cosine_lr,
    train_one_epoch_sbir, train_one_epoch_reid,
    evaluate_sues200, evaluate_uni1652, evaluate_denseuav,
    evaluate_fscoco, evaluate_sketchy_coco, evaluate_cargo,
    print_model_complexity,
)
from wbprior.losses import WBPLoss, SBIRLoss, ReIDLoss
from wbprior.models import WBPriorModel, DINOv2Teacher

UAV_DATASETS = {'sues200', 'university1652', 'denseuav'}
SBIR_DATASETS = {'fscoco', 'sketchy_coco'}
REID_DATASETS = {'cargo'}


def _configure_device(cfg, requested):
    if requested == 'auto':
        requested = 'cuda' if torch.cuda.is_available() else 'cpu'
    elif requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available')
    elif requested == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS was requested but is not available')
    if requested not in ('cpu', 'cuda', 'mps'):
        raise ValueError(f'Unknown device: {requested}')
    if requested == 'mps' and cfg.USE_AMP:
        print('  MPS selected: disabling CUDA AMP')
        cfg.USE_AMP = False
    return torch.device(requested)


def _build_uav(cfg, dataset_cls, root_attr, drone_tf, sat_tf, eval_fn,
                use_rotation=False):
    if dataset_cls is SUES200Dataset:
        train_ds = SUES200Dataset(getattr(cfg, root_attr), 'train',
                                    drone_transform=drone_tf, sat_transform=sat_tf)
        test_ds = SUES200Dataset(getattr(cfg, root_attr), 'test',
                                   transform=get_drone_transforms("test"))
    elif dataset_cls is DenseUAVDataset:
        train_ds = DenseUAVDataset(getattr(cfg, root_attr), 'train',
                                     drone_transform=drone_tf, sat_transform=sat_tf)
        test_ds = DenseUAVDataset(getattr(cfg, root_attr), 'test',
                                    transform=get_drone_transforms("test"))
    else:  # University1652
        train_ds = University1652TrainDataset(getattr(cfg, root_attr),
                                                drone_transform=drone_tf,
                                                sat_transform=sat_tf)
        test_ds = University1652TestDataset(getattr(cfg, root_attr))
    return train_ds, test_ds, eval_fn


def _build_dataset(cfg, drone_tf, sat_tf):
    if cfg.DATASET == 'sues200':
        return _build_uav(cfg, SUES200Dataset, 'SUES_ROOT', drone_tf, sat_tf,
                            evaluate_sues200)
    if cfg.DATASET == 'university1652':
        return _build_uav(cfg, University1652TrainDataset, 'DATA_ROOT',
                            drone_tf, sat_tf, evaluate_uni1652)
    if cfg.DATASET == 'denseuav':
        return _build_uav(cfg, DenseUAVDataset, 'DENSEUAV_ROOT',
                            drone_tf, sat_tf, evaluate_denseuav,
                            use_rotation=True)
    if cfg.DATASET == 'fscoco':
        train_ds = FSCOCODataset(cfg.FSCOCO_ROOT, mode='train',
                                  sketch_transform=drone_tf,
                                  photo_transform=sat_tf)
        test_ds = FSCOCODataset(cfg.FSCOCO_ROOT, mode='val_normal',
                                 sketch_transform=get_drone_transforms("test"),
                                 photo_transform=get_drone_transforms("test"))
        return train_ds, test_ds, evaluate_fscoco
    if cfg.DATASET == 'sketchy_coco':
        train_ds = SketchyCocoSceneDataset(cfg.SKETCHY_COCO_ROOT, split='trainInTrain')
        test_ds = SketchyCocoSceneDataset(cfg.SKETCHY_COCO_ROOT, split='val')
        return train_ds, test_ds, evaluate_sketchy_coco
    if cfg.DATASET == 'cargo':
        train_ds = CARGOTrainPairDataset(cfg.CARGO_ROOT)
        query_ds = CARGOEvalDataset(cfg.CARGO_ROOT, 'query')
        gallery_ds = CARGOEvalDataset(cfg.CARGO_ROOT, 'gallery')
        return train_ds, (query_ds, gallery_ds), evaluate_cargo
    raise ValueError(f"Unknown cfg.DATASET={cfg.DATASET!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", choices=('auto', 'cpu', 'cuda', 'mps'),
                    default='auto', help='Training device; auto retains CUDA/CPU selection')
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="Override a config field (YAML-parsed value).")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for item in args.set:
        key, value = item.split("=", 1)
        if not hasattr(cfg, key):
            raise KeyError(f"Unknown config key: {key}")
        setattr(cfg, key, yaml.safe_load(value))
    if args.seed is not None:
        cfg.SEED = args.seed
    device = _configure_device(cfg, args.device)
    set_seed(cfg.SEED)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    use_rotation = (cfg.DATASET == 'denseuav')
    drone_tf = get_drone_transforms("train", use_rotation=use_rotation)
    sat_tf = get_sat_transforms("train", use_rotation=use_rotation)

    print("=" * 72)
    print(f"  WBPrior -- {cfg.DATASET} ({cfg.NUM_EPOCHS} ep, seed {cfg.SEED}, {device})")
    print("=" * 72)

    train_ds, test_ds, eval_fn = _build_dataset(cfg, drone_tf, sat_tf)
    if hasattr(train_ds, 'num_classes'):
        cfg.NUM_CLASSES = train_ds.num_classes
    elif hasattr(train_ds, 'num_ids'):
        cfg.NUM_CLASSES = train_ds.num_ids
    else:
        cfg.NUM_CLASSES = max(getattr(cfg, 'NUM_CLASSES', 1), 1)

    model = WBPriorModel(cfg.NUM_CLASSES, cfg=cfg).to(device)
    teacher = None
    try:
        teacher = DINOv2Teacher(
            repo=cfg.DINOV2_REPO,
            model=cfg.DINOV2_TEACHER_MODEL,
        ).to(device); teacher.eval()
    except Exception as e:
        print(f"  [WARN] teacher not loaded: {e}")
    ema = EMAModel(model, decay=cfg.EMA_DECAY)

    # Sampler dispatch.
    if cfg.DATASET in ('sues200', 'denseuav'):
        miner = HardNegativeMiner(train_ds, model, device, top_k=cfg.TOP_K_HARD)
        sampler = HardPKSampler(train_ds, cfg.P_CLASSES, cfg.K_SAMPLES,
                                miner=miner, hard_ratio=cfg.HARD_RATIO_START)
        loader = DataLoader(train_ds, batch_sampler=sampler,
                            num_workers=cfg.NUM_WORKERS, pin_memory=True,
                            persistent_workers=True)
    elif cfg.DATASET == 'cargo':
        miner = None
        sampler = CARGOPKSampler(train_ds.num_ids, cfg.P_CLASSES, cfg.K_SAMPLES)
        loader = DataLoader(train_ds, sampler=sampler,
                            batch_size=cfg.P_CLASSES * cfg.K_SAMPLES,
                            num_workers=cfg.NUM_WORKERS, pin_memory=True)
    else:
        miner = None
        sampler = PKSampler(train_ds, cfg.P_CLASSES, cfg.K_SAMPLES) \
            if hasattr(train_ds, 'drone_by_label') else None
        if sampler is not None:
            loader = DataLoader(train_ds, batch_sampler=sampler,
                                num_workers=cfg.NUM_WORKERS, pin_memory=True)
        else:
            loader = DataLoader(train_ds, batch_size=cfg.P_CLASSES * cfg.K_SAMPLES,
                                shuffle=True, num_workers=cfg.NUM_WORKERS,
                                pin_memory=True)

    stats = print_model_complexity(model, device)

    # ----- Loss + step function dispatch by task family -----
    if cfg.DATASET in UAV_DATASETS:
        loss_module = WBPLoss(cfg.NUM_CLASSES, cfg.EMBED_DIM,
                                num_groups=cfg.NUM_LOSS_GROUPS, cfg=cfg).to(device)
        def _step(ep):
            return train_one_epoch(model, teacher, ema, loader, loss_module,
                                    optimizer, scaler, device, ep, cfg)
        log_keys = ('G_align', 'G_distill', 'G_part', 'G_alt')
    elif cfg.DATASET in SBIR_DATASETS:
        use_edge = (cfg.DATASET == 'sketchy_coco')
        loss_module = SBIRLoss(temp=0.07, use_edge=use_edge).to(device)
        def _step(ep):
            return train_one_epoch_sbir(model, loader, loss_module,
                                          optimizer, scaler, device, ep, cfg)
        log_keys = ('G_align', 'G_edge')
    elif cfg.DATASET in REID_DATASETS:
        loss_module = ReIDLoss(cfg.NUM_CLASSES, cfg.EMBED_DIM).to(device)
        def _step(ep):
            return train_one_epoch_reid(model, loader, loss_module,
                                          optimizer, scaler, device, ep, cfg)
        log_keys = ('G_id', 'G_tri', 'G_cd')
    else:
        raise ValueError(f"Unknown task family for cfg.DATASET={cfg.DATASET!r}")

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and not n.startswith('backbone')]
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': cfg.BACKBONE_LR},
        {'params': head_params, 'lr': cfg.LR},
        {'params': loss_module.parameters(), 'lr': cfg.LR},
    ], weight_decay=cfg.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg.USE_AMP)

    best_r1 = 0.0
    history = []
    train_start = datetime.datetime.now().isoformat()

    for epoch in range(1, cfg.NUM_EPOCHS + 1):
        scale = cosine_lr(epoch, cfg)
        for g in optimizer.param_groups:
            base = cfg.BACKBONE_LR if g is optimizer.param_groups[0] else cfg.LR
            g['lr'] = base * scale

        if miner is not None and epoch % cfg.MINE_INTERVAL == 0 and epoch > cfg.WARMUP_EPOCHS:
            progress = (epoch - cfg.WARMUP_EPOCHS) / max(cfg.NUM_EPOCHS - cfg.WARMUP_EPOCHS, 1)
            ratio = cfg.HARD_RATIO_START + progress * (cfg.HARD_RATIO_END - cfg.HARD_RATIO_START)
            miner.mine()
            sampler = HardPKSampler(train_ds, cfg.P_CLASSES, cfg.K_SAMPLES,
                                    miner=miner, hard_ratio=ratio)
            loader = DataLoader(train_ds, batch_sampler=sampler,
                                num_workers=cfg.NUM_WORKERS, pin_memory=True,
                                persistent_workers=True)

        avg_loss, ld = _step(epoch)
        log_str = "  ".join(f"{k} {ld.get(k, 0):.3f}" for k in log_keys)
        print(f"Ep {epoch:3d}/{cfg.NUM_EPOCHS} | Loss {avg_loss:.4f} | {log_str}")

        if epoch % cfg.EVAL_INTERVAL == 0 or epoch == cfg.NUM_EPOCHS:
            if cfg.DATASET == 'cargo':
                metrics = eval_fn(model, test_ds[0], test_ds[1], device, cfg)
                key_r1 = metrics.get('AG', metrics['ALL'])['R@1']
            else:
                metrics = eval_fn(model, test_ds, device, cfg)
                key_r1 = (metrics.get('D2S', {}).get('R@1')
                           or metrics.get('S2I', {}).get('R@1') or 0.0)
            history.append({'epoch': epoch, **metrics})
            if key_r1 > best_r1:
                best_r1 = key_r1
                ckpt = f'wbprior_{cfg.DATASET}_best.pth'
                torch.save(
                    build_checkpoint(
                        model_state_dict=model.state_dict(),
                        epoch=epoch,
                        metrics=metrics,
                        config=dump_config(),
                    ),
                    os.path.join(cfg.OUTPUT_DIR, ckpt),
                )
                print(f"  * New best R@1 {best_r1:.2f}%  ({ckpt})")

    summary = {
        'experiment': os.path.basename(args.config),
        'dataset': cfg.DATASET,
        'timestamp': {'start': train_start, 'end': datetime.datetime.now().isoformat()},
        'model_complexity': stats,
        'config': dump_config(),
        'best_r1': best_r1,
        'eval_history': history,
    }
    out = os.path.join(cfg.OUTPUT_DIR, f'wbprior_{cfg.DATASET}_summary.json')
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Done. Best R@1 {best_r1:.2f}%. Summary -> {out}")


if __name__ == "__main__":
    main()
