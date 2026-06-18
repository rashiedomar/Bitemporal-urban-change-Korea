#!/usr/bin/env python3
"""
Train the Korean Siamese baseline and UrbanCDNet variants.
"""

from __future__ import annotations

import argparse
import csv
import contextlib
import inspect
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "external" / "open-cd"))

from models.siamese_unet import SiameseUNet  # noqa: E402
from models.urbanlight_abnet import UrbanLightABNet, UrbanLightABNetV2, UrbanLightABNetV3, UrbanLightABNetV4  # noqa: E402


DEFAULT_DATASET_ROOT = REPO_ROOT / "datasets_cd" / "AIHub_urban_building_change_processed_baseline5k_v1"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "runs" / "siamese_baseline_runs"
IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def read_split_ids(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs in split file: {path}")
    return ids


def find_existing_file(directory: Path, stem: str, extensions: tuple[str, ...]) -> Path:
    exact_candidate = directory / stem
    if exact_candidate.exists() or exact_candidate.is_symlink():
        return exact_candidate
    for ext in extensions:
        candidate = directory / f"{stem}{ext}"
        if candidate.exists() or candidate.is_symlink():
            return candidate
    raise FileNotFoundError(f"Could not find file for ID {stem} in {directory}")


def split_pair_image(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    width, height = image.size
    if width % 2 != 0:
        raise ValueError(f"Expected even pair width, got {width}x{height}")
    tile_width = width // 2
    image_a = image.crop((0, 0, tile_width, height))
    image_b = image.crop((tile_width, 0, width, height))
    return image_a, image_b


def make_pad_if_needed(crop_size: int):
    kwargs = {
        "min_height": crop_size,
        "min_width": crop_size,
        "border_mode": 0,
        "p": 1.0,
    }
    params = inspect.signature(A.PadIfNeeded).parameters
    if "fill" in params:
        kwargs["fill"] = 0
        kwargs["fill_mask"] = 0
    else:
        kwargs["value"] = 0
        kwargs["mask_value"] = 0
    return A.PadIfNeeded(**kwargs)


def amp_autocast(use_amp: bool):
    if not use_amp:
        return contextlib.nullcontext()
    if hasattr(torch, "amp"):
        return torch.amp.autocast("cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def make_grad_scaler(use_amp: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=use_amp)
        except TypeError:
            return torch.amp.GradScaler(enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def serialize_args(args: argparse.Namespace) -> dict[str, object]:
    serialized: dict[str, object] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            serialized[key] = str(value)
        else:
            serialized[key] = value
    return serialized


def load_torch_checkpoint(path: Path, map_location) -> dict:
    load_kwargs = {"map_location": map_location}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = False
    return torch.load(path, **load_kwargs)


def load_matching_state_dict(model: nn.Module, checkpoint_path: Path, map_location) -> dict[str, object]:
    checkpoint = load_torch_checkpoint(checkpoint_path, map_location=map_location)
    checkpoint_state = checkpoint["model_state_dict"]
    model_state = model.state_dict()

    matched = {}
    skipped_shape = []
    skipped_missing = []
    for key, value in checkpoint_state.items():
        if key not in model_state:
            skipped_missing.append(key)
            continue
        if model_state[key].shape != value.shape:
            skipped_shape.append((key, tuple(value.shape), tuple(model_state[key].shape)))
            continue
        matched[key] = value

    model_state.update(matched)
    model.load_state_dict(model_state)
    return {
        "checkpoint_epoch": checkpoint.get("epoch", -1),
        "matched_keys": len(matched),
        "skipped_missing": skipped_missing,
        "skipped_shape": skipped_shape,
    }


def build_model(
    model_name: str,
    in_channels: int,
    n_classes: int,
    base_channels: int,
    disable_alignment: bool = False,
    disable_context: bool = False,
    disable_scene_gate: bool = False,
    disable_boundary_head: bool = False,
) -> nn.Module:
    if model_name == "siamese_unet":
        return SiameseUNet(in_channels=in_channels, n_classes=n_classes, base_channels=base_channels)
    if model_name == "urbanlight_abnet":
        return UrbanLightABNet(in_channels=in_channels, n_classes=n_classes, base_channels=base_channels)
    if model_name == "urbanlight_abnet_v2":
        return UrbanLightABNetV2(in_channels=in_channels, n_classes=n_classes, base_channels=base_channels)
    if model_name == "urbanlight_abnet_v3":
        return UrbanLightABNetV3(in_channels=in_channels, n_classes=n_classes, base_channels=base_channels)
    if model_name in {"urbanlight_abnet_v4", "urbancdnet"}:
        return UrbanLightABNetV4(
            in_channels=in_channels,
            n_classes=n_classes,
            base_channels=base_channels,
            use_alignment=not disable_alignment,
            use_context=not disable_context,
            use_scene_gate=not disable_scene_gate,
            use_boundary_head=not disable_boundary_head,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def build_teacher_model(config_path: Path, checkpoint_path: Path, device: torch.device) -> nn.Module:
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from mmengine.runner.checkpoint import load_checkpoint

    cfg = Config.fromfile(str(config_path))
    cfg.load_from = None
    cfg.resume = False
    cfg.log_level = "WARNING"
    if "visualization" in cfg.default_hooks:
        cfg.default_hooks["visualization"]["draw"] = False

    init_default_scope(cfg.get("default_scope", "opencd"))
    runner = Runner.from_cfg(cfg)
    load_checkpoint(runner.model, str(checkpoint_path), map_location="cpu")
    model = runner.model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def teacher_change_probability(teacher_model: nn.Module, image_a: torch.Tensor, image_b: torch.Tensor) -> torch.Tensor:
    teacher_inputs = torch.cat([image_a, image_b], dim=1)
    height, width = teacher_inputs.shape[-2:]
    batch_img_metas = [
        {
            "ori_shape": (height, width),
            "img_shape": (height, width),
            "pad_shape": (height, width),
            "padding_size": [0, 0, 0, 0],
        }
        for _ in range(teacher_inputs.shape[0])
    ]
    seg_logits = teacher_model.encode_decode(teacher_inputs, batch_img_metas)
    if seg_logits.ndim != 4:
        raise ValueError(f"Expected teacher seg logits [N,C,H,W], got {tuple(seg_logits.shape)}")
    if seg_logits.shape[1] > 1:
        return torch.softmax(seg_logits.float(), dim=1)[:, 1:2]
    teacher_probs = seg_logits.float()
    if teacher_probs.min().item() < 0.0 or teacher_probs.max().item() > 1.0:
        teacher_probs = teacher_probs.sigmoid()
    return teacher_probs


def extract_change_logits(model_output):
    if isinstance(model_output, dict):
        if "change_logits" in model_output:
            return model_output["change_logits"]
        if "logits" in model_output:
            return model_output["logits"]
        raise KeyError("Expected 'change_logits' or 'logits' in model output dict.")
    if isinstance(model_output, (tuple, list)):
        return model_output[0]
    return model_output


def extract_boundary_logits(model_output):
    if isinstance(model_output, dict):
        return model_output.get("boundary_logits")
    if isinstance(model_output, (tuple, list)) and len(model_output) > 1:
        second = model_output[1]
        if isinstance(second, torch.Tensor):
            return second
    return None


def compute_boundary_target(mask: torch.Tensor) -> torch.Tensor:
    dilated = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
    eroded = -F.max_pool2d(-mask, kernel_size=3, stride=1, padding=1)
    return (dilated - eroded > 0).float()


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = tuple(range(1, probs.ndim))
    intersection = (probs * target).sum(dim=dims)
    denominator = probs.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def compute_total_loss(
    model_output,
    mask: torch.Tensor,
    change_criterion,
    boundary_criterion,
    boundary_loss_weight: float,
    dice_loss_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    change_logits = extract_change_logits(model_output)
    if change_logits.shape[-2:] != mask.shape[-2:]:
        change_logits = F.interpolate(change_logits, size=mask.shape[-2:], mode="bilinear", align_corners=False)
    change_loss = change_criterion(change_logits, mask)
    if dice_loss_weight > 0.0:
        change_loss = change_loss + dice_loss_weight * soft_dice_loss(change_logits, mask)

    boundary_logits = extract_boundary_logits(model_output)
    if boundary_logits is None or boundary_loss_weight <= 0.0:
        return change_loss, change_logits

    if boundary_logits.shape[-2:] != mask.shape[-2:]:
        boundary_logits = F.interpolate(boundary_logits, size=mask.shape[-2:], mode="bilinear", align_corners=False)
    boundary_target = compute_boundary_target(mask)
    boundary_loss = boundary_criterion(boundary_logits, boundary_target)
    total_loss = change_loss + boundary_loss_weight * boundary_loss
    return total_loss, change_logits


def compute_distillation_loss(student_logits: torch.Tensor, teacher_probs: torch.Tensor) -> torch.Tensor:
    if teacher_probs.shape[-2:] != student_logits.shape[-2:]:
        teacher_probs = F.interpolate(
            teacher_probs,
            size=student_logits.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    teacher_probs = teacher_probs.clamp(1e-4, 1.0 - 1e-4)
    return F.binary_cross_entropy_with_logits(student_logits, teacher_probs)


class AIHubSiameseDataset(Dataset):
    def __init__(
        self,
        dataset_root: Path,
        split: str,
        crop_size: int = 512,
        augment: bool = False,
        eval_mode: str = "center_crop",
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.split = split
        self.crop_size = crop_size
        self.augment = augment
        self.eval_mode = eval_mode
        self.ids = read_split_ids(self.dataset_root / "splits" / f"{split}.txt")
        self.pair_mode = (self.dataset_root / "pair").exists()

        self.samples = []
        for sample_id in self.ids:
            sample = {
                "id": sample_id,
                "mask": find_existing_file(self.dataset_root / "label", sample_id, (".png", ".tif", ".tiff")),
            }
            if self.pair_mode:
                sample["pair"] = find_existing_file(self.dataset_root / "pair", sample_id, IMAGE_EXTENSIONS)
            else:
                sample["image_a"] = find_existing_file(self.dataset_root / "A", sample_id, IMAGE_EXTENSIONS)
                sample["image_b"] = find_existing_file(self.dataset_root / "B", sample_id, IMAGE_EXTENSIONS)
            self.samples.append(sample)

        if ALBUMENTATIONS_AVAILABLE:
            self.transform = self._build_albumentations_transform()
        else:
            self.transform = None

    def _build_albumentations_transform(self):
        if self.augment:
            crop_transforms = [
                make_pad_if_needed(self.crop_size)
            ]
            try:
                crop_transforms.append(
                    A.OneOf(
                        [
                            A.CropNonEmptyMaskIfExists(self.crop_size, self.crop_size, p=1.0),
                            A.RandomCrop(self.crop_size, self.crop_size, p=1.0),
                        ],
                        p=1.0,
                    )
                )
            except AttributeError:
                crop_transforms.append(A.RandomCrop(self.crop_size, self.crop_size, p=1.0))

            return A.Compose(
                [
                    *crop_transforms,
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                    ToTensorV2(),
                ],
                additional_targets={"image_b": "image"},
                is_check_shapes=False,
            )

        if self.eval_mode == "full":
            return A.Compose(
                [
                    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                    ToTensorV2(),
                ],
                additional_targets={"image_b": "image"},
                is_check_shapes=False,
            )

        if self.eval_mode == "resize":
            spatial = [A.Resize(self.crop_size, self.crop_size)]
        else:
            spatial = [
                make_pad_if_needed(self.crop_size),
                A.CenterCrop(self.crop_size, self.crop_size),
            ]

        return A.Compose(
            [
                *spatial,
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ],
            additional_targets={"image_b": "image"},
            is_check_shapes=False,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        if self.pair_mode:
            pair_image = Image.open(sample["pair"]).convert("RGB")
            image_a, image_b = split_pair_image(pair_image)
        else:
            image_a = Image.open(sample["image_a"]).convert("RGB")
            image_b = Image.open(sample["image_b"]).convert("RGB")
        mask = Image.open(sample["mask"]).convert("L")

        # The raw AIHub pairs include both 754x754 and 750x750 tiles. Some
        # libraries are strict about shape bookkeeping, so enforce per-sample
        # spatial consistency before augmentation.
        if image_b.size != image_a.size:
            image_b = image_b.resize(image_a.size, Image.Resampling.BILINEAR)
        if mask.size != image_a.size:
            mask = mask.resize(image_a.size, Image.Resampling.NEAREST)

        if self.transform is not None:
            transformed = self.transform(
                image=np.asarray(image_a),
                image_b=np.asarray(image_b),
                mask=np.asarray(mask),
            )
            tensor_a = transformed["image"].float()
            tensor_b = transformed["image_b"].float()
            tensor_mask = (transformed["mask"] > 0).float().unsqueeze(0)
            return tensor_a, tensor_b, tensor_mask, sample["id"]

        tensor_a, tensor_b, tensor_mask = self._fallback_transform(image_a, image_b, mask)
        return tensor_a, tensor_b, tensor_mask, sample["id"]

    def _fallback_transform(self, image_a: Image.Image, image_b: Image.Image, mask: Image.Image):
        image_a, image_b, mask = self._fallback_spatial_transform(image_a, image_b, mask)
        arr_a = np.asarray(image_a).astype(np.float32) / 255.0
        arr_b = np.asarray(image_b).astype(np.float32) / 255.0
        arr_mask = (np.asarray(mask) > 0).astype(np.float32)

        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        arr_a = (arr_a - mean) / std
        arr_b = (arr_b - mean) / std

        tensor_a = torch.from_numpy(arr_a.transpose(2, 0, 1)).float()
        tensor_b = torch.from_numpy(arr_b.transpose(2, 0, 1)).float()
        tensor_mask = torch.from_numpy(arr_mask).unsqueeze(0).float()
        return tensor_a, tensor_b, tensor_mask

    def _fallback_spatial_transform(self, image_a: Image.Image, image_b: Image.Image, mask: Image.Image):
        width, height = image_a.size
        pad_w = max(0, self.crop_size - width)
        pad_h = max(0, self.crop_size - height)
        if pad_w or pad_h:
            padding = (0, 0, pad_w, pad_h)
            image_a = ImageOps.expand(image_a, padding, fill=0)
            image_b = ImageOps.expand(image_b, padding, fill=0)
            mask = ImageOps.expand(mask, padding, fill=0)
            width, height = image_a.size

        if self.eval_mode == "resize":
            size = (self.crop_size, self.crop_size)
            return (
                image_a.resize(size, Image.BILINEAR),
                image_b.resize(size, Image.BILINEAR),
                mask.resize(size, Image.NEAREST),
            )

        if self.eval_mode == "full" and not self.augment:
            return image_a, image_b, mask

        if self.augment:
            left = random.randint(0, width - self.crop_size)
            top = random.randint(0, height - self.crop_size)
            if random.random() < 0.5:
                image_a = ImageOps.mirror(image_a)
                image_b = ImageOps.mirror(image_b)
                mask = ImageOps.mirror(mask)
            if random.random() < 0.5:
                image_a = ImageOps.flip(image_a)
                image_b = ImageOps.flip(image_b)
                mask = ImageOps.flip(mask)
        else:
            left = (width - self.crop_size) // 2
            top = (height - self.crop_size) // 2

        crop_box = (left, top, left + self.crop_size, top + self.crop_size)
        return image_a.crop(crop_box), image_b.crop(crop_box), mask.crop(crop_box)


def estimate_pos_weight(dataset_root: Path, train_ids: list[str], max_masks: int = 500) -> float:
    pos = 0
    total = 0
    for sample_id in train_ids[:max_masks]:
        mask_path = find_existing_file(dataset_root / "label", sample_id, (".png", ".tif", ".tiff"))
        mask = np.asarray(Image.open(mask_path).convert("L")) > 0
        pos += int(mask.sum())
        total += int(mask.size)
    neg = total - pos
    if pos == 0:
        return 1.0
    return max(1.0, min(100.0, neg / pos))


def build_hardcase_sampler(
    dataset_root: Path,
    train_ids: list[str],
    small_change_threshold: float,
    small_change_weight: float,
    medium_change_threshold: float,
    medium_change_weight: float,
):
    manifest_path = dataset_root / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest for hard-case sampler: {manifest_path}")

    by_id: dict[str, float] = {}
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            by_id[row["pair_id"]] = float(row.get("changed_ratio", 0.0) or 0.0)

    weights = []
    for sample_id in train_ids:
        changed_ratio = by_id.get(sample_id, 0.0)
        weight = 1.0
        if changed_ratio < small_change_threshold:
            weight = small_change_weight
        elif changed_ratio < medium_change_threshold:
            weight = medium_change_weight
        weights.append(weight)

    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )


def create_loaders(args: argparse.Namespace):
    dataset_root = Path(args.dataset_root)
    eval_batch_size = args.eval_batch_size if args.eval_batch_size > 0 else args.batch_size
    train_dataset = AIHubSiameseDataset(
        dataset_root,
        "train",
        crop_size=args.crop_size,
        augment=True,
        eval_mode=args.eval_mode,
    )
    val_dataset = AIHubSiameseDataset(
        dataset_root,
        "val",
        crop_size=args.crop_size,
        augment=False,
        eval_mode=args.eval_mode,
    )
    test_dataset = AIHubSiameseDataset(
        dataset_root,
        "test",
        crop_size=args.crop_size,
        augment=False,
        eval_mode=args.eval_mode,
    )
    if args.eval_mode == "full" and eval_batch_size != 1:
        raise ValueError("--eval-mode full requires --eval-batch-size 1 for consistent tensor sizes")

    train_sampler = None
    if args.hardcase_sampler:
        train_sampler = build_hardcase_sampler(
            dataset_root=dataset_root,
            train_ids=train_dataset.ids,
            small_change_threshold=args.small_change_threshold,
            small_change_weight=args.small_change_weight,
            medium_change_threshold=args.medium_change_threshold,
            medium_change_weight=args.medium_change_weight,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    scaler,
    use_amp: bool,
    teacher_model: nn.Module | None = None,
    distill_weight: float = 0.0,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_distill_loss = 0.0
    for image_a, image_b, mask, _ in tqdm(loader, desc="train", leave=False):
        image_a = image_a.to(device, non_blocking=True)
        image_b = image_b.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with amp_autocast(use_amp):
            model_output = model(image_a, image_b)
            loss, _ = compute_total_loss(
                model_output,
                mask,
                change_criterion=criterion["change"],
                boundary_criterion=criterion["boundary"],
                boundary_loss_weight=criterion["boundary_weight"],
                dice_loss_weight=criterion["dice_weight"],
            )
            distill_loss = None
            if teacher_model is not None and distill_weight > 0.0:
                with torch.no_grad():
                    teacher_probs = teacher_change_probability(teacher_model, image_a, image_b)
                distill_loss = compute_distillation_loss(extract_change_logits(model_output), teacher_probs)
                loss = loss + distill_weight * distill_loss

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += float(loss.item())
        if distill_loss is not None:
            running_distill_loss += float(distill_loss.item())

    denom = max(1, len(loader))
    return running_loss / denom, running_distill_loss / denom


@torch.no_grad()
def evaluate(model, loader, criterion, device, threshold: float, use_amp: bool) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    tp = fp = fn = tn = 0

    for image_a, image_b, mask, _ in tqdm(loader, desc="eval", leave=False):
        image_a = image_a.to(device, non_blocking=True)
        image_b = image_b.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with amp_autocast(use_amp):
            model_output = model(image_a, image_b)
            loss, logits = compute_total_loss(
                model_output,
                mask,
                change_criterion=criterion["change"],
                boundary_criterion=criterion["boundary"],
                boundary_loss_weight=criterion["boundary_weight"],
                dice_loss_weight=criterion["dice_weight"],
            )

        total_loss += float(loss.item())
        pred = torch.sigmoid(logits) >= threshold
        target = mask >= 0.5
        tp += int((pred & target).sum().item())
        fp += int((pred & ~target).sum().item())
        fn += int((~pred & target).sum().item())
        tn += int((~pred & ~target).sum().item())

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    return {
        "loss": total_loss / max(1, len(loader)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def write_metrics_header(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "val_loss",
                "val_precision",
                "val_recall",
                "val_f1",
                "val_iou",
            ]
        )


def append_metrics(path: Path, epoch: int, train_loss: float, metrics: dict[str, float]) -> None:
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                epoch,
                f"{train_loss:.6f}",
                f"{metrics['loss']:.6f}",
                f"{metrics['precision']:.6f}",
                f"{metrics['recall']:.6f}",
                f"{metrics['f1']:.6f}",
                f"{metrics['iou']:.6f}",
            ]
        )


def save_checkpoint(path: Path, model, optimizer, epoch: int, metrics: dict[str, float], args: argparse.Namespace) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "args": serialize_args(args),
        },
        path,
    )


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = resolve_device(args.device)
    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / run_name

    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = create_loaders(args)
    print(f"Dataset root: {Path(args.dataset_root).resolve()}")
    print(f"Train/val/test pairs: {len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}")
    print(f"Albumentations available: {ALBUMENTATIONS_AVAILABLE}")
    print(f"Device: {device}")
    eval_batch_size = args.eval_batch_size if args.eval_batch_size > 0 else args.batch_size
    print(f"Train batch size: {args.batch_size}")
    print(f"Eval batch size: {eval_batch_size}")
    print(f"Eval mode: {args.eval_mode}")

    model = build_model(
        args.model,
        in_channels=3,
        n_classes=1,
        base_channels=args.base_channels,
        disable_alignment=args.disable_alignment,
        disable_context=args.disable_context,
        disable_scene_gate=args.disable_scene_gate,
        disable_boundary_head=args.disable_boundary_head,
    ).to(device)
    if args.init_checkpoint:
        init_info = load_matching_state_dict(model, Path(args.init_checkpoint), map_location=device)
        print(
            f"Initialized from checkpoint: {Path(args.init_checkpoint).resolve()} | "
            f"checkpoint_epoch={init_info['checkpoint_epoch']} matched={init_info['matched_keys']} "
            f"skipped_missing={len(init_info['skipped_missing'])} skipped_shape={len(init_info['skipped_shape'])}"
        )
    if args.pos_weight == "auto":
        pos_weight_value = estimate_pos_weight(Path(args.dataset_root), train_dataset.ids, args.pos_weight_masks)
    else:
        pos_weight_value = float(args.pos_weight)
    pos_weight = torch.tensor([pos_weight_value], device=device)
    effective_boundary_loss_weight = 0.0 if args.disable_boundary_head else float(args.boundary_loss_weight)
    criterion = {
        "change": nn.BCEWithLogitsLoss(pos_weight=pos_weight),
        "boundary": nn.BCEWithLogitsLoss(),
        "boundary_weight": effective_boundary_loss_weight,
        "dice_weight": float(args.dice_loss_weight),
    }
    teacher_model = None
    if args.distill_weight > 0.0:
        if args.teacher_config is None or args.teacher_checkpoint is None:
            raise ValueError("Teacher distillation requires --teacher-config and --teacher-checkpoint.")
        teacher_model = build_teacher_model(Path(args.teacher_config), Path(args.teacher_checkpoint), device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    use_amp = args.amp and device.type == "cuda"
    scaler = make_grad_scaler(use_amp)

    print(f"Model: {args.model}")
    print(f"Base channels: {args.base_channels}")
    print(f"Positive-class weight: {pos_weight_value:.4f}")
    print(f"Boundary loss weight: {effective_boundary_loss_weight:.4f}")
    print(f"Dice loss weight: {args.dice_loss_weight:.4f}")
    print(f"Hard-case sampler: {args.hardcase_sampler}")
    print(f"Distill weight: {args.distill_weight:.4f}")
    if args.model == "urbanlight_abnet_v4":
        print(
            "UrbanCDNet ablation flags: "
            f"disable_alignment={args.disable_alignment} "
            f"disable_context={args.disable_context} "
            f"disable_scene_gate={args.disable_scene_gate} "
            f"disable_boundary_head={args.disable_boundary_head}"
        )
    if teacher_model is not None:
        print(f"Teacher config: {Path(args.teacher_config).resolve()}")
        print(f"Teacher checkpoint: {Path(args.teacher_checkpoint).resolve()}")

    if args.dry_run:
        image_a, image_b, mask, sample_ids = next(iter(train_loader))
        image_a = image_a.to(device)
        image_b = image_b.to(device)
        with torch.no_grad():
            model_output = model(image_a, image_b)
            logits = extract_change_logits(model_output)
            if teacher_model is not None:
                teacher_probs = teacher_change_probability(teacher_model, image_a, image_b)
        print(f"Dry run batch IDs: {list(sample_ids)[:3]}")
        print(f"Input shape: {tuple(image_a.shape)}")
        print(f"Mask shape: {tuple(mask.shape)}")
        print(f"Logit shape: {tuple(logits.shape)}")
        if teacher_model is not None:
            print(f"Teacher prob shape: {tuple(teacher_probs.shape)}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {output_dir}")

    metrics_csv = output_dir / "metrics.csv"
    write_metrics_header(metrics_csv)
    best_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        train_loss, distill_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler,
            use_amp,
            teacher_model=teacher_model,
            distill_weight=float(args.distill_weight),
        )
        val_metrics = evaluate(model, val_loader, criterion, device, args.threshold, use_amp)
        append_metrics(metrics_csv, epoch, train_loss, val_metrics)
        save_checkpoint(output_dir / "checkpoint_last.pt", model, optimizer, epoch, val_metrics, args)

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            save_checkpoint(output_dir / "checkpoint_best.pt", model, optimizer, epoch, val_metrics, args)

        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.4f} "
            f"distill_loss={distill_loss:.4f} "
            f"val_f1={val_metrics['f1']:.4f} val_iou={val_metrics['iou']:.4f} "
            f"val_p={val_metrics['precision']:.4f} val_r={val_metrics['recall']:.4f}"
        )

    best_path = output_dir / "checkpoint_best.pt"
    if best_path.exists():
        checkpoint = load_torch_checkpoint(best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, criterion, device, args.threshold, use_amp)
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
        import json

        json.dump(test_metrics, f, indent=2)
    print(
        f"Test | f1={test_metrics['f1']:.4f} iou={test_metrics['iou']:.4f} "
        f"precision={test_metrics['precision']:.4f} recall={test_metrics['recall']:.4f}"
    )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the AIHub Siamese U-Net baseline.")
    parser.add_argument(
        "--model",
        choices=[
            "siamese_unet",
            "urbanlight_abnet",
            "urbanlight_abnet_v2",
            "urbanlight_abnet_v3",
            "urbanlight_abnet_v4",
            "urbancdnet",
        ],
        default="siamese_unet",
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=0,
        help="Batch size for validation/test. Use 0 to reuse --batch-size.",
    )
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--boundary-loss-weight", type=float, default=0.2)
    parser.add_argument("--dice-loss-weight", type=float, default=0.0)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--pos-weight", type=str, default="auto")
    parser.add_argument("--pos-weight-masks", type=int, default=500)
    parser.add_argument("--hardcase-sampler", action="store_true")
    parser.add_argument("--small-change-threshold", type=float, default=0.05)
    parser.add_argument("--small-change-weight", type=float, default=2.5)
    parser.add_argument("--medium-change-threshold", type=float, default=0.10)
    parser.add_argument("--medium-change-weight", type=float, default=1.5)
    parser.add_argument("--eval-mode", choices=["center_crop", "resize", "full"], default="center_crop")
    parser.add_argument("--teacher-config", type=Path, default=None)
    parser.add_argument("--teacher-checkpoint", type=Path, default=None)
    parser.add_argument("--distill-weight", type=float, default=0.0)
    parser.add_argument("--disable-alignment", action="store_true")
    parser.add_argument("--disable-context", action="store_true")
    parser.add_argument("--disable-scene-gate", action="store_true")
    parser.add_argument("--disable-boundary-head", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
