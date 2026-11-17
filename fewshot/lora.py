"""LoRA on the CLIP vision encoder, written by hand (no peft).

LoRALinear wraps a frozen nn.Linear: out = base(x) + lora_scale * B(A(x)), rank 8, on q_proj
and v_proj of every vision-encoder layer. The text encoder is never touched. A starts random
and B at zero, so a fresh LoRA changes nothing.

merge() folds src_alpha * lora_scale * B @ A of a trained source adapter into the frozen
weights and puts a fresh LoRA on top. src_alpha is the source-retention knob (how much of
the source adapter is kept); lora_scale is LoRA's own fixed factor. They are separate things.

Training: the fresh LoRA, the head's W and its log_s are trained, nothing else. Images go
through a random resized crop and a horizontal flip; evaluation uses the pinned
CLIPImageProcessor, exactly as the feature cache does, and runs in fp32.
"""
import math
import numbers

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T

from fewshot.clip_model import get_device, load_model, load_processor
from fewshot.features import NUM_WORKERS, ImageDataset, image_root
from fewshot.heads import CosineHead, clip_logit_scale

RANK = 8
LORA_SCALE = 1.0
TARGETS = ("q_proj", "v_proj")
BATCH_SIZE = 64
EVAL_BATCH_SIZE = 256
CROP_SCALE = (0.5, 1.0)


class LoRALinear(nn.Module):
    """out = base(x) + scale * B(A(x)), with base frozen."""

    def __init__(self, base, rank=RANK, scale=LORA_SCALE):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.scale = scale
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=dev))
        self.B = nn.Parameter(torch.empty(base.out_features, rank, device=dev))
        self.reset()

    def reset(self):
        """A random (the nn.Linear init), B zero: the LoRA term is exactly zero."""
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A), self.B)


def target_names(model):
    """Names of the q_proj and v_proj Linears of the vision encoder."""
    return [n for n, m in model.named_modules()
            if n.startswith("vision_model.") and n.rsplit(".", 1)[-1] in TARGETS and isinstance(m, nn.Linear)]


def add_lora(model):
    """Freeze every parameter, then wrap each target Linear in a LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)
    names = target_names(model)
    if not names:
        raise ValueError("no vision-encoder q_proj/v_proj found")
    for name in names:
        parent, child = name.rsplit(".", 1)
        module = model.get_submodule(parent)
        setattr(module, child, LoRALinear(getattr(module, child)))
    return names


def lora_modules(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def lora_parameters(model):
    return [p for m in lora_modules(model).values() for p in (m.A, m.B)]


def reset_lora(model, seed):
    torch.manual_seed(seed)
    for m in lora_modules(model).values():
        m.reset()


def get_adapter(model):
    """The trained LoRA as plain CPU tensors."""
    mods = lora_modules(model)
    scales = {m.scale for m in mods.values()}
    if len(scales) != 1:
        raise ValueError(f"LoRA modules have different scales: {scales}")
    return {"scale": scales.pop(),
            "modules": {n: {"A": m.A.detach().cpu().clone(), "B": m.B.detach().cpu().clone()}
                        for n, m in mods.items()}}


def check_src_alpha(src_alpha):
    if isinstance(src_alpha, bool) or not isinstance(src_alpha, numbers.Real) or not 0 <= src_alpha <= 1:
        raise ValueError(f"src_alpha must be a number in [0, 1], got {src_alpha!r}")


@torch.no_grad()
def merge(model, adapter, src_alpha):
    """base.weight += src_alpha * scale * B @ A for every LoRA module, then a fresh LoRA on top
    (call reset_lora with a seed afterwards for a reproducible A)."""
    check_src_alpha(src_alpha)
    mods = lora_modules(model)
    if set(mods) != set(adapter["modules"]):
        raise ValueError("adapter modules do not match the model's LoRA modules")
    for name, m in mods.items():
        a = adapter["modules"][name]
        A = a["A"].to(m.base.weight.device, torch.float32)
        B = a["B"].to(m.base.weight.device, torch.float32)
        m.base.weight += (src_alpha * adapter["scale"] * (B @ A)).to(m.base.weight.dtype)
        m.reset()


class LoRAClassifier(nn.Module):
    """CLIP image encoder (with LoRA) -> projected features -> CosineHead."""

    def __init__(self, clip, head):
        super().__init__()
        self.clip, self.head = clip, head

    def features(self, x):
        f = self.clip.get_image_features(pixel_values=x)
        return f if torch.is_tensor(f) else f.pooler_output

    def forward(self, x):
        return self.head(self.features(x).float())


def build(W_init, seed, adapter=None, src_alpha=0.0, device=None):
    """Fresh pinned CLIP + LoRA, optionally with src_alpha of a source adapter merged in, a fresh
    LoRA (seeded) on top, and a CosineHead from W_init with s reset to CLIP's scale."""
    device = device or get_device()
    clip = load_model(device)
    add_lora(clip)
    if adapter is not None:
        merge(clip, adapter, src_alpha)
    reset_lora(clip, seed)
    head = CosineHead(W_init, clip_logit_scale()).to(device)
    return LoRAClassifier(clip, head).eval()


def train_transform(processor):
    size = processor.crop_size["height"]
    return T.Compose([
        T.RandomResizedCrop(size, scale=CROP_SCALE, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(processor.image_mean, processor.image_std),
    ])


class LabeledImages(torch.utils.data.Dataset):
    def __init__(self, root, rel_paths, labels, transform):
        self.root, self.rel_paths, self.labels, self.transform = root, rel_paths, labels, transform

    def __len__(self):
        return len(self.rel_paths)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(self.root / self.rel_paths[i]) as im:
            return self.transform(im.convert("RGB")), int(self.labels[i])


def batch_order(n, steps, batch_size, seed):
    """Indices for `steps` batches: shuffled passes over all n items, continuing across pass
    boundaries, so every batch has exactly batch_size items."""
    rng = np.random.default_rng(seed)
    need, order = steps * batch_size, []
    while len(order) < need:
        order.extend(rng.permutation(n).tolist())
    return order[:need]


def train(model, rel_paths, labels, steps, lr, seed, batch_size=BATCH_SIZE, checkpoints=(), callback=None):
    """Fixed-step AdamW (no weight decay, one lr for both groups) on the fresh LoRA, W and log_s.
    bf16 autocast for the encoder forward; the head and all trainable parameters stay fp32.
    callback(step) runs after each step listed in checkpoints."""
    device = next(model.parameters()).device
    groups = [{"params": lora_parameters(model.clip)}, {"params": list(model.head.parameters())}]
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=0.0)
    ds = LabeledImages(image_root(), rel_paths, labels, train_transform(load_processor()))
    dl = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, sampler=batch_order(len(ds), steps, batch_size, seed),
        num_workers=NUM_WORKERS, pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed))
    checkpoints = set(checkpoints)
    for step, (x, y) in enumerate(dl, 1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            f = model.features(x)
        loss = F.cross_entropy(model.head(f.float()), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in checkpoints and callback is not None:
            callback(step)
    return model


@torch.no_grad()
def image_features(model, rel_paths, batch_size=EVAL_BATCH_SIZE):
    """fp32, L2-normalized features with the evaluation preprocessing."""
    device = next(model.parameters()).device
    dl = torch.utils.data.DataLoader(ImageDataset(image_root(), rel_paths, load_processor()),
                                     batch_size=batch_size, num_workers=NUM_WORKERS,
                                     pin_memory=device.type == "cuda")
    out = []
    for x in dl:
        f = model.features(x.to(device, non_blocking=True)).float()
        out.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
    return np.concatenate(out)


def predict(model, rel_paths):
    X = image_features(model, rel_paths)
    W = F.normalize(model.head.W.detach().float(), dim=-1).cpu().numpy()
    return (X @ W.T).argmax(1)
