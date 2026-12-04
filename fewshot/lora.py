"""LoRA on the CLIP vision encoder, written by hand (no peft).

LoRALinear wraps a frozen nn.Linear: out = base(x) + lora_scale * B(A(x)), rank 8, on q_proj
and v_proj of every vision-encoder layer. The text encoder is never touched. A starts random
and B at zero, so a fresh LoRA changes nothing.

merge() folds src_alpha * lora_scale * B @ A of a trained source adapter into the frozen
weights and puts a fresh LoRA on top. src_alpha is the source-retention knob (how much of
the source adapter is kept); lora_scale is LoRA's own fixed factor. They are separate things.

Training: the fresh LoRA, the head's W and its log_s are trained, nothing else. Images go
through a random resized crop and a horizontal flip. Evaluation uses the pinned
CLIPImageProcessor in fp32: its resize and center crop are cached once as uint8 (before
normalization, lossless) and its own rescale-and-normalize runs on the GPU per batch.
"""
import copy
import functools
import hashlib
import json
import math
import numbers
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

from fewshot.clip_model import MODEL_ID, REVISION, get_device, load_model, load_processor
from fewshot.evaluate import check_test_allowed, split_rows
from fewshot.features import NUM_WORKERS, image_root, index_path, read_index
from fewshot.heads import CosineHead, clip_logit_scale
from fewshot.shots import file_sha256

RANK = 8
LORA_SCALE = 1.0
TARGETS = ("q_proj", "v_proj")
BATCH_SIZE = 64
EVAL_BATCH_SIZE = 256
CROP_SCALE = (0.5, 1.0)
EVAL_CACHE_DIR = Path("cache/eval_images")


# ---------------------------------------------------------------- LoRA layer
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


# ---------------------------------------------------------------- model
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


@functools.cache
def _template():
    """The pinned CLIP, loaded from disk once per process and kept on the CPU."""
    return load_model("cpu")


@functools.cache
def processor():
    return load_processor()


def build(W_init, seed, adapter=None, src_alpha=0.0, device=None):
    """A copy of the pinned CLIP + LoRA, optionally with src_alpha of a source adapter merged in,
    a fresh LoRA (seeded) on top, and a CosineHead from W_init with s reset to CLIP's scale."""
    device = device or get_device()
    clip = copy.deepcopy(_template()).to(device)
    add_lora(clip)
    if adapter is not None:
        merge(clip, adapter, src_alpha)
    reset_lora(clip, seed)
    head = CosineHead(W_init, clip_logit_scale()).to(device)
    return LoRAClassifier(clip, head).eval()


# ---------------------------------------------------------------- evaluation images
class RawEvalImages(torch.utils.data.Dataset):
    """The processor's resize + center crop only, as uint8 (no rescale or normalize)."""

    def __init__(self, root, rel_paths):
        self.root, self.rel_paths = Path(root), rel_paths

    def __len__(self):
        return len(self.rel_paths)

    def __getitem__(self, i):
        with Image.open(self.root / self.rel_paths[i]) as im:
            x = processor()(images=im.convert("RGB"), return_tensors="pt",
                            do_rescale=False, do_normalize=False)["pixel_values"][0]
        if x.dtype != torch.uint8:
            raise TypeError(f"expected uint8 crops from the processor, got {x.dtype}")
        return x


def raw_eval_images(rel_paths):
    dl = torch.utils.data.DataLoader(RawEvalImages(image_root(), rel_paths), batch_size=EVAL_BATCH_SIZE,
                                     num_workers=NUM_WORKERS)
    return np.concatenate([x.numpy() for x in dl])


def processor_sha256():
    return hashlib.sha256(json.dumps(processor().to_dict(), sort_keys=True, default=str).encode()).hexdigest()


def eval_images(dataset, domain, split, cache_dir=EVAL_CACHE_DIR, *, allow_confirmation=False):
    """(ids, labels, uint8 crops (n, 3, 224, 224)) of one domain's split, cached on disk."""
    if split == "test":
        check_test_allowed(dataset, domain, allow_confirmation=allow_confirmation)
    ids, y = split_rows(dataset, domain, split)
    meta = {"model": MODEL_ID, "revision": REVISION, "processor_sha256": processor_sha256(),
            "index_sha256": file_sha256(index_path(dataset)),
            "ids_sha256": hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest()}
    path = Path(cache_dir) / f"{dataset}_{domain}_{split}.npy"
    meta_path = path.with_suffix(".json")
    if path.exists():
        if json.loads(meta_path.read_text(encoding="utf-8")) != meta:
            raise ValueError(f"{path} was built from different images or preprocessing; delete it to rebuild")
        return ids, y, np.load(path, mmap_mode="r")
    rel = read_index(dataset)
    images = raw_eval_images([rel[i] for i in ids])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, images)
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return ids, y, np.load(path, mmap_mode="r")


def normalize_pixels(x_uint8):
    """The processor's own fused rescale-and-normalize, on whatever device x is on."""
    p = processor()
    return p.rescale_and_normalize(x_uint8, True, p.rescale_factor, True, p.image_mean, p.image_std)


@torch.no_grad()
def image_features(model, images_uint8, batch_size=EVAL_BATCH_SIZE):
    """fp32, L2-normalized features of uint8 crops, with the evaluation preprocessing."""
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(images_uint8), batch_size):
        x = torch.from_numpy(np.ascontiguousarray(images_uint8[i:i + batch_size])).to(device)
        f = model.features(normalize_pixels(x)).float()
        out.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
    return np.concatenate(out)


def predict(model, images_uint8):
    X = image_features(model, images_uint8)
    W = F.normalize(model.head.W.detach().float(), dim=-1).cpu().numpy()
    return (X @ W.T).argmax(1)


# ---------------------------------------------------------------- training images
def train_transform():
    p = processor()
    return T.Compose([
        T.RandomResizedCrop(p.crop_size["height"], scale=CROP_SCALE, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(p.image_mean, p.image_std),
    ])


class AugmentedImages(torch.utils.data.Dataset):
    """Every row of one index file. An item is (row, label, sample_seed); the augmentation is
    seeded per item, so a batch does not depend on which worker loads it."""

    def __init__(self, root, rel_paths):
        self.root, self.rel_paths, self.transform = Path(root), rel_paths, train_transform()

    def __len__(self):
        return len(self.rel_paths)

    def __getitem__(self, item):
        row, label, sample_seed = item
        torch.manual_seed(sample_seed)
        with Image.open(self.root / self.rel_paths[row]) as im:
            return self.transform(im.convert("RGB")), label


class ItemSampler(torch.utils.data.Sampler):
    """Yields whatever list of items is set before each pass; lets one persistent DataLoader serve many runs."""

    def __init__(self):
        self.items = []

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)


class ImageStream:
    """One persistent-worker DataLoader per index file."""

    def __init__(self, dataset, batch_size=BATCH_SIZE):
        self.sampler = ItemSampler()
        self.loader = torch.utils.data.DataLoader(
            AugmentedImages(image_root(), read_index(dataset)), batch_size=batch_size, sampler=self.sampler,
            num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(), persistent_workers=True)

    def batches(self, items):
        self.sampler.items = list(items)
        return iter(self.loader)


@functools.cache
def image_stream(dataset):
    return ImageStream(dataset)


def batch_order(n, steps, batch_size, seed):
    """Indices for `steps` batches: shuffled passes over all n items, continuing across pass
    boundaries, so every batch has exactly batch_size items."""
    rng = np.random.default_rng(seed)
    need, order = steps * batch_size, []
    while len(order) < need:
        order.extend(rng.permutation(n).tolist())
    return order[:need]


def train_items(rows, labels, steps, seed, batch_size=BATCH_SIZE):
    """(row, label, sample_seed) for every sample of a run; sample seeds are unique per (seed, position)."""
    order = batch_order(len(rows), steps, batch_size, seed)
    return [(int(rows[j]), int(labels[j]), seed * 2**32 + k) for k, j in enumerate(order)]


JOINT_SOURCE_SEED_OFFSET = 1_000_000


def joint_items(rows, labels, source_rows, source_labels, steps, seed, batch_size=BATCH_SIZE):
    """Alternating batches: target batch t, then source batch t. The source order and sample
    seeds come from seed + JOINT_SOURCE_SEED_OFFSET, so they never collide with the target's."""
    tgt = train_items(rows, labels, steps, seed, batch_size)
    src = train_items(source_rows, source_labels, steps, seed + JOINT_SOURCE_SEED_OFFSET, batch_size)
    return [x for t in range(steps) for part in (tgt, src) for x in part[t * batch_size:(t + 1) * batch_size]]


def train(model, dataset, rows, labels, steps, lr, seed, cosine=False, checkpoints=(), callback=None,
          source=None):
    """Fixed-step AdamW (no weight decay, one lr for both groups) on the fresh LoRA, W and log_s.
    rows are ids of `dataset`'s index. bf16 autocast for the encoder forward; the head and all
    trainable parameters stay fp32. With cosine=True the lr decays to 0 over `steps`.
    callback(step) runs after each step listed in checkpoints.
    source=(rows, labels) of the same index: joint training, every step is BATCH_SIZE target
    images + BATCH_SIZE source images under one loss (mean over all 2 * BATCH_SIZE)."""
    device = next(model.parameters()).device
    groups = [{"params": lora_parameters(model.clip)}, {"params": list(model.head.parameters())}]
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps) if cosine else None
    checkpoints = set(checkpoints)
    if source is None:
        batches = image_stream(dataset).batches(train_items(rows, labels, steps, seed))
    else:
        it = image_stream(dataset).batches(joint_items(rows, labels, *source, steps, seed))
        batches = ((torch.cat([xt, xs]), torch.cat([yt, ys])) for (xt, yt), (xs, ys) in zip(it, it))
    for step, (x, y) in enumerate(batches, 1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            f = model.features(x)
        loss = F.cross_entropy(model.head(f.float()), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        if step in checkpoints and callback is not None:
            callback(step)
    return model
