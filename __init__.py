"""MicaInk v0.1. Local, CPU-only image operators. No model or filesystem I/O."""

import torch as t
import torch.nn.functional as F
from PIL import Image, ImageFilter
import numpy as np

NODE_CLASS_MAPPINGS = {}


def op(name, inputs, outputs, lists=None, collect=False):
    def wrap(fn):
        attrs = dict(
            CATEGORY="MicaInk",
            FUNCTION="run",
            run=staticmethod(fn),
            INPUT_TYPES=classmethod(lambda cls: dict(required=inputs)),
            RETURN_TYPES=tuple(outputs.values()),
            RETURN_NAMES=tuple(outputs),
            INPUT_IS_LIST=collect,
        )
        if lists:
            attrs["OUTPUT_IS_LIST"] = lists
        NODE_CLASS_MAPPINGS["Mica" + name] = type("Mica" + name, (), attrs)
        return fn

    return wrap


I = ("IMAGE",)
M = ("MASK",)
S = ("STRING", dict(multiline=True, default=""))


def f(x):
    return ("FLOAT", dict(default=x, min=0.0, max=1.0, step=0.01))


def i(x, a, b, step=1):
    return ("INT", dict(default=x, min=a, max=b, step=step))


def single(x):
    if len(x) != 1:
        raise ValueError("请选择一张静态图片")
    return x.detach().cpu().float()


@op(
    "Script",
    dict(subject=S, scene=S, finish=S, variants=S, exclude=S),
    dict(prompt="STRING"),
    (True,),
)
def script(subject, scene, finish, variants, exclude):
    clean = lambda s: [a.strip() for a in s.replace("，", ",").split(",") if a.strip()]
    ban = {a.casefold() for a in clean(exclude)}
    lines = [l for l in variants.splitlines() if l.strip()] or [""]
    if len(lines) > 12:
        raise ValueError("每次最多 12 个变体")
    return (
        [
            ", ".join(
                dict.fromkeys(
                    a
                    for s in (subject, scene, l, finish)
                    for a in clean(s)
                    if a.casefold() not in ban
                )
            )
            for l in lines
        ],
    )


@op(
    "Regions",
    dict(
        width=i(832, 256, 2048, 64),
        height=i(1216, 256, 2048, 64),
        axis=(["horizontal", "vertical"],),
        split=f(0.5),
        blend=f(0.08),
    ),
    dict(base="LATENT", first="MASK", second="MASK", guide="IMAGE"),
)
def regions(width, height, axis, split, blend):
    if width % 8 or height % 8:
        raise ValueError("画幅需为 8 的倍数")
    y, x = t.meshgrid(
        (t.arange(height) + 0.5) / height,
        (t.arange(width) + 0.5) / width,
        indexing="ij",
    )
    a = (0.5 + (split - (x if axis == "horizontal" else y)) / max(blend, 1e-6)).clamp(
        0, 1
    )[None]
    return (
        {"samples": t.zeros(1, 4, height // 8, width // 8)},
        a,
        1 - a,
        t.stack((a, 1 - a, 1 - a), -1),
    )


@op(
    "Matte",
    dict(image=I, mask=M, grow=i(6, 0, 48), blur=i(5, 0, 64)),
    dict(soft="MASK", overlay="IMAGE", rgba="IMAGE", sticker="IMAGE"),
)
def matte(image, mask, grow, blur):
    x = single(image)[..., :3]
    m = single(mask)[0]
    if tuple(m.shape) != tuple(x.shape[1:3]) or m.max() <= 0:
        raise ValueError("遮罩为空或尺寸不符，请画蒙版或调整检测阈值")
    a = Image.fromarray((m.clamp(0, 1).numpy() * 255).astype("uint8"))

    def expand(n):
        b = a.filter(ImageFilter.MaxFilter(2 * n + 1)) if n else a
        return (
            t.from_numpy(np.array(b.filter(ImageFilter.GaussianBlur(blur))))[
                None, ..., None
            ]
            / 255
        )

    inner = expand(0)
    outer = expand(grow)
    return (
        outer[..., 0],
        x * (1 - outer * 0.4) + outer * t.tensor([0.4, 0.08, 0.12]),
        t.cat((x, inner), -1),
        t.cat(((x * inner + (outer - inner)) / outer.clamp_min(1e-6), outer), -1),
    )


@op(
    "Grade",
    dict(
        image=I,
        reference=I,
        match=f(0.25),
        saturation=f(0.5),
        contrast=f(0.5),
        vignette=f(0.1),
    ),
    dict(result="IMAGE", proof="IMAGE"),
)
def grade(image, reference, match, saturation, contrast, vignette):
    x = single(image)[..., :3]
    r = single(reference)[..., :3]

    def stats(z):
        return z.mean((1, 2), True), z.std(
            (1, 2), unbiased=False, keepdim=True
        ).clamp_min(0.03)

    a, b = stats(x)
    c, d = stats(r)
    y = x.lerp((x - a) * (d / b).clamp(0.6, 1.6) + c, match)
    l = (y * t.tensor([0.2126, 0.7152, 0.0722])).sum(-1, True)
    h, w = y.shape[1:3]
    dist = t.linspace(-1, 1, h)[:, None] ** 2 + t.linspace(-1, 1, w) ** 2
    z = (
        ((l + (y - l) * (2 * saturation) - 0.5) * 2 * contrast + 0.5)
        * (1 - vignette * dist[..., None] / 2)
    ).clamp(0, 1)
    return z, t.cat((x, z, (z - x).abs().mul(4).clamp(0, 1)), 2)


@op(
    "Divide",
    dict(image=I, tile=i(768, 256, 1536, 64), overlap=i(128, 32, 384, 8)),
    dict(patches="IMAGE", layout="MICA_LAYOUT"),
    (True, False),
)
def divide(image, tile, overlap):
    x = single(image)
    h, w = x.shape[1:3]
    if tile <= 0 or tile % 8 or not 0 < overlap < tile / 2:
        raise ValueError("分块边长为 8 的倍数，重叠小于半块")

    def positions(n):
        end = max(0, n - tile)
        return list(range(0, end, tile - overlap)) + [end]

    pos = [(a, b) for a in positions(h) for b in positions(w)]
    if len(pos) > 64:
        raise ValueError("超过 64 块，请缩小画幅")
    x = F.pad(
        x.permute(0, 3, 1, 2),
        (0, max(0, tile - w), 0, max(0, tile - h)),
        mode="replicate",
    ).permute(0, 2, 3, 1)
    return [x[:, a : a + tile, b : b + tile].contiguous() for a, b in pos], (
        h,
        w,
        tile,
        overlap,
        pos,
    )


@op(
    "Merge", dict(patches=I, layout=("MICA_LAYOUT",)), dict(image="IMAGE"), collect=True
)
def merge(patches, layout):
    if len(layout) != 1:
        raise ValueError("请一次处理一张原图")
    h, w, n, o, pos = layout[0]
    if len(pos) != len(patches):
        raise ValueError("分块缺失")
    channels = patches[0].shape[-1]
    if channels not in (3, 4) or any(
        tuple(x.shape) != (1, n, n, channels) for x in patches
    ):
        raise ValueError("分块大小或通道数不一致，请保持原块尺寸和 RGB 或 RGBA 通道")
    acc = t.zeros(1, max(h, n), max(w, n), channels)
    weight = t.zeros_like(acc[..., :1])
    q = (t.minimum(t.arange(n) + 1, n - t.arange(n)) / o).clamp_max(1)
    win = (q[:, None] * q)[..., None]
    for (a, b), p in zip(pos, patches):
        acc[:, a : a + n, b : b + n] += single(p) * win
        weight[:, a : a + n, b : b + n] += win
    return (acc[:, :h, :w] / weight[:, :h, :w],)


@op("Sheet", dict(images=I, columns=i(2, 1, 6)), dict(sheet="IMAGE"), collect=True)
def sheet(images, columns):
    if not images or len({tuple(z.shape[1:3]) for z in images}) > 1:
        raise ValueError("请提供相同尺寸的图片")
    x = t.cat([z[..., :3].cpu() for z in images])
    c = min(len(x), columns[0])
    h, w = x.shape[1:3]
    y = t.full((1, ((len(x) + c - 1) // c) * (h + 8), c * (w + 8), 3), 0.12)
    for k, p in enumerate(x):
        a = k // c * (h + 8) + 4
        b = k % c * (w + 8) + 4
        y[:, a : a + h, b : b + w] = p[..., :3]
    return (y,)


@op(
    "Focus",
    dict(image=I, mask=M, margin=i(96, 0, 512), side=i(768, 256, 1536, 64)),
    dict(crop="IMAGE", mask="MASK", area="MICA_AREA"),
)
def focus(image, mask, margin, side):
    x = single(image)
    m = single(mask)
    h, w = x.shape[1:3]
    pts = t.nonzero(m[0] > 0.01)
    if not len(pts) or m.shape != x.shape[:3]:
        raise ValueError("请先画蒙版")
    a, b = (pts.amin(0) - margin).clamp_min(0).tolist()
    c, d = (pts.amax(0) + margin + 1).tolist()
    c = min(h, c)
    d = min(w, d)
    size = tuple(
        max(64, round(side * k / max(c - a, d - b) / 8) * 8) for k in (c - a, d - b)
    )
    return (
        F.interpolate(x[:, a:c, b:d].movedim(-1, 1), size, mode="bilinear").movedim(
            1, -1
        ),
        F.interpolate(m[:, None, a:c, b:d], size, mode="bilinear")[:, 0],
        (a, b, c, d),
    )


@op(
    "Restore",
    dict(image=I, original=I, mask=M, area=("MICA_AREA",)),
    dict(result="IMAGE"),
)
def restore(image, original, mask, area):
    a, b, c, d = area
    y = single(original).clone()
    if mask.shape != y.shape[:3] or not (
        0 <= a < c <= y.shape[1] and 0 <= b < d <= y.shape[2]
    ):
        raise ValueError("回贴需要原图尺寸的蒙版和对应区域")
    if image.shape[-1] != y.shape[-1]:
        raise ValueError("回贴图与原图的通道数不一致")
    patch = F.interpolate(
        single(image).movedim(-1, 1), (c - a, d - b), mode="bilinear"
    ).movedim(1, -1)
    y[:, a:c, b:d].lerp_(patch, single(mask).clamp(0, 1)[:, a:c, b:d, None])
    return (y,)


@op(
    "Protect",
    dict(image=I, subject=M, edges=I, tags=S, keep=S, background_edges=f(0.08)),
    dict(background="MASK", hint="IMAGE", appearance="STRING", isolate="IMAGE"),
)
def protect(image, subject, edges, tags, keep, background_edges):
    x = single(image)
    a = single(subject).clamp(0, 1)
    e = single(edges)
    if (
        a.shape != x.shape[:3]
        or e.shape != x.shape
        or a.max() < 0.1
        or (1 - a).max() < 0.1
    ):
        raise ValueError("请检查人像蒙版和边缘图")
    keys = [k.strip().casefold() for k in keep.split(",") if k.strip()]
    style = ", ".join(
        w.strip() for w in tags.split(",") if any(k in w.casefold() for k in keys)
    )
    return (
        1 - a,
        e * (background_edges + (1 - background_edges) * a[..., None]),
        style,
        x * a[..., None] + 0.5 * (1 - a[..., None]),
    )
