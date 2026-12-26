import pathlib, json, torch as t

root = pathlib.Path(__file__).resolve().parent
import importlib.util

spec = importlib.util.spec_from_file_location("mica", root / "__init__.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
t.set_num_threads(2)
t.manual_seed(2)
assert m.script("red,red", "sky", "ink", "day\nnight", "sky")[0] == [
    "red, day, ink",
    "red, night, ink",
]
for axis in ["horizontal", "vertical"]:
    z, a, b, g = m.regions(832, 1216, axis, 0.5, 0.08)
    assert z["samples"].shape == (1, 4, 152, 104) and (a + b == 1).all()
for h, w in [(1, 1), (137, 274), (432, 512), (777, 513), (1216, 832)]:
    x = t.rand(1, h, w, 3)
    patches, l = m.divide(x, 256, 64)
    y = m.merge(patches, [l])[0]
    err = float((x - y).abs().max())
    assert err < 1e-6
    print(h, w, len(patches), err)
    y, proof = m.grade(x, x, 0, 0.5, 0.5, 0)
    assert (y - x).abs().max() < 1e-6 and proof.shape[2] == 3 * w
mask = t.zeros(1, h, w)
mask[:, :32, -40:] = 1
soft, overlay, rgba, sticker = m.matte(x, mask, 5, 2)
assert rgba.shape[-1] == 4 and (sticker[..., 3] >= rgba[..., 3]).all()
crop, local, area = m.focus(x, soft, 96, 768)
rest = m.restore(t.zeros_like(crop), x, soft, area)[0]
assert (rest[soft == 0] == x[soft == 0]).all() and rest[0, 1, -1].max() == 0
assert m.sheet([x, x, x], [2])[0].shape == (1, (h + 8) * 2, (w + 8) * 2, 3)
for fn, args in [
    (m.divide, (x, 256, 128)),
    (m.matte, (x, mask * 0, 1, 1)),
    (m.script, ("", "", "", "x\n" * 13, "")),
]:
    try:
        fn(*args)
    except ValueError:
        continue
    raise AssertionError(fn)
bg, hint, style, cut = m.protect(
    x, mask, t.ones_like(x), "red hair, sky, blue eyes", "hair,eyes", 0.0
)
assert (
    style == "red hair, blue eyes"
    and (bg + mask == 1).all()
    and (hint[..., 0] == mask).all()
)
rgba = t.rand(1, 259, 310, 4)
patches, layout = m.divide(rgba, 256, 64)
assert t.allclose(m.merge(patches, [layout])[0], rgba, atol=1e-6)
for fn, args in [
    (m.divide, (x, 256, 0)),
    (m.merge, (patches[:1], [layout])),
    (m.merge, ([z[:, :15] for z in patches], [layout])),
    (m.restore, (x, x, mask[:, :1], area)),
]:
    try:
        fn(*args)
    except ValueError:
        continue
    raise AssertionError(fn)
assert len(m.NODE_CLASS_MAPPINGS) == 10
files = sorted((root / "workflows").glob("*.json"))
assert len(files) == 17
for p in files:
    d = json.loads(p.read_text("utf8"))
    ns = {n["id"]: n for n in d["nodes"]}
    for node in ns.values():
        if node["type"].startswith("Mica"):
            assert node["type"] in m.NODE_CLASS_MAPPINGS
    seen = set()
    for l, a, b, c, e, typ in d["links"]:
        o = ns[a]["outputs"][b]
        i = ns[c]["inputs"][e]
        assert (
            l not in seen
            and l in o["links"]
            and l == i["link"]
            and o["type"] == typ == i["type"]
            and a < c
        )
        seen.add(l)
    assert len(seen) == d["last_link_id"]
    assert sum(len(o["links"]) for n in ns.values() for o in n["outputs"]) == len(seen)
    assert sum(i["link"] is not None for n in ns.values() for i in n["inputs"]) == len(
        seen
    )
    print(p.stem, len(ns), len(seen))
print("CPU checks passed")
