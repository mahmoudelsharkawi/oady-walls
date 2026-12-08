"""OADY wallpaper generator: original, procedurally generated wallpapers.

Usage: python3 gen.py OUT_DIR [PER_CATEGORY]
Writes OUT_DIR/full/<id>.jpg, OUT_DIR/thumb/<id>.jpg and OUT_DIR/meta.json
"""
import colorsys
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter, zoom

W, H = 1290, 2796  # iPhone Pro Max native resolution
FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')
FONT_URLS = {
    # Open Font License fonts from github.com/google/fonts
    'ArefRuqaa-Bold.ttf': 'https://raw.githubusercontent.com/google/fonts/main/ofl/arefruqaa/ArefRuqaa-Bold.ttf',
    'Amiri-Bold.ttf': 'https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Bold.ttf',
    'ReemKufi%5Bwght%5D.ttf': 'https://raw.githubusercontent.com/google/fonts/main/ofl/reemkufi/ReemKufi%5Bwght%5D.ttf',
}


def ensure_fonts():
    import urllib.request
    os.makedirs(FONTS, exist_ok=True)
    for name, url in FONT_URLS.items():
        path = os.path.join(FONTS, name)
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)

CATEGORIES = [
    ('gradient', 'تدرّجات', 'Gradient', '🌈'),
    ('dunes', 'صحراء', 'Dunes', '🏜️'),
    ('arabesque', 'نقوش عربية', 'Arabesque', '✨'),
    ('calligraphy', 'خط عربي', 'Calligraphy', '✒️'),
    ('space', 'فضاء', 'Space', '🪐'),
    ('abstract', 'تجريدي', 'Abstract', '🎨'),
    ('minimal', 'مينيمال', 'Minimal', '⚪'),
    ('dark', 'دارك', 'Dark', '🖤'),
]

PALETTES = [
    ('غروب', 'SUNSET', ['#1a0b2e', '#7a1f5c', '#e8465a', '#ffb35c', '#ffe9b0']),
    ('محيط', 'OCEAN', ['#020c1b', '#0a3d62', '#1e7fa8', '#5fd3e8', '#d9fbff']),
    ('زمرد', 'EMERALD', ['#03150f', '#0b3d2e', '#138a5e', '#5fe0a1', '#e6fff3']),
    ('لافندر', 'LAVENDER', ['#120b24', '#3d2a7a', '#8a6be8', '#d4b8ff', '#fff0ff']),
    ('ذهب', 'GOLD', ['#0d0904', '#3d2a10', '#9c6b25', '#d9b26f', '#fff1cf']),
    ('ورد', 'ROSE', ['#1f0712', '#6b1638', '#d94a7a', '#ffa3c0', '#fff0f5']),
    ('فجر', 'DAWN', ['#0e1a2b', '#3b4f7a', '#e08b6b', '#ffcf9e', '#fff8ea']),
    ('نيون', 'NEON', ['#05010f', '#2a0a5e', '#ff2e88', '#00e5ff', '#f5ff7a']),
    ('رمل', 'SAND', ['#1c120a', '#5e3b1e', '#c4844a', '#ecc493', '#fff6e8']),
    ('ليل', 'MIDNIGHT', ['#000000', '#0a0f24', '#1d2b5e', '#4a6fd9', '#b8ccff']),
    ('نار', 'EMBER', ['#0a0000', '#4a0700', '#c42a00', '#ff7a1a', '#ffd27a']),
    ('نعناع', 'MINT', ['#04140f', '#0e4034', '#2fa38a', '#9ff0d6', '#f0fffa']),
]

WARM = [p for p in PALETTES if p[1] in ('SUNSET', 'GOLD', 'DAWN', 'SAND', 'EMBER', 'ROSE', 'EMERALD', 'MIDNIGHT')]

WORDS = [
    ('صبر', 'PATIENCE'), ('أمل', 'HOPE'), ('سلام', 'PEACE'), ('نور', 'LIGHT'),
    ('حلم', 'DREAM'), ('رضا', 'CONTENT'), ('الحمد لله', 'GRATITUDE'),
    ('يا رب', 'YA RAB'), ('ما شاء الله', 'MASHALLAH'), ('هدوء', 'CALM'),
    ('توكلت على الله', 'TAWAKKUL'), ('لا تحزن', "DON'T GRIEVE"),
    ('بسم الله', 'BISMILLAH'), ('سكينة', 'SERENITY'), ('شغف', 'PASSION'),
    ('ثقة', 'TRUST'), ('إيمان', 'FAITH'), ('بركة', 'BARAKA'), ('فرح', 'JOY'),
    ('عزيمة', 'RESOLVE'), ('حب', 'LOVE'), ('وطن', 'HOMELAND'), ('أصالة', 'HERITAGE'),
    ('استغفر الله', 'ISTIGHFAR'), ('سبحان الله', 'SUBHANALLAH'), ('الله أكبر', 'ALLAHU AKBAR'),
    ('إن مع العسر يسرا', 'EASE AFTER HARDSHIP'), ('كن جميلاً', 'BE BEAUTIFUL'), ('طموح', 'AMBITION'),
    ('وفاء', 'LOYALTY'), ('صدق', 'HONESTY'), ('قوة', 'STRENGTH'), ('نجاح', 'SUCCESS'),
    ('عائلة', 'FAMILY'), ('رحمة', 'MERCY'), ('خير', 'GOODNESS'), ('حكمة', 'WISDOM'),
    ('جمال', 'BEAUTY'), ('سعادة', 'HAPPINESS'), ('يقين', 'CERTAINTY'),
]


def hex2rgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32) / 255


def ramp(t, colors):
    """Map t in [0,1] (array) through a list of hex colors."""
    cs = np.stack([hex2rgb(c) for c in colors])
    t = np.clip(t, 0, 1) * (len(cs) - 1)
    i = np.clip(np.floor(t).astype(int), 0, len(cs) - 2)
    f = (t - i)[..., None]
    return cs[i] * (1 - f) + cs[i + 1] * f


def noise(rng, scale, h=H, w=W, octaves=1):
    """Smooth value noise in [0,1]."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        s = max(2, int(scale * 2 ** o))
        small = rng.random((int(h / w * s) + 2, s + 2)).astype(np.float32)
        small = gaussian_filter(small, 0.8)
        big = zoom(small, (h / small.shape[0], w / small.shape[1]), order=3)[:h, :w]
        out += big * amp
        total += amp
        amp *= 0.5
    out /= total
    out -= out.min()
    out /= max(out.max(), 1e-6)
    return out


def grain(img, rng, amount=0.025):
    return img + rng.normal(0, amount, img.shape).astype(np.float32)


def to_image(arr):
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))


def grid():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    return x / W, y / H


# ───────────────────────── generators ─────────────────────────

def gen_gradient(rng, pal):
    """Soft mesh gradient made of big blurred color blobs."""
    x, y = grid()
    cols = [hex2rgb(c) for c in pal[1:]]
    img = np.zeros((H, W, 3), np.float32) + hex2rgb(pal[0])
    for _ in range(9):
        cx, cy = rng.random(), rng.random()
        r = rng.uniform(0.25, 0.6)
        d = np.sqrt(((x - cx) * W / H) ** 2 + (y - cy) ** 2)
        a = np.exp(-(d / r) ** 2 * 2.2)[..., None] * rng.uniform(0.55, 0.95)
        c = cols[rng.integers(len(cols))]
        img = img * (1 - a) + c * a
    warp = noise(rng, 3) - 0.5
    img = np.roll(img, int(warp.mean() * 40), axis=0)
    return grain(img, rng, 0.018)


def gen_dunes(rng, pal):
    """Layered desert dunes under a glowing sky, with sun."""
    x, y = grid()
    sky = ramp(1 - y * 1.6, pal[::-1][:4] if rng.random() < 0.5 else [pal[1], pal[2], pal[3], pal[4]])
    img = sky.copy()
    sx, sy = rng.uniform(0.25, 0.75), rng.uniform(0.38, 0.52)
    d = np.sqrt(((x - sx) * W / H) ** 2 + (y - sy) ** 2)
    sun = np.clip(1 - d / 0.055, 0, 1) ** 0.5
    glow = np.exp(-(d / 0.18) ** 2) * 0.6
    img += (sun[..., None] * 0.9 + glow[..., None] * 0.5) * hex2rgb(pal[4])
    layers = 6
    base = rng.uniform(0.5, 0.58)
    for k in range(layers):
        t = k / (layers - 1)
        top = base + t * 0.36
        amp = 0.02 + 0.025 * rng.random()
        f1, f2 = rng.uniform(0.8, 2.2), rng.uniform(2.5, 4.5)
        p1, p2 = rng.random() * 6.28, rng.random() * 6.28
        xs = np.linspace(0, 1, W)
        ridge = top + amp * np.sin(xs * f1 * math.pi + p1) + amp * 0.35 * np.sin(xs * f2 * math.pi + p2)
        mask = y > ridge[None, :]
        shade = ramp(np.full((H, W), 1 - t * 0.85), [pal[0], pal[1], pal[2], pal[3]])
        # light on the slope
        slope = np.gradient(ridge)[None, :] * W
        lit = np.clip(0.5 - slope * 2, 0, 1)
        col = shade * (0.75 + 0.35 * lit[..., None] * (1 - t))
        haze = (1 - t) * 0.45
        col = col * (1 - haze) + sky * haze
        img = np.where(mask[..., None], col, img)
    return grain(img, rng, 0.02)


def star_path(cx, cy, r, rot=0.0):
    pts = []
    for k in range(16):
        a = rot + k * math.pi / 8
        rr = r if k % 2 == 0 else r * 0.62
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def gen_arabesque(rng, pal):
    """Gold Islamic geometric star tiling on a deep background."""
    bg = ramp(np.tile(np.linspace(0, 1, H)[:, None], (1, W)), [pal[0], pal[1], pal[0]])
    img = to_image(grain(bg, rng, 0.012)).convert('RGBA')
    over = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(over)
    step = rng.choice([180, 220, 260])
    line = tuple(int(v * 255) for v in hex2rgb('#D9B26F' if rng.random() < 0.6 else pal[4])) + (235,)
    fill = tuple(int(v * 255) for v in hex2rgb(pal[2])) + (int(rng.uniform(25, 70)),)
    lw = int(rng.choice([6, 8, 10]))
    for gy in range(-1, H // step + 2):
        for gx in range(-1, W // step + 2):
            cx = gx * step + (step / 2 if gy % 2 else 0)
            cy = gy * step * 0.87
            dr.polygon(star_path(cx, cy, step * 0.42, math.pi / 16), outline=line, fill=fill, width=lw)
            dr.ellipse([cx - step * 0.12, cy - step * 0.12, cx + step * 0.12, cy + step * 0.12],
                       outline=line, width=max(2, lw - 2))
            # connecting rhombus between stars
            mx, my = cx + step / 2, cy + step * 0.435
            r = step * 0.16
            dr.polygon([(mx, my - r), (mx + r, my), (mx, my + r), (mx - r, my)], outline=line, width=max(2, lw - 2))
    over = over.filter(ImageFilter.GaussianBlur(0.6))
    img = Image.alpha_composite(img, over)
    # vignette + central glow
    x, y = grid()
    d = np.sqrt(((x - 0.5) * W / H) ** 2 + (y - 0.45) ** 2)
    arr = np.asarray(img.convert('RGB')).astype(np.float32) / 255
    arr = arr * (1.15 - 0.9 * np.clip(d, 0, 1) ** 1.4)[..., None]
    return arr


def load_font(name, size):
    path = os.path.join(FONTS, name)
    f = ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)
    if 'ReemKufi' in name:
        try:
            f.set_variation_by_axes([700])
        except Exception:
            pass
    return f


def gen_calligraphy(rng, pal, word):
    """A big Arabic word in calligraphic type over a soft gradient."""
    base = gen_gradient(rng, [pal[0], pal[1], pal[2], pal[1]]) * 0.75
    img = to_image(base).convert('RGBA')
    font_name = rng.choice(['ArefRuqaa-Bold.ttf', 'Amiri-Bold.ttf', 'ReemKufi%5Bwght%5D.ttf'])
    layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    probe = load_font(font_name, 200)
    pb = dr.textbbox((0, 0), word, font=probe, direction='rtl', language='ar')
    target = W * (0.62 if len(word) <= 4 else 0.82)
    size = int(200 * target / max(1, pb[2] - pb[0]))
    size = min(size, 620)
    font = load_font(font_name, size)
    box = dr.textbbox((0, 0), word, font=font, direction='rtl', language='ar')
    tw, th = box[2] - box[0], box[3] - box[1]
    pos = ((W - tw) / 2 - box[0], H * 0.42 - th / 2 - box[1])
    col = tuple(int(v * 255) for v in hex2rgb(pal[4]))
    # glow
    glow = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(glow).text(pos, word, font=font, fill=tuple(int(v * 255) for v in hex2rgb(pal[3])) + (200,),
                              direction='rtl', language='ar')
    glow = glow.filter(ImageFilter.GaussianBlur(40))
    dr.text(pos, word, font=font, fill=col + (255,), direction='rtl', language='ar')
    img = Image.alpha_composite(img, glow)
    img = Image.alpha_composite(img, layer)
    # small ornament under the word
    orn = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(orn)
    oy = pos[1] + box[3] + 90
    gold = tuple(int(v * 255) for v in hex2rgb(pal[3])) + (180,)
    od.line([(W * 0.3, oy), (W * 0.45, oy)], fill=gold, width=3)
    od.line([(W * 0.55, oy), (W * 0.7, oy)], fill=gold, width=3)
    od.polygon(star_path(W / 2, oy, 22), fill=gold)
    img = Image.alpha_composite(img, orn)
    arr = np.asarray(img.convert('RGB')).astype(np.float32) / 255
    return grain(arr, rng, 0.015)


def gen_space(rng, pal):
    """Nebula, stars and a lit planet."""
    x, y = grid()
    n1 = gaussian_filter(noise(rng, 2, octaves=5), 6)
    n2 = noise(rng, 6, octaves=3)
    neb = np.clip((n1 - 0.35) * 1.8, 0, 1) ** 1.3
    img = ramp(neb * 0.9, [pal[0], pal[1], pal[2], pal[3]]) * (0.35 + 0.65 * neb[..., None])
    img += (np.clip((n2 - 0.6) * 3, 0, 1) ** 2)[..., None] * hex2rgb(pal[3]) * 0.25
    # stars
    stars = np.zeros((H, W), np.float32)
    count = int(rng.integers(1500, 3000))
    ys, xs = rng.integers(0, H, count), rng.integers(0, W, count)
    stars[ys, xs] = rng.random(count) ** 3 * 3
    stars = gaussian_filter(stars, 1.2) * 6
    img += stars[..., None]
    # planet
    if rng.random() < 0.85:
        px, py = rng.uniform(0.2, 0.8), rng.uniform(0.55, 0.85)
        pr = rng.uniform(0.12, 0.3)
        dx, dy = (x - px) * W / H, y - py
        d = np.sqrt(dx ** 2 + dy ** 2)
        inside = d < pr
        lx, ly = -0.6, -0.7
        z = np.sqrt(np.clip(pr ** 2 - d ** 2, 0, None))
        shade = np.clip((dx * lx + dy * ly + z * 0.5) / pr, 0, 1)
        bands = noise(rng, 2)[..., None]
        pcol = ramp(np.clip(shade * 0.9 + bands[..., 0] * 0.15, 0, 1), [pal[0], pal[1], pal[2], pal[4]])
        img = np.where(inside[..., None], pcol, img)
        rim = np.exp(-((d - pr) / 0.006) ** 2) * (shade > 0.05)
        img += rim[..., None] * hex2rgb(pal[4]) * 0.6
    return grain(img, rng, 0.012)


def gen_abstract(rng, pal):
    """Flowing ribbon bands (stacked sine stripes with shading)."""
    x, y = grid()
    n = noise(rng, 2, octaves=2)
    angle = rng.uniform(-0.6, 0.6)
    u = (x * math.cos(angle) * W / H + y * math.sin(angle)) * rng.uniform(5, 10)
    v = u + np.sin(y * rng.uniform(3, 7) + n * 4) * rng.uniform(0.6, 1.6)
    stripes = (v % 1)
    shade = 0.55 + 0.45 * np.sin(stripes * math.pi)
    band = np.floor(v) % (len(pal) - 1)
    t = (band + stripes * 0.8) / (len(pal) - 1)
    img = ramp(t, pal[1:]) * shade[..., None]
    # soft depth fade at the top
    img *= (0.55 + 0.45 * np.clip(y * 1.6, 0, 1))[..., None]
    return grain(img, rng, 0.015)


def gen_minimal(rng, pal):
    """Flat bauhaus-style composition: sun disc, arch or horizon line."""
    x, y = grid()
    bgc, fgc, acc = hex2rgb(pal[rng.choice([1, 4])]), hex2rgb(pal[2]), hex2rgb(pal[3])
    img = np.zeros((H, W, 3), np.float32) + bgc
    kind = rng.integers(3)
    ax = (x - 0.5) * W / H
    if kind == 0:  # sun over horizon
        d = np.sqrt(ax ** 2 + (y - 0.42) ** 2)
        img = np.where((d < 0.13)[..., None], acc, img)
        img = np.where((y > 0.5)[..., None], fgc, img)
    elif kind == 1:  # arch
        d = np.sqrt(ax ** 2 + (y - 0.5) ** 2)
        arch = ((np.abs(ax) < 0.16) & (y > 0.5) & (y < 0.78)) | ((d < 0.16) & (y <= 0.5))
        img = np.where(arch[..., None], fgc, img)
        d2 = np.sqrt((ax - 0.05) ** 2 + (y - 0.3) ** 2)
        img = np.where((d2 < 0.045)[..., None], acc, img)
    else:  # concentric rings
        d = np.sqrt(ax ** 2 + (y - 0.5) ** 2)
        rings = (np.floor(d / 0.05) % 2 == 0) & (d < 0.3)
        img = np.where(rings[..., None], fgc, img)
        img = np.where((d < 0.05)[..., None], acc, img)
    img = gaussian_filter(img, (1.2, 1.2, 0))
    return grain(img, rng, 0.02)


def gen_dark(rng, pal):
    """Almost-black canvas with a single soft light and fine lines."""
    x, y = grid()
    img = np.zeros((H, W, 3), np.float32) + 0.012
    cx, cy = rng.uniform(0.2, 0.8), rng.uniform(0.25, 0.75)
    d = np.sqrt(((x - cx) * W / H) ** 2 + (y - cy) ** 2)
    glow = np.exp(-(d / rng.uniform(0.12, 0.3)) ** 2)
    img += glow[..., None] * hex2rgb(pal[2]) * 0.8
    img += np.exp(-(d / 0.03) ** 2)[..., None] * hex2rgb(pal[4]) * 0.7
    # thin concentric contour lines
    if rng.random() < 0.6:
        lines = np.abs(np.sin(d * rng.uniform(60, 120))) < 0.03
        img += lines[..., None] * hex2rgb(pal[3]) * 0.18 * np.exp(-d * 2)[..., None]
    else:
        n = noise(rng, 3, octaves=2)
        lines = np.abs(np.sin(n * 40)) < 0.04
        img += lines[..., None] * hex2rgb(pal[3]) * 0.12
    return grain(img, rng, 0.01)


GEN = {
    'gradient': gen_gradient, 'dunes': gen_dunes, 'arabesque': gen_arabesque,
    'space': gen_space, 'abstract': gen_abstract, 'minimal': gen_minimal, 'dark': gen_dark,
}


def main():
    out = sys.argv[1]
    per = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    only = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    os.makedirs(os.path.join(out, 'full'), exist_ok=True)
    os.makedirs(os.path.join(out, 'thumb'), exist_ok=True)
    meta_path = os.path.join(out, 'meta.json')
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else []
    done = {m['id'] for m in meta}
    for ci, (cid, _, _, _) in enumerate(CATEGORIES):
        if only and cid not in only:
            continue
        for i in range(per):
            wid = f'{cid}-{i + 1:03d}'
            if wid in done:
                continue
            rng = np.random.default_rng(1000 * ci + i + 7)
            pool = WARM if cid in ('dunes', 'calligraphy', 'arabesque') else PALETTES
            pname_ar, pname_en, pal = pool[(i * 5 + ci * 3) % len(pool)]
            if cid == 'calligraphy':
                word_ar, word_en = WORDS[i % len(WORDS)]
                arr = gen_calligraphy(rng, pal, word_ar)
                title_ar, title_en = word_ar, word_en
            else:
                arr = GEN[cid](rng, pal)
                title_ar, title_en = pname_ar, pname_en
            img = to_image(arr)
            img.save(os.path.join(out, 'full', wid + '.jpg'), quality=90, optimize=True, progressive=True)
            img.resize((360, 780), Image.LANCZOS).save(
                os.path.join(out, 'thumb', wid + '.jpg'), quality=82, optimize=True)
            meta.append({'id': wid, 'category': cid, 'title_ar': title_ar, 'title_en': title_en})
            json.dump(meta, open(meta_path, 'w'), ensure_ascii=False, indent=1)
            print('ok', wid, flush=True)


if __name__ == '__main__':
    main()
