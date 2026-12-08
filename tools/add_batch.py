"""Add a new batch of original OADY wallpapers to this repo.

Usage (from the repo root):  python3 tools/add_batch.py [PER_CATEGORY]

- Generates PER_CATEGORY (default 2) new wallpapers for every category,
  continuing the numbering, with fresh random seeds.
- Puts them at the top of catalog.json, marks them "new" (and clears the
  old "new" marks), and features a few of them in "Wall of the Day".
- Writes /tmp/oady_batch_sheet.jpg so the batch can be looked at before
  committing.
"""
import json
import os
import random
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = 'https://mahmoudelsharkawi.github.io/oady-walls'


def main():
    per = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    gen.ensure_fonts()
    cat_path = os.path.join(ROOT, 'catalog.json')
    catalog = json.load(open(cat_path, encoding='utf-8'))
    walls = catalog['wallpapers']
    seed_base = int(time.time())
    new = []
    for ci, (cid, _, _, _) in enumerate(gen.CATEGORIES):
        nums = [int(w['id'].split('-')[1]) for w in walls if w['category'] == cid]
        start = max(nums, default=0)
        for k in range(per):
            n = start + k + 1
            wid = f'{cid}-{n:03d}'
            rng = np.random.default_rng(seed_base + ci * 1000 + k)
            pool = gen.WARM if cid in ('dunes', 'calligraphy', 'arabesque') else gen.PALETTES
            p_ar, p_en, pal = pool[int(rng.integers(len(pool)))]
            if cid == 'calligraphy':
                used = {w['title_ar'] for w in walls if w['category'] == cid}
                fresh = [w for w in gen.WORDS if w[0] not in used] or gen.WORDS
                w_ar, w_en = fresh[int(rng.integers(len(fresh)))]
                arr = gen.gen_calligraphy(rng, pal, w_ar)
                t_ar, t_en = w_ar, w_en
            else:
                arr = gen.GEN[cid](rng, pal)
                t_ar, t_en = p_ar, p_en
            img = gen.to_image(arr)
            img.save(os.path.join(ROOT, 'full', wid + '.jpg'), quality=90, optimize=True, progressive=True)
            img.resize((360, 780), Image.LANCZOS).save(
                os.path.join(ROOT, 'thumb', wid + '.jpg'), quality=82, optimize=True)
            new.append({
                'id': wid, 'category': cid, 'title_ar': t_ar, 'title_en': t_en,
                'thumb': f'{BASE}/thumb/{wid}.jpg', 'full': f'{BASE}/full/{wid}.jpg',
                'new': True, 'featured': False,
            })
            print('made', wid, flush=True)
    for w in walls:
        w['new'] = False
        w['featured'] = False
    random.shuffle(new)
    for w in new[:6]:
        w['featured'] = True
    catalog['wallpapers'] = new + walls
    catalog['updated'] = time.strftime('%Y-%m-%d')
    json.dump(catalog, open(cat_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    sheet = Image.new('RGB', (180 * len(new), 390))
    for i, w in enumerate(new):
        sheet.paste(Image.open(os.path.join(ROOT, 'thumb', w['id'] + '.jpg')).resize((180, 390)), (i * 180, 0))
    sheet.save('/tmp/oady_batch_sheet.jpg', quality=80)
    print(f'added {len(new)} wallpapers; total {len(catalog["wallpapers"])}')


if __name__ == '__main__':
    main()
