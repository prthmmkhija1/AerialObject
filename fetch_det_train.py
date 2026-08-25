"""Fetch the detection train split that was missing from the Drive zips.

Labels (and the handful of images not already present in classification_dataset)
are pulled straight from Drive; the rest of the images are copied from the
classification split, which is the same underlying Roboflow export.
"""
import json
import os
import re
import shutil
import glob
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = 'object_detection_Dataset'
IMG_DIR = os.path.join(ROOT, 'train', 'images')
LBL_DIR = os.path.join(ROOT, 'train', 'labels')
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(LBL_DIR, exist_ok=True)

entries = json.load(open('det_train.json'))

# Images we already have locally, keyed by basename.
local = {os.path.basename(p): p for p in glob.glob('classification_dataset/*/*/*')}

copied = 0
for e in entries:
    if not e['path'].startswith('train/images/'):
        continue
    name = os.path.basename(e['path'])
    dst = os.path.join(IMG_DIR, name)
    if name in local and not os.path.exists(dst):
        shutil.copyfile(local[name], dst)
        copied += 1
print(f'copied {copied} images from classification split')

todo = []
for e in entries:
    dst = os.path.join(ROOT, e['path'])
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        continue
    todo.append((re.search(r'id=([\w-]+)', e['url']).group(1), dst))
print(f'{len(todo)} files to download')


def fetch(job):
    fid, dst = job
    url = 'https://drive.google.com/uc?export=download&id=' + fid
    for _ in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            head = data[:2000].lower()
            if head.startswith(b'<!doctype html') or b'quota' in head:
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, 'wb') as f:
                f.write(data)
            return True
        except Exception:
            continue
    return False


done = 0
with ThreadPoolExecutor(max_workers=8) as ex:
    for i, ok in enumerate(ex.map(fetch, todo), 1):
        done += ok
        if i % 200 == 0:
            print(f'  {i}/{len(todo)} processed, {done} ok', flush=True)

print(f'downloaded {done}/{len(todo)}')
print('images:', len(os.listdir(IMG_DIR)), 'labels:', len(os.listdir(LBL_DIR)))
