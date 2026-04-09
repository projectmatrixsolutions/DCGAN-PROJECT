"""
build_clip_index.py — One-time offline script to build the CLIP CelebDataset index.

Run BEFORE starting the Django server:
    python build_clip_index.py

Output: model/celeb_clip_index.npz
  embeddings  : (N, 512) float32 — L2-normalised CLIP image embeddings
  labels      : (N,)     int32   — age group 0-4
  face_pixels : (N, 128, 128, 3) uint8 BGR — cropped face images

Run this script once.  The server loads the .npz with np.load() (instant).
This script must NOT be run while the Django server is running (TF1/Keras
would compete for memory).
"""
import os, sys, glob, time
import numpy as np
import cv2
from PIL import Image as PILImage

# ── Configuration ──────────────────────────────────────────────────────────────
CELEB_ROOT  = 'CelebDataset'          # folders 00, 01, 02, 03, 04
OUT_PATH    = 'model/celeb_clip_index.npz'
MAX_PER_AGE = 200                     # images per age group (200 × 5 = 1 000 total)
BATCH_SIZE  = 16                      # CLIP encode batch size
CLIP_MODEL  = 'clip-ViT-B-32'

# Haar cascade for face cropping (same as views.py)
_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def crop_face(img_bgr, out_size=128, padding=0.45):
    """Detect, pad and return a square face crop.  Falls back to centre-crop."""
    gray  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = _CASCADE.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        p  = int(padding * max(w, h))
        x1 = max(0, x - p);            y1 = max(0, y - p)
        x2 = min(img_bgr.shape[1], x + w + p)
        y2 = min(img_bgr.shape[0], y + h + p)
        crop = img_bgr[y1:y2, x1:x2]
    else:
        h, w = img_bgr.shape[:2]; s = min(h, w)
        crop = img_bgr[(h - s)//2:(h - s)//2 + s, (w - s)//2:(w - s)//2 + s]
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LANCZOS4)


def main():
    print(f'[build_clip_index] Loading CLIP model: {CLIP_MODEL}')
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(CLIP_MODEL)
    print('[build_clip_index] CLIP ready')

    all_embs   = []
    all_labels = []
    all_pixels = []

    for age_idx in range(5):
        folder = os.path.join(CELEB_ROOT, f'0{age_idx}')
        if not os.path.isdir(folder):
            print(f'  [age {age_idx}] Folder not found: {folder} — skipping')
            continue

        jpgs = sorted(glob.glob(os.path.join(folder, '*.jpg')))[:MAX_PER_AGE]
        print(f'  [age {age_idx}] {len(jpgs)} images from {folder}')

        pil_batch  = []
        bgr_batch  = []
        for path in jpgs:
            img = cv2.imread(path)
            if img is None:
                continue
            face_bgr = crop_face(img, out_size=128)
            face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            pil_batch.append(PILImage.fromarray(face_rgb))
            bgr_batch.append(face_bgr)

        # Encode in batches
        embs = model.encode(pil_batch, batch_size=BATCH_SIZE,
                            show_progress_bar=True, convert_to_numpy=True)
        # L2-normalise
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
        embs  = (embs / norms).astype(np.float32)

        all_embs.append(embs)
        all_labels.append(np.full(len(embs), age_idx, dtype=np.int32))
        all_pixels.append(np.stack(bgr_batch[:len(embs)], axis=0))

        print(f'  [age {age_idx}] Encoded {len(embs)} faces')

    if not all_embs:
        print('[build_clip_index] ERROR: no images found in CelebDataset/')
        sys.exit(1)

    embeddings  = np.concatenate(all_embs,   axis=0)
    labels      = np.concatenate(all_labels, axis=0)
    face_pixels = np.concatenate(all_pixels, axis=0)

    os.makedirs('model', exist_ok=True)
    np.savez_compressed(OUT_PATH,
                        embeddings=embeddings,
                        labels=labels,
                        face_pixels=face_pixels)
    size_mb = os.path.getsize(OUT_PATH) / 1024 / 1024
    print(f'\n[build_clip_index] Saved {OUT_PATH}')
    print(f'  Total faces : {len(embeddings)}')
    print(f'  Embeddings  : {embeddings.shape}  {embeddings.dtype}')
    print(f'  Labels      : {labels.shape}  (age 0-4)')
    print(f'  Face pixels : {face_pixels.shape}  {face_pixels.dtype}')
    print(f'  File size   : {size_mb:.1f} MB')
    print('\nDone. Restart the Django server to load the index.')


if __name__ == '__main__':
    t0 = time.time()
    main()
    print(f'[build_clip_index] Total time: {time.time() - t0:.1f}s')
