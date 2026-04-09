"""
Fast face-cache rebuilder — no DeepFace required.
Run once:  .env/Scripts/python rebuild_cache_fast.py

Uses the existing CelebDataset folder structure (00–04) as age groups.
Gender is estimated from a simple pixel-based heuristic (fallback).
Skin tone is estimated from pixel brightness (same as original).
"""
import os, cv2, numpy as np, re, glob, warnings
warnings.filterwarnings('ignore')

CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Folder name → age group index
FOLDER_TO_AGE = {'00': 0, '01': 1, '02': 2, '03': 3, '04': 4}

TARGET_PER_FOLDER = 150   # up to 150 faces per age-group folder

def get_age_from_filename(fname):
    """Parse birth-year and photo-year from filenames like 10049200_1891-09-16_1958.jpg"""
    m = re.search(r'_(\d{4})-\d{2}-\d{2}_(\d{4})\.jpg$', fname, re.I)
    if not m:
        return None
    birth = int(m.group(1))
    photo = int(m.group(2))
    age   = photo - birth
    return age if 0 <= age <= 120 else None


def crop_face(img, size=128, pad=0.45):
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = CASCADE.detectMultiScale(gray, 1.1, 4, minSize=(40, 40))
    if len(faces) == 0:
        h, w = img.shape[:2]
        s    = min(h, w)
        return cv2.resize(img[(h-s)//2:(h-s)//2+s, (w-s)//2:(w-s)//2+s], (size, size))
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    p  = int(pad * max(w, h))
    x1 = max(0, x - p);           y1 = max(0, y - p)
    x2 = min(img.shape[1], x+w+p); y2 = min(img.shape[0], y+h+p)
    return cv2.resize(img[y1:y2, x1:x2], (size, size))


def skin_tone(img_bgr_128):
    """0=fair, 1=medium, 2=dark (brightness-based)."""
    ycrcb  = cv2.cvtColor(img_bgr_128, cv2.COLOR_BGR2YCrCb)
    mask   = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    pixels = img_bgr_128[mask > 0]
    bright = float(pixels.mean()) if len(pixels) >= 100 else float(img_bgr_128.mean())
    if bright > 160: return 0
    if bright > 100: return 1
    return 2


def estimate_gender(img_128):
    """
    Very rough gender estimate from hair-length heuristic.
    Returns 0=female, 1=male.  Not reliable — just a placeholder
    so the cache has some gender diversity.
    """
    h, w = img_128.shape[:2]
    # Compare brightness of top-left vs top-right shoulder area
    # (longer hair tends to cover shoulders → brighter sides)
    top_strip  = img_128[:h//4, :, :]
    brightness = float(np.mean(top_strip))
    sides      = float(np.mean(img_128[:h//3, :w//5, :])) + \
                 float(np.mean(img_128[:h//3, 4*w//5:, :]))
    center     = float(np.mean(img_128[:h//3, w//4:3*w//4, :]))
    # Heuristic: if sides are brighter than center → likely longer hair → female
    return 0 if sides > center * 1.05 else 1


def face_feature(img_128):
    small = cv2.resize(cv2.cvtColor(img_128, cv2.COLOR_BGR2GRAY),
                       (32, 32)).astype(np.float32).flatten()
    n = np.linalg.norm(small)
    return small / (n + 1e-7)


faces_l, feats_l, ages_l, genders_l, tones_l = [], [], [], [], []

for folder_name, age_idx in FOLDER_TO_AGE.items():
    folder_path = os.path.join('CelebDataset', folder_name)
    if not os.path.isdir(folder_path):
        print(f'[SKIP] {folder_path} not found')
        continue

    files   = glob.glob(os.path.join(folder_path, '*.jpg'))
    kept    = 0
    skipped = 0

    for fpath in files:
        if kept >= TARGET_PER_FOLDER:
            break

        img = cv2.imread(fpath)
        if img is None or img.mean() < 20:
            skipped += 1
            continue

        crop = crop_face(img)
        if crop is None or crop.mean() < 25:
            skipped += 1
            continue

        tone   = skin_tone(crop)
        gender = estimate_gender(crop)
        feat   = face_feature(crop)

        faces_l.append(crop)
        feats_l.append(feat)
        ages_l.append(age_idx)
        genders_l.append(gender)
        tones_l.append(tone)
        kept += 1

    print(f'  Folder {folder_name} (group {age_idx}): kept={kept}  skipped={skipped}')

total = len(faces_l)
print(f'\nTotal faces collected: {total}')

if total == 0:
    print('ERROR: No faces collected. Check CelebDataset path and image filenames.')
else:
    np.savez_compressed(
        'model/face_cache.npz',
        faces    = np.array(faces_l,   dtype=np.uint8),
        features = np.array(feats_l,   dtype=np.float32),
        labels   = np.array(ages_l,    dtype=np.int32),
        genders  = np.array(genders_l, dtype=np.int32),
        tones    = np.array(tones_l,   dtype=np.int32),
    )
    print(f'Saved model/face_cache.npz  ({total} faces)')
    # Breakdown
    ages_arr    = np.array(ages_l)
    genders_arr = np.array(genders_l)
    age_names   = ['Child', 'YoungAdult', 'MiddleAge', 'Senior', 'Elder']
    for a in range(5):
        n = int((ages_arr == a).sum())
        print(f'  {age_names[a]:12s}: {n}')
