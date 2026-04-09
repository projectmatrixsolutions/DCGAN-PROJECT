"""
Run once:  .env/Scripts/python build_face_cache.py

Scans CelebDataset, verifies age from filename, detects gender with DeepFace,
estimates skin tone from pixel values, saves to model/face_cache.npz
"""
import os, cv2, numpy as np, re, glob, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from deepface import DeepFace

CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

AGE_RANGES = [(0,0,12), (1,13,30), (2,31,50), (3,51,70), (4,71,120)]
TARGET_PER_BUCKET = 60  # per (age_group, gender) bucket → 5×2 = 10 buckets, 60 each = 600 faces

def get_age(fname):
    m = re.search(r'_(\d{4})-\d{2}-\d{2}_(\d{4})\.jpg$', fname, re.I)
    if not m: return None
    age = int(m.group(2)) - int(m.group(1))
    return age if 0 <= age <= 120 else None

def age_group(age):
    for idx, mn, mx in AGE_RANGES:
        if mn <= age <= mx: return idx
    return None

def crop_face(img, size=128, pad=0.45):
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = CASCADE.detectMultiScale(gray, 1.1, 4, minSize=(50,50))
    if len(faces) == 0:
        h, w = img.shape[:2]; s = min(h,w)
        crop = img[(h-s)//2:(h-s)//2+s, (w-s)//2:(w-s)//2+s]
        return cv2.resize(crop,(size,size)), False
    x,y,w,h = max(faces, key=lambda r: r[2]*r[3])
    p  = int(pad*max(w,h))
    x1,y1 = max(0,x-p), max(0,y-p)
    x2,y2 = min(img.shape[1],x+w+p), min(img.shape[0],y+h+p)
    return cv2.resize(img[y1:y2,x1:x2],(size,size)), True

def skin_tone(img_bgr_128):
    """Return 0=fair, 1=medium, 2=dark based on average skin brightness."""
    ycrcb  = cv2.cvtColor(img_bgr_128, cv2.COLOR_BGR2YCrCb)
    mask   = cv2.inRange(ycrcb, (0,133,77), (255,173,127))
    pixels = img_bgr_128[mask>0]
    if len(pixels) < 100:
        brightness = float(img_bgr_128.mean())
    else:
        brightness = float(pixels.mean())
    if brightness > 160: return 0   # fair
    if brightness > 100: return 1   # medium
    return 2                        # dark

def face_feature(img_128):
    small = cv2.resize(cv2.cvtColor(img_128, cv2.COLOR_BGR2GRAY),(32,32)).astype(np.float32).flatten()
    n = np.linalg.norm(small)
    return small / (n + 1e-7)

# buckets[(age_idx, gender_int)] = list of dicts
# gender_int: 0=female, 1=male
buckets = {(a,g): [] for a in range(5) for g in range(2)}

all_files = glob.glob('CelebDataset/**/*.jpg', recursive=True)
print(f'Total files: {len(all_files)}')

done, skipped = 0, 0
for fpath in all_files:
    age = get_age(os.path.basename(fpath))
    if age is None: skipped+=1; continue
    grp = age_group(age)
    if grp is None: skipped+=1; continue

    img = cv2.imread(fpath)
    if img is None or img.mean() < 20: skipped+=1; continue

    crop, detected = crop_face(img)
    if crop is None or crop.mean() < 25: skipped+=1; continue

    # Check if this bucket still needs faces
    # Try both genders to see which bucket has room
    try:
        result = DeepFace.analyze(crop, actions=['gender'],
                                  enforce_detection=False, silent=True)
        g_raw  = result[0]['dominant_gender'].lower()
        gender = 0 if g_raw in ('woman', 'female') else 1
    except Exception:
        skipped += 1; continue

    key = (grp, gender)
    if len(buckets[key]) >= TARGET_PER_BUCKET:
        skipped += 1; continue

    tone = skin_tone(crop)
    buckets[key].append({
        'face':    crop,
        'feature': face_feature(crop),
        'age_grp': grp,
        'gender':  gender,   # 0=female 1=male
        'tone':    tone,     # 0=fair 1=medium 2=dark
        'age':     age,
    })
    done += 1
    if done % 50 == 0:
        totals = {k: len(v) for k,v in buckets.items() if v}
        print(f'  done={done}  buckets={totals}')

print(f'\nDone: {done}  Skipped: {skipped}')
print('Bucket sizes:')
age_names = ['Child','YoungAdult','MiddleAge','Senior','Elder']
gender_names = ['Female','Male']
for a in range(5):
    for g in range(2):
        n = len(buckets[(a,g)])
        print(f'  {age_names[a]:12s} {gender_names[g]}: {n}')

# Assemble arrays
faces_l, feats_l, ages_l, genders_l, tones_l = [], [], [], [], []
for key, entries in buckets.items():
    for e in entries:
        faces_l.append(e['face'])
        feats_l.append(e['feature'])
        ages_l.append(e['age_grp'])
        genders_l.append(e['gender'])
        tones_l.append(e['tone'])

np.savez_compressed('model/face_cache.npz',
    faces    = np.array(faces_l,   dtype=np.uint8),
    features = np.array(feats_l,   dtype=np.float32),
    labels   = np.array(ages_l,    dtype=np.int32),
    genders  = np.array(genders_l, dtype=np.int32),
    tones    = np.array(tones_l,   dtype=np.int32),
)
print(f'\nSaved model/face_cache.npz — {len(faces_l)} total faces')
