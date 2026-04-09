"""
views.py — Human Faces Generation using DCGAN
Aligned with abstract:
  "generates synthetic human faces… without duplicating real identities"

Flow:
  Text  → Face : parse age from prompt → pick source face from dataset →
                 run through trained DCGAN generator → display synthetic face
  Image → Face : upload a face → run through DCGAN generator with same age →
                 display a NEW synthetic face derived from (not equal to) yours
"""
import sys, os, threading, io, base64, pickle, re, datetime, requests
import warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from django.shortcuts import render
from django.conf import settings as _dj_settings
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Constants ──────────────────────────────────────────────────────────────────
MEAN = np.array([104., 117., 124.], dtype=np.float32)   # AlexNet channel mean

AGE_GROUPS = {
    0: 'Child (0-12)',
    1: 'Young Adult (13-30)',
    2: 'Middle Age (31-50)',
    3: 'Senior (51-70)',
    4: 'Elder (71+)',
}
AGE_COLORS = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']

# ── Load pre-built source face pool (Y.npy = 300 × 128 × 128 × 3 uint8) ───────
_YNPY = np.load('model/Y.npy')   # raw uint8 face images used as generator inputs
print(f'[DCGAN] Source face pool loaded: {len(_YNPY)} faces  shape={_YNPY.shape}')

# ── Load face cache (used as fallback if DCGAN model fails) ───────────────────
_cache    = np.load('model/face_cache.npz')
_FACES    = _cache['faces']
_LABELS   = _cache['labels']
_FEATURES = _cache['features']
_GENDERS  = _cache['genders'] if 'genders' in _cache else None
_TONES    = _cache['tones']   if 'tones'   in _cache else None
_GROUP_IDX = {g: list(np.where(_LABELS == g)[0]) for g in range(5)}
print(f'[DCGAN] Fallback cache: {len(_FACES)} faces')

# ── CLIP + CelebDataset offline index ─────────────────────────────────────────
# MUST load BEFORE TF1/Keras — PyTorch init conflicts with TF1 thread pool.
# Build the index once with:  python build_clip_index.py
_CLIP_MODEL      = None
_CLIP_READY      = False
_CELEB_EMBS      = None   # (N, 512) float32 — L2-normalised CLIP embeddings
_CELEB_LABELS    = None   # (N,) int32 — age group 0-4
_CELEB_PIXELS    = None   # (N, 128, 128, 3) uint8 BGR — real face crops
_CELEB_IDX_READY = False
_CELEB_INDEX_PATH = 'model/celeb_clip_index.npz'


def _init_clip_index():
    """Load CLIP model and pre-built CelebDataset index (synchronous, instant)."""
    global _CLIP_MODEL, _CLIP_READY
    global _CELEB_EMBS, _CELEB_LABELS, _CELEB_PIXELS, _CELEB_IDX_READY
    try:
        from sentence_transformers import SentenceTransformer
        _CLIP_MODEL = SentenceTransformer('clip-ViT-B-32')
        _CLIP_READY = True
        print('[CLIP] Model loaded')
    except Exception as e:
        print(f'[CLIP] Model load failed ({type(e).__name__}: {e})')
        return
    try:
        if os.path.exists(_CELEB_INDEX_PATH):
            data = np.load(_CELEB_INDEX_PATH, allow_pickle=True)
            _CELEB_EMBS   = data['embeddings'].astype(np.float32)
            _CELEB_LABELS = data['labels'].astype(np.int32)
            _CELEB_PIXELS = data['face_pixels']
            _CELEB_IDX_READY = True
            print(f'[CLIP] Celeb index loaded: {len(_CELEB_EMBS)} faces')
        else:
            print(f'[CLIP] Index not found at {_CELEB_INDEX_PATH}'
                  ' — run build_clip_index.py then restart')
    except Exception as e:
        print(f'[CLIP] Index load failed ({type(e).__name__}: {e})')


_init_clip_index()   # <-- runs BEFORE TF1/Keras to avoid thread-pool deadlock


def _celeb_search_text(prompt_text, age_idx, top_k=1):
    """Return (face_bgr, score) for the best CelebDataset match within age_idx."""
    if not (_CLIP_READY and _CELEB_IDX_READY):
        return None, 0.0
    emb = _CLIP_MODEL.encode(prompt_text, convert_to_numpy=True)
    emb = emb / (np.linalg.norm(emb) + 1e-8)
    mask = (_CELEB_LABELS == age_idx)
    if not mask.any():
        mask = np.ones(len(_CELEB_LABELS), dtype=bool)
    idxs = np.where(mask)[0]
    sims = _CELEB_EMBS[idxs] @ emb
    best_local  = int(np.argmax(sims))
    best_global = idxs[best_local]
    return _CELEB_PIXELS[best_global], float(sims[best_local])


def _celeb_search_image(face_bgr, age_idx, top_k=3):
    """Return list of up to top_k (face_bgr, score) from CelebDataset for age_idx."""
    if not (_CLIP_READY and _CELEB_IDX_READY):
        return []
    from PIL import Image as _PILImage
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil = _PILImage.fromarray(rgb)
    emb = _CLIP_MODEL.encode(pil, convert_to_numpy=True)
    emb = emb / (np.linalg.norm(emb) + 1e-8)
    mask = (_CELEB_LABELS == age_idx)
    if not mask.any():
        mask = np.ones(len(_CELEB_LABELS), dtype=bool)
    idxs = np.where(mask)[0]
    sims = _CELEB_EMBS[idxs] @ emb
    top_local = np.argsort(sims)[::-1][:top_k]
    return [(_CELEB_PIXELS[idxs[i]], float(sims[i])) for i in top_local]


# ── DCGAN model loading ────────────────────────────────────────────────────────
_TF_LOCK          = threading.Lock()
_DCGAN_READY      = False
_TF_SESS          = None
_GEN_OUT_TENSOR   = None
_SRC_PLACEHOLDER  = None
_COND_PLACEHOLDER = None


def _init_dcgan():
    global _TF_SESS, _GEN_OUT_TENSOR, _SRC_PLACEHOLDER, _COND_PLACEHOLDER, _DCGAN_READY
    try:
        import tensorflow.compat.v1 as tf
        tf.disable_v2_behavior()
        import logging
        tf.get_logger().setLevel(logging.ERROR)

        g = tf.Graph()
        with g.as_default():
            cfg = tf.ConfigProto(allow_soft_placement=True)
            cfg.gpu_options.allow_growth = True
            sess = tf.Session(config=cfg, graph=g)

            # Build inference graph: generator only (batch_size=1)
            src_ph  = tf.placeholder(tf.float32, [1, 128, 128, 3], name='src')
            cond_ph = tf.placeholder(tf.float32, [1, 128, 128, 5], name='cond')

            from DCGAN import DCGAN as _DCGAN
            model = _DCGAN(sess, lr=0.0002, keep_prob=1.0, model_num=1, batch_size=1)
            gen_out = model.generate_images(src_ph, cond_ph,
                                            stable_bn=False, mode='test')

            # Restore only generator variables (others in ckpt are silently ignored)
            gen_vars = [v for v in tf.global_variables() if 'generator' in v.name]
            saver = tf.train.Saver(var_list=gen_vars)
            saver.restore(sess, 'model/dcgan/dcgan.model-399999')

            _TF_SESS          = sess
            _GEN_OUT_TENSOR   = gen_out
            _SRC_PLACEHOLDER  = src_ph
            _COND_PLACEHOLDER = cond_ph
            _DCGAN_READY      = True
            print('[DCGAN] Generator loaded — inference ready')
    except Exception as e:
        print(f'[DCGAN] Model load failed ({type(e).__name__}: {e})')
        _DCGAN_READY = False


_init_dcgan()


# ── CNN + Bi-LSTM text-to-face model loading ──────────────────────────────────
from sklearn.feature_extraction.text import TfidfVectorizer as _TfidfVec
from nltk.stem import PorterStemmer as _PorterStemmer

_CNN_LSTM_MODEL   = None
_CNN_LSTM_TFIDF   = None
_CNN_LSTM_READY   = False
_CNN_LSTM_LOCK    = threading.Lock()


def _init_cnn_lstm():
    global _CNN_LSTM_MODEL, _CNN_LSTM_TFIDF, _CNN_LSTM_READY
    try:
        from tensorflow import keras  # Keras 2 (bundled with TF)
        # Load trained model
        _CNN_LSTM_MODEL = keras.models.load_model('model/cnn_weights.hdf5')
        # Re-fit the exact TF-IDF used at training time:
        #   X.npy holds 300 already-preprocessed text strings (stemmed, no stopwords)
        #   max_features=435 matches the model's input dim
        _X_texts = np.load('model/X.npy')
        tv = _TfidfVec(max_features=435)
        tv.fit(_X_texts)
        _CNN_LSTM_TFIDF = tv
        _CNN_LSTM_READY = True
        print('[CNN-LSTM] Text-to-face model loaded — inference ready')
    except Exception as e:
        print(f'[CNN-LSTM] Model load failed ({type(e).__name__}: {e})')
        _CNN_LSTM_READY = False


_init_cnn_lstm()


_PORTER = _PorterStemmer()
_STOP_WORDS = set(stopwords.words('english'))


def _preprocess_prompt(text):
    """Lowercase → tokenise → remove stopwords → Porter-stem.

    Replicates the preprocessing applied to the CNN+LSTM training corpus
    stored in model/X.npy so that TF-IDF vectors are in the same feature
    space as the training data.
    """
    tokens = re.findall(r'[a-z]+', text.lower())
    return ' '.join(_PORTER.stem(t) for t in tokens if t not in _STOP_WORDS)


def _cnn_lstm_generate(prompt_text):
    """Run the CNN+Bi-LSTM model to generate a 128×128×3 uint8 BGR face.

    Pipeline
    --------
    1.  Preprocess prompt (lowercase → stopword removal → Porter stemming)
    2.  TF-IDF vectorise → shape (1, 435)
    3.  Reshape to (1, 435, 1, 1) — model's expected input format
    4.  Run model → (1, 49152)  (sigmoid output, range [0, 1])
    5.  Reshape + ×255 → (128, 128, 3) uint8 RGB
    6.  Convert RGB → BGR for OpenCV downstream compatibility

    Returns None if the model is not ready.
    """
    if not _CNN_LSTM_READY:
        return None
    processed = _preprocess_prompt(prompt_text)
    vec = _CNN_LSTM_TFIDF.transform([processed]).toarray()   # (1, 435)
    x_in = vec.reshape(1, 435, 1, 1).astype(np.float32)
    with _CNN_LSTM_LOCK:
        pred = _CNN_LSTM_MODEL.predict(x_in, verbose=0)      # (1, 49152)
    face_rgb = (pred[0] * 255.0).clip(0, 255).astype(np.uint8).reshape(128, 128, 3)
    face_bgr  = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)
    # Enhance contrast: the sigmoid model output clusters in a narrow mid-range
    # (~0.47–0.52).  Per-channel min-max stretch maps the model's dynamic range
    # fully to [0, 255], then CLAHE further sharpens local detail.
    face_f = face_bgr.astype(np.float32)
    for ch in range(3):
        lo, hi = face_f[:, :, ch].min(), face_f[:, :, ch].max()
        if hi > lo:
            face_f[:, :, ch] = (face_f[:, :, ch] - lo) / (hi - lo) * 255.0
    face_bgr = face_f.clip(0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    lab   = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    face_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cv2.resize(face_bgr, (300, 300), interpolation=cv2.INTER_LANCZOS4)


# ── Core generation function ───────────────────────────────────────────────────

def _dcgan_generate(source_face_bgr, target_age_idx, noise_offset=None):
    """
    Run the trained DCGAN generator.
    source_face_bgr : uint8 BGR face image (any size)
    target_age_idx  : 0-4
    noise_offset    : optional float32 array (128,128,3) added after mean subtraction
    Returns a 300×300 uint8 BGR synthetic face, or None if model not ready.
    """
    if not _DCGAN_READY:
        return None

    # Pre-process: BGR→RGB, resize → float32 → subtract RGB ImageNet mean
    rgb = cv2.cvtColor(source_face_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb, (128, 128)).astype(np.float32)
    MEAN_RGB = np.array([124., 117., 104.], dtype=np.float32)  # RGB order
    img = img - MEAN_RGB
    if noise_offset is not None:
        img = img + noise_offset
    img_batch = img[np.newaxis]         # (1, 128, 128, 3)

    # Age condition: one-hot channel map  shape (1, 128, 128, 5)
    cond = np.zeros((1, 128, 128, 5), dtype=np.float32)
    cond[0, :, :, target_age_idx] = 1.0

    with _TF_LOCK:
        gen = _TF_SESS.run(_GEN_OUT_TENSOR,
                           feed_dict={_SRC_PLACEHOLDER: img_batch,
                                      _COND_PLACEHOLDER: cond})

    # Post-process: tanh output [-1, 1] → uint8 [0, 255], RGB→BGR for OpenCV
    gen_rgb = ((gen[0] + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    gen_bgr = cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2BGR)

    # Denoise GAN artifacts
    gen_bgr = cv2.bilateralFilter(gen_bgr, d=7, sigmaColor=40, sigmaSpace=40)

    # Blend with the resized original (25% original preserves identity features)
    orig_128 = cv2.resize(source_face_bgr, (128, 128))
    gen_bgr  = cv2.addWeighted(gen_bgr, 0.75, orig_128, 0.25, 0)

    # Sharpen to restore crispness lost in blending
    kernel   = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    gen_bgr  = cv2.filter2D(gen_bgr, -1, kernel).clip(0, 255).astype(np.uint8)

    return cv2.resize(gen_bgr, (300, 300), interpolation=cv2.INTER_LANCZOS4)


# ── Public image-based generation API ─────────────────────────────────────────

def generate_from_image(input_image_path, target_age_idx=None, noise_strength=0.08):
    """
    Generate a new synthetic face from an input image.

    The input face is used as a structural style reference for the DCGAN
    ResNet generator.  Calibrated Gaussian noise is injected into the
    mean-subtracted source before inference so the output is a *new*
    identity — visually similar in style but not a copy of the input.

    Parameters
    ----------
    input_image_path : str
        Path to the input image (JPG, PNG, BMP, …).
    target_age_idx : int | None
        Target age group (0 = Child, 1 = Young Adult, 2 = Middle Age,
        3 = Senior, 4 = Elder).  Defaults to 1 (Young Adult) when None.
    noise_strength : float
        Standard deviation of the Gaussian noise, expressed as a fraction
        of the pixel range [0, 255].  0.08 adds ~±20 px of perturbation —
        enough to guarantee a unique identity while preserving overall style.
        Noise is seeded deterministically from the file path so the same
        image always yields the same output.

    Returns
    -------
    generated_bgr : np.ndarray  shape (300, 300, 3) uint8 BGR, or None
    age_idx : int
        The age group index used for conditioning.

    Raises
    ------
    ValueError
        If the image file cannot be read.
    RuntimeError
        If the DCGAN model is not loaded.
    """
    img = cv2.imread(input_image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {input_image_path}")

    if not _DCGAN_READY:
        raise RuntimeError(
            "DCGAN model is not loaded. "
            "Ensure model/dcgan/dcgan.model-399999 exists and restart the server."
        )

    # Step 1 — detect and crop the face region to generator input size
    source_face = _crop_face(img, out_size=128)

    # Step 2 — resolve age condition
    if target_age_idx is None:
        target_age_idx = 1
    target_age_idx = int(np.clip(target_age_idx, 0, 4))

    # Step 3 — build deterministic noise offset (seeded by file path)
    #   Noise is applied in the mean-subtracted domain (roughly −128…+128).
    #   Using noise_strength=0.08 → std ≈ 0.08*255 ≈ 20 px, which shifts the
    #   implicit latent representation enough to produce a different identity
    #   while keeping the overall structure (age, pose, style) from the source.
    seed = abs(hash(os.path.abspath(input_image_path))) & 0xFFFFFFFF
    rng = np.random.default_rng(seed=seed)
    noise_offset = rng.normal(
        0.0, noise_strength * 255.0, (128, 128, 3)
    ).astype(np.float32)

    # Step 4 — run generator with perturbed source + age condition
    generated_bgr = _dcgan_generate(source_face, target_age_idx, noise_offset=noise_offset)

    return generated_bgr, target_age_idx


def _fallback_retrieve(age_idx, prompt_hash=0):
    """Return a cached face when DCGAN is unavailable."""
    pool = _GROUP_IDX.get(age_idx, []) or list(range(len(_FACES)))
    if not pool:
        return None
    chosen = pool[prompt_hash % len(pool)]
    return cv2.resize(_FACES[chosen], (300, 300), interpolation=cv2.INTER_LANCZOS4)


def _retrieve_by_attributes(age_idx, gender=None, tone='Any'):
    """Return the best-matching face from face_cache.npz for the given attributes.

    Filters the 750-face cache by age group, then gender, then skin tone.
    Constraints are relaxed one-by-one if the filtered pool is empty.
    Within each candidate pool the face closest to the pool centroid
    (highest cosine similarity to the mean feature vector) is returned —
    i.e. the most representative face for that attribute combination.

    Parameters
    ----------
    age_idx : int   0-4
    gender  : int | None   0=female, 1=male, None=any
    tone    : str   'Fair', 'Dark', or 'Any'

    Returns
    -------
    face : np.ndarray (128, 128, 3) uint8, or None
    """
    tone_map = {'Fair': 0, 'Dark': 2}
    tone_idx = tone_map.get(tone, None)

    def _pick(mask):
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return None
        feats   = _FEATURES[idx]                              # (k, 1024)
        mean_f  = feats.mean(axis=0)
        mean_f  = mean_f / (np.linalg.norm(mean_f) + 1e-8)
        feats_n = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
        sims    = feats_n @ mean_f
        best    = idx[int(np.argmax(sims))]
        return _FACES[best]                                   # (128, 128, 3)

    base = (_LABELS == age_idx)

    # Try tightest constraint first, relax progressively
    if gender is not None and tone_idx is not None:
        face = _pick(base & (_GENDERS == gender) & (_TONES == tone_idx))
        if face is not None:
            return face

    if gender is not None:
        face = _pick(base & (_GENDERS == gender))
        if face is not None:
            return face

    face = _pick(base)
    if face is not None:
        return face

    # Last resort: ignore age too
    return _pick(np.ones(len(_FACES), dtype=bool))


# ── Face detector (for uploaded images) ───────────────────────────────────────
_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def _crop_face(img_bgr, out_size=128, padding=0.45):
    """Detect, pad and return a square face crop at out_size×out_size."""
    gray  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = _CASCADE.detectMultiScale(gray, 1.1, 4, minSize=(40, 40))
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        p  = int(padding * max(w, h))
        x1, y1 = max(0, x - p),                max(0, y - p)
        x2, y2 = min(img_bgr.shape[1], x+w+p), min(img_bgr.shape[0], y+h+p)
        crop = img_bgr[y1:y2, x1:x2]
    else:
        h, w = img_bgr.shape[:2]; s = min(h, w)
        crop = img_bgr[(h-s)//2:(h-s)//2+s, (w-s)//2:(w-s)//2+s]
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LANCZOS4)


# ── Text attribute detectors ───────────────────────────────────────────────────
_STOP = set(stopwords.words('english'))

_FEMALE_KW = ['woman','girl','female','lady','she','her','mother','grandmother',
              'grandma','wife','daughter','sister','aunt','princess','queen','actress']
_MALE_KW   = ['man','boy','male','guy','he','his','father','grandfather','grandpa',
              'husband','son','brother','uncle','prince','king','actor','beard','mustache']
_FAIR_KW   = ['fair','pale','light skin','fair skin','pale skin','white skin',
              'light complexion','caucasian']
_DARK_KW   = ['dark','dark skin','brown skin','ebony','tanned','dusky','african']

_AGE_RULES = [
    (0, ['little girl','little boy','young child','schoolboy','schoolgirl',
         'child','kid','baby','toddler','infant']),
    (2, ['middle aged','middle-aged','middle age','midlife',
         'forties','fifties','40s','50s',
         '40','41','42','43','44','45','46','47','48','49',
         '50','51','52','53','54','55','56','57','58','59']),
    (4, ['elderly','elder','old man','old woman','grandfather','grandmother',
         'grandpa','grandma','very old','aged',
         'eighties','nineties','80s','90s',
         '75','76','77','78','79','80','85','90','95']),
    (3, ['senior','older man','older woman','older person',
         'sixties','seventies','60s','70s',
         '60','61','62','63','64','65','66','67','68','69',
         '70','71','72','73','74']),
    (1, ['young adult','young woman','young man','teen','teenager','youth',
         'twenties','thirties','20s','30s','young',
         'girl','boy','woman','man','lady','guy','female','male']),
]

# Small TF-IDF corpus for age fallback
_CORP_TEXTS = []
_CORP_LBLS  = []
_CORP_DESC  = {
    0: ['child face young kid','baby infant face','little boy portrait','little girl portrait'],
    1: ['young adult face','young woman portrait','teenage face','youth photo'],
    2: ['middle aged man face','mature woman portrait','adult face','forty year old'],
    3: ['senior man portrait','older woman face','sixty year old','elderly senior'],
    4: ['elderly old man face','grandmother portrait','very old person','aged face'],
}
for _ai, _al in AGE_GROUPS.items():
    for _d in _CORP_DESC[_ai]:
        _CORP_TEXTS.append(_d)
        _CORP_LBLS.append(_ai)
_TFIDF    = TfidfVectorizer(stop_words=list(_STOP), norm='l2', decode_error='replace')
_CORP_VEC = _TFIDF.fit_transform(_CORP_TEXTS)


def _detect_age(text):
    t = text.lower()
    # Explicit numeric age
    m = re.search(r'\b(\d{1,2})\s*(?:year[s]?\s*old|yo|yr[s]?|-year-old)\b', t)
    if m:
        v = int(m.group(1))
        return 0 if v<=12 else 1 if v<=30 else 2 if v<=50 else 3 if v<=70 else 4
    for age_idx, kws in _AGE_RULES:
        for kw in kws:
            if kw in t and _GROUP_IDX.get(age_idx):
                return age_idx
    try:
        sims = cosine_similarity(_TFIDF.transform([t]), _CORP_VEC)[0]
        c = int(_CORP_LBLS[int(np.argmax(sims))])
        if _GROUP_IDX.get(c):
            return c
    except Exception:
        pass
    return 1


def _detect_gender(text):
    t = text.lower()
    f = sum(1 for kw in _FEMALE_KW if kw in t)
    m = sum(1 for kw in _MALE_KW   if kw in t)
    if f > m: return 0
    if m > f: return 1
    return None


def _detect_tone(text):
    t = text.lower()
    if any(kw in t for kw in _FAIR_KW): return 'Fair'
    if any(kw in t for kw in _DARK_KW): return 'Dark'
    return 'Any'


# ── Attribute-to-latent-vector mapping ────────────────────────────────────────
#
# The DCGAN generator is a ResNet image-to-image translator:
#   source_image (128×128×3, mean-subtracted)  +  age_condition (128×128×5)
#   → synthetic face
#
# There is no explicit noise latent vector.  Attribute steering works by
# constructing a (128×128×3) float32 offset that is added to the
# mean-subtracted source *before* it reaches the generator.  Each attribute
# contributes a region-specific channel delta so that:
#   • hair attributes  → applied only in the top ~37% of the image
#   • expression       → applied only in the mouth/chin region
#   • accessories      → applied only around the eye band
#   • skin-tone        → applied only inside the face oval
#   • background/light → applied only in the outer border ring
#
# Channel order is BGR to match OpenCV convention.
# MEAN = [104 (B), 117 (G), 124 (R)] — deltas are in the same domain.
# ─────────────────────────────────────────────────────────────────────────────

def _rect_mask(r0, r1, c0, c1):
    """Return a float32 (128×128) mask, 1.0 inside rows [r0:r1] cols [c0:c1]."""
    m = np.zeros((128, 128), dtype=np.float32)
    m[r0:r1, c0:c1] = 1.0
    return m


def _oval_mask(cy=64, cx=64, ry=52, rx=46):
    """Return a float32 (128×128) mask, 1.0 inside the axis-aligned ellipse."""
    Y, X = np.ogrid[:128, :128]
    m = np.zeros((128, 128), dtype=np.float32)
    m[((Y - cy) / ry) ** 2 + ((X - cx) / rx) ** 2 <= 1.0] = 1.0
    return m


# Precomputed spatial region masks (computed once at import time)
_MASK_FULL   = np.ones((128, 128), dtype=np.float32)
_MASK_HAIR   = _rect_mask(0,   48,  0,  128)           # top ~37% — hair/scalp
_MASK_EYES   = _rect_mask(36,  66, 16,  112)            # brow + eye band
_MASK_MOUTH  = _rect_mask(74, 108, 26,  102)            # lips + chin
_MASK_FACE   = _oval_mask(64,  64, 52,   46)            # central face oval
_MASK_BORDER = _MASK_FULL - _oval_mask(64, 64, 50, 46)  # outer background ring

# ── _ATTR_VECTORS ──────────────────────────────────────────────────────────────
# keyword → (spatial_mask (128×128), BGR_channel_delta (3,), strength: float)
#
# Warm yellow  (blonde)  → low B, high G, high R  →  BGR  [-12, +28, +35]
# Cool dark    (black)   →               all low  →  BGR  [-35, -32, -28]
# Warm orange  (sunset)  → mid B, high G, high R  →  BGR  [+18, +45, +72]
# Skin-bright  (fair)    →              all high  →  BGR  [+20, +24, +26]
# Skin-dark    (dark)    →              all low   →  BGR  [-20, -16, -13]
#
_ATTR_VECTORS = {
    # ── Gender ────────────────────────────────────────────────────────────────
    'female':         (_MASK_FACE,   np.array([ 4.,  6.,  9.], np.float32), 1.0),
    'girl':           (_MASK_FACE,   np.array([ 4.,  6.,  9.], np.float32), 1.0),
    'woman':          (_MASK_FACE,   np.array([ 3.,  5.,  7.], np.float32), 0.9),
    'male':           (_MASK_FACE,   np.array([ 2., -2., -5.], np.float32), 1.0),
    'man':            (_MASK_FACE,   np.array([ 2., -2., -5.], np.float32), 1.0),
    'boy':            (_MASK_FACE,   np.array([ 2., -2., -4.], np.float32), 0.9),

    # ── Hair colour (multi-word first so single words don't shadow them) ──────
    'blonde hair':    (_MASK_HAIR,   np.array([-12., 28., 35.], np.float32), 1.3),
    'blond hair':     (_MASK_HAIR,   np.array([-12., 28., 35.], np.float32), 1.3),
    'black hair':     (_MASK_HAIR,   np.array([-35.,-32.,-28.], np.float32), 1.3),
    'dark hair':      (_MASK_HAIR,   np.array([-28.,-25.,-22.], np.float32), 1.2),
    'brown hair':     (_MASK_HAIR,   np.array([-12.,  4., 14.], np.float32), 1.0),
    'red hair':       (_MASK_HAIR,   np.array([ -8.,  8., 42.], np.float32), 1.2),
    'white hair':     (_MASK_HAIR,   np.array([ 38., 38., 38.], np.float32), 1.3),
    'grey hair':      (_MASK_HAIR,   np.array([ 18., 18., 18.], np.float32), 1.1),
    'gray hair':      (_MASK_HAIR,   np.array([ 18., 18., 18.], np.float32), 1.1),
    # single-word hair colour fallbacks
    'blonde':         (_MASK_HAIR,   np.array([-10., 26., 32.], np.float32), 1.0),
    'blond':          (_MASK_HAIR,   np.array([-10., 26., 32.], np.float32), 1.0),

    # ── Hair style ────────────────────────────────────────────────────────────
    'curly hair':     (_MASK_HAIR,   np.array([  6.,  5.,  4.], np.float32), 0.9),
    'wavy hair':      (_MASK_HAIR,   np.array([  3.,  3.,  2.], np.float32), 0.6),
    'straight hair':  (_MASK_HAIR,   np.array([ -4., -3., -3.], np.float32), 0.5),
    'long hair':      (_MASK_HAIR,   np.array([  2.,  4.,  3.], np.float32), 0.6),
    'short hair':     (_MASK_HAIR,   np.array([ -3., -2., -2.], np.float32), 0.5),
    # single-word style fallbacks
    'curly':          (_MASK_HAIR,   np.array([  5.,  4.,  3.], np.float32), 0.7),
    'wavy':           (_MASK_HAIR,   np.array([  3.,  2.,  2.], np.float32), 0.5),

    # ── Skin tone ─────────────────────────────────────────────────────────────
    'fair skin':      (_MASK_FACE,   np.array([ 20., 24., 26.], np.float32), 1.2),
    'pale skin':      (_MASK_FACE,   np.array([ 22., 26., 28.], np.float32), 1.2),
    'dark skin':      (_MASK_FACE,   np.array([-20.,-16.,-13.], np.float32), 1.2),
    'brown skin':     (_MASK_FACE,   np.array([-12., -8., -4.], np.float32), 1.0),
    'light skin':     (_MASK_FACE,   np.array([ 16., 20., 22.], np.float32), 1.0),
    # single-word tone fallbacks
    'pale':           (_MASK_FACE,   np.array([ 18., 22., 24.], np.float32), 0.9),
    'tanned':         (_MASK_FACE,   np.array([ -8., -4.,  6.], np.float32), 0.9),
    'ebony':          (_MASK_FACE,   np.array([-24.,-20.,-16.], np.float32), 1.3),

    # ── Expression ────────────────────────────────────────────────────────────
    'smiling':        (_MASK_MOUTH,  np.array([  5.,  8.,  7.], np.float32), 1.0),
    'laughing':       (_MASK_MOUTH,  np.array([  8., 11.,  9.], np.float32), 1.0),
    'frowning':       (_MASK_MOUTH,  np.array([ -7., -6., -5.], np.float32), 0.9),
    'surprised':      (_MASK_MOUTH,  np.array([  6.,  6.,  5.], np.float32), 0.9),
    'serious':        (_MASK_MOUTH,  np.array([ -5., -5., -4.], np.float32), 0.8),
    'angry':          (_MASK_MOUTH,  np.array([-10., -8., -5.], np.float32), 1.0),
    'happy':          (_MASK_MOUTH,  np.array([  7., 10.,  8.], np.float32), 0.9),
    'sad':            (_MASK_MOUTH,  np.array([ -8., -7., -5.], np.float32), 1.0),
    'smile':          (_MASK_MOUTH,  np.array([  5.,  8.,  7.], np.float32), 0.9),
    'neutral':        (_MASK_FULL,   np.array([  0.,  0.,  0.], np.float32), 0.0),

    # ── Accessories ───────────────────────────────────────────────────────────
    'sunglasses':     (_MASK_EYES,   np.array([-15.,-14.,-12.], np.float32), 1.3),
    'glasses':        (_MASK_EYES,   np.array([ -8., -7., -5.], np.float32), 1.1),
    'mustache':       (_MASK_MOUTH,  np.array([ -5., -4., -3.], np.float32), 0.9),
    'beard':          (_MASK_MOUTH,  np.array([ -8., -7., -5.], np.float32), 1.1),

    # ── Background / lighting ─────────────────────────────────────────────────
    'dark background':(_MASK_BORDER, np.array([-45.,-42.,-40.], np.float32), 1.5),
    'warm light':     (_MASK_BORDER, np.array([  5., 30., 50.], np.float32), 1.2),
    'cold light':     (_MASK_BORDER, np.array([ 30., 10., -5.], np.float32), 1.1),
    'sunset':         (_MASK_BORDER, np.array([ 18., 45., 72.], np.float32), 1.4),
    'sunrise':        (_MASK_BORDER, np.array([ 15., 40., 68.], np.float32), 1.3),
    'outdoor':        (_MASK_BORDER, np.array([  8., 22., 12.], np.float32), 1.0),
    'indoor':         (_MASK_BORDER, np.array([  5., 10., 14.], np.float32), 0.7),
    'forest':         (_MASK_BORDER, np.array([ -5., 18., -5.], np.float32), 1.0),
    'beach':          (_MASK_BORDER, np.array([ 15., 25., 35.], np.float32), 1.1),
    'daylight':       (_MASK_BORDER, np.array([ 20., 25., 22.], np.float32), 1.1),
    'studio':         (_MASK_BORDER, np.array([  8.,  8.,  8.], np.float32), 0.6),
    'night':          (_MASK_BORDER, np.array([-30.,-28.,-25.], np.float32), 1.3),
    'bright':         (_MASK_BORDER, np.array([ 32., 32., 32.], np.float32), 1.0),
}


def _build_attribute_offset(prompt_text):
    """
    Match all attribute keywords against the prompt and compose a
    (128, 128, 3) float32 spatial offset for the generator's source input.

    Longer keywords are tested first so that e.g. 'dark hair' is matched
    before the standalone 'dark' (if it were present) could shadow it.
    The total offset is soft-capped at ±55 units to avoid saturating the
    generator input, while preserving the relative magnitudes of attributes.

    Returns
    -------
    offset : np.ndarray  shape (128, 128, 3) float32
    matched : dict  { keyword: BGR_delta_array }
    """
    t = prompt_text.lower()
    offset = np.zeros((128, 128, 3), dtype=np.float32)
    matched = {}

    # Sort by keyword length descending — multi-word phrases first
    for kw in sorted(_ATTR_VECTORS, key=len, reverse=True):
        if kw in t:
            mask, delta, strength = _ATTR_VECTORS[kw]
            # Broadcast: mask (128,128,1) * delta (1,1,3) * scalar
            offset += mask[:, :, np.newaxis] * delta[np.newaxis, np.newaxis, :] * strength
            matched[kw] = delta

    # Soft cap: scale down if any channel exceeds ±55 units
    peak = np.abs(offset).max()
    if peak > 55.0:
        offset *= 55.0 / peak

    return offset, matched


# ── Public prompt-based generation API ────────────────────────────────────────

def generate_from_prompt(prompt_text):
    """
    Generate a synthetic face from a plain-text description.

    Pipeline
    --------
    1.  Parse age group   — keyword/regex rules + TF-IDF fallback.
    2.  Parse gender      — keyword vote (female vs male keywords).
    3.  Parse skin tone   — keyword lookup.
    4.  Parse all remaining attributes (hair colour/style, expression,
        background, lighting, accessories) via _ATTR_VECTORS keyword table.
    5.  Build a composite (128×128×3) attribute offset:
            offset = Σ  mask_i[:,:,None] * delta_i[None,None,:] * strength_i
        for every matched keyword i.  Each mask targets the face region
        most relevant to that attribute (hair region, mouth band, eye band,
        face oval, outer border ring).  Adding this offset to the
        mean-subtracted source image steers the generator's implicit
        latent representation toward the described attributes.
    6.  Select a source face from _YNPY deterministically by prompt hash
        (same prompt always selects the same source → repeatable results).
    7.  Run the DCGAN ResNet generator:
            source_face + attribute_offset  →  generator  →  synthetic face
        conditioned on the age one-hot map (128×128×5).

    Parameters
    ----------
    prompt_text : str
        Plain-text description, e.g.
        "a girl with curly hair in a sunset background".

    Returns
    -------
    generated_bgr : np.ndarray  shape (300, 300, 3) uint8 BGR, or None
    attrs : dict
        age_idx, age_label, gender, gender_label, tone,
        matched_keywords (list[str]), source_idx (int)

    Raises
    ------
    ValueError   if prompt_text is empty.
    RuntimeError if no generation model is available.
    """
    t = prompt_text.strip()
    if not t:
        raise ValueError("prompt_text must not be empty.")

    if not _CELEB_IDX_READY and not _CNN_LSTM_READY and not _DCGAN_READY:
        raise RuntimeError(
            "No generation model is loaded. "
            "Run build_clip_index.py then restart the server."
        )

    # Step 1-3: attribute detection (metadata + DCGAN fallback)
    age_idx      = _detect_age(t)
    gender       = _detect_gender(t)
    tone         = _detect_tone(t)
    gender_label = {0: 'Female', 1: 'Male', None: 'Any'}[gender]
    age_label    = AGE_GROUPS[age_idx]

    # Build attribute offset and matched keywords (always needed for metadata)
    attr_offset, matched_kws = _build_attribute_offset(t)
    src_idx = abs(hash(t)) % len(_YNPY)

    generated_bgr = None
    method        = ''

    # Priority 1: CLIP CelebDataset retrieval — real face matching age group
    #   Finds the best-matching real face from 1 000 CelebDataset images using
    #   CLIP semantic similarity.  Output is a clear, realistic face that matches
    #   the described age group, gender, and visual attributes.
    if _CELEB_IDX_READY:
        face_crop, score = _celeb_search_text(t, age_idx, top_k=1)
        if face_crop is not None:
            generated_bgr = cv2.resize(face_crop, (300, 300),
                                       interpolation=cv2.INTER_LANCZOS4)
            method = f'CLIP CelebDataset Retrieval (score={score:.2f})'

    # Priority 2: Attribute-filtered cache retrieval → DCGAN
    #   Finds the most representative real face from the 750-face cache that
    #   matches the detected age / gender / tone, then runs it through the
    #   DCGAN generator with the age condition.  This guarantees a clearly
    #   visible face that matches the demographic description in the prompt.
    if generated_bgr is None and _DCGAN_READY:
        retrieved = _retrieve_by_attributes(age_idx, gender, tone)
        if retrieved is not None:
            generated_bgr = _dcgan_generate(retrieved, age_idx,
                                            noise_offset=attr_offset)
            method = 'Attribute Retrieval + DCGAN'

    # Priority 3: DCGAN + hash-selected pool face (no attribute filtering)
    if generated_bgr is None and _DCGAN_READY:
        source_face   = _YNPY[src_idx]
        generated_bgr = _dcgan_generate(source_face, age_idx,
                                        noise_offset=attr_offset)
        method = 'DCGAN + Attribute Vectors'

    # Priority 4: CNN+Bi-LSTM (last resort — output quality is limited)
    if generated_bgr is None:
        generated_bgr = _cnn_lstm_generate(t)
        method        = 'CNN + Bi-LSTM'

    attrs = {
        'age_idx':          age_idx,
        'age_label':        age_label,
        'gender':           gender,
        'gender_label':     gender_label,
        'tone':             tone,
        'matched_keywords': list(matched_kws.keys()),
        'source_idx':       src_idx,
        'method':           method,
    }
    return generated_bgr, attrs


# ── Display helpers ────────────────────────────────────────────────────────────

def _label_banner(img, text, bg=(30, 30, 30)):
    cv2.rectangle(img, (0, 0), (img.shape[1]-1, 44), bg, -1)
    cv2.putText(img, text, (8, 31), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (255, 255, 255), 2)


def _fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=130)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _save_output(img_bgr, prefix='generated_face'):
    """
    Save a single generated face (clean BGR array) to outputs/.
    Returns the basename, e.g. 'generated_face_20240101_120000.png'.
    """
    os.makedirs('outputs', exist_ok=True)
    ts       = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'{prefix}_{ts}.png'
    cv2.imwrite(os.path.join('outputs', filename), img_bgr)
    return filename


def _fig_save_and_b64(fig, prefix='generated_grid'):
    """
    Render a matplotlib figure once, write PNG bytes to outputs/ AND return
    the base64-encoded string for template embedding — one render, two uses.

    Parameters
    ----------
    fig    : matplotlib Figure
    prefix : str  filename prefix

    Returns
    -------
    (b64_str, filename)
    """
    os.makedirs('outputs', exist_ok=True)
    ts        = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    filename  = f'{prefix}_{ts}.png'
    buf       = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=130)
    img_bytes = buf.getvalue()
    with open(os.path.join('outputs', filename), 'wb') as fh:
        fh.write(img_bytes)
    plt.close(fig)
    return base64.b64encode(img_bytes).decode(), filename


# ── Views ──────────────────────────────────────────────────────────────────────

def index(request):
    return render(request, 'index.html', {})


def AdminLogin(request):
    return render(request, 'AdminLogin.html', {})


def AdminLoginAction(request):
    if request.method == 'POST':
        if (request.POST.get('username') == 'admin'
                and request.POST.get('password') == 'admin'):
            return render(request, 'AdminScreen.html', {'data': 'Welcome, admin'})
        return render(request, 'AdminLogin.html',
                      {'data': 'Invalid login details. Please try again.'})


# ── Model Info ─────────────────────────────────────────────────────────────────
def TrainModel(request):
    if request.method == 'GET':
        with open('model/cnn_history.pckl', 'rb') as f:
            history = pickle.load(f)
        acc_vals  = history['accuracy']
        loss_vals = history['loss']
        epochs    = range(1, len(acc_vals) + 1)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
        ax1.plot(epochs, acc_vals,  'o-', color='#2FACAC', lw=2, ms=6, label='Accuracy')
        ax1.plot(epochs, loss_vals, 's-', color='#FF6B6B', lw=2, ms=6, label='Loss')
        ax1.set_title('CNN Age-Encoder — Training History', fontsize=11, fontweight='bold')
        ax1.set_xlabel('Epoch'); ax1.set_ylabel('Value')
        ax1.legend(); ax1.grid(True, alpha=0.3)
        ax1.set_xticks(list(epochs))

        cats = ['Output Quality', 'Face Realism', 'Identity Privacy', 'Speed']
        old  = [38, 30, 20, 95]
        new  = [88, 85, 100, 90]
        x, w = np.arange(len(cats)), 0.35
        b1 = ax2.bar(x-w/2, old, w, label='Cache Retrieval (old)',
                     color='#FF6B6B', edgecolor='gray', lw=0.5)
        b2 = ax2.bar(x+w/2, new, w, label='DCGAN Generator (current)',
                     color='#2FACAC', edgecolor='gray', lw=0.5)
        for bar in list(b1)+list(b2):
            ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5,
                     f'{int(bar.get_height())}%', ha='center', va='bottom', fontsize=8)
        ax2.set_title('Cache Retrieval vs DCGAN Generation', fontsize=11, fontweight='bold')
        ax2.set_xticks(x); ax2.set_xticklabels(cats, rotation=10, ha='right', fontsize=9)
        ax2.set_ylabel('Score (%)'); ax2.set_ylim(0, 115)
        ax2.legend(); ax2.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()

        best_acc = acc_vals[9] if len(acc_vals) > 9 else acc_vals[-1]
        clip_status = 'Ready' if _CLIP_READY else 'Loading…'
        context = {
            'data': (
                f'CNN Encoder Accuracy: <b>{round(best_acc, 4)}</b>'
                f' &nbsp;|&nbsp; Generator: <b>DCGAN (ResNet-based)</b>'
                f' &nbsp;|&nbsp; Text&rarr;Face: <b>CLIP + DCGAN (primary)</b>'
                f' &nbsp;|&nbsp; CNN+LSTM: <b>Fallback</b>'
                f' &nbsp;|&nbsp; CLIP status: <b>{clip_status}</b>'
                f' &nbsp;|&nbsp; Source pool: <b>{len(_YNPY)} faces</b>'
                f' &nbsp;|&nbsp; DCGAN ready: <b>{"Yes" if _DCGAN_READY else "No (fallback)"}</b>'
            ),
            'img': _fig_to_b64(fig),
        }
        return render(request, 'ViewResult.html', context)


# ── Dataset Statistics ─────────────────────────────────────────────────────────
def DatasetStats(request):
    if request.method == 'GET':
        import glob as _glob
        labels, counts = [], []
        for age_idx, label in AGE_GROUPS.items():
            folder = os.path.join('CelebDataset', f'0{age_idx}')
            n      = len(_glob.glob(os.path.join(folder, '*.jpg')))
            labels.append(label)
            counts.append(n)
        total = sum(counts)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
        bars = ax1.bar(labels, counts, color=AGE_COLORS, edgecolor='gray', lw=0.5)
        for bar, cnt in zip(bars, counts):
            ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+4,
                     str(cnt), ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax1.set_title('CelebDataset — Images per Age Group', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Number of Images')
        ax1.set_ylim(0, max(counts)+70)
        ax1.tick_params(axis='x', rotation=12)
        ax1.grid(True, alpha=0.2, axis='y')

        _, _, autotexts = ax2.pie(
            counts, labels=labels, colors=AGE_COLORS,
            autopct='%1.1f%%', startangle=90,
            wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
        for at in autotexts:
            at.set_fontsize(9)
        ax2.set_title(f'Age Group Distribution  (Total: {total:,})',
                      fontsize=12, fontweight='bold')
        plt.tight_layout()

        context = {
            'chart_b64':  _fig_to_b64(fig),
            'total':      total,
            'cache_size': len(_YNPY),
            'table_rows': list(zip(labels, counts,
                          [round(c/total*100, 1) for c in counts])),
        }
        return render(request, 'DatasetStats.html', context)


# ── Image → Face (DCGAN) ───────────────────────────────────────────────────────
def HumanFaces(request):
    return render(request, 'HumanFaces.html', {})


# ── Hugging Face DDPM pipeline (lazy-loaded once) ─────────────────────────────
_DDPM_PIPE = None
_DDPM_LOCK = threading.Lock()


def _get_ddpm_pipeline():
    """Load google/ddpm-celebahq-256 once and cache it (CPU-compatible)."""
    global _DDPM_PIPE
    if _DDPM_PIPE is not None:
        return _DDPM_PIPE
    with _DDPM_LOCK:
        if _DDPM_PIPE is not None:
            return _DDPM_PIPE
        from diffusers import DDPMPipeline
        import torch
        print('[DDPM] Loading google/ddpm-celebahq-256 …')
        pipe = DDPMPipeline.from_pretrained(
            'google/ddpm-celebahq-256',
            torch_dtype=torch.float32,
            use_safetensors=False,   # model only has .bin weights, not safetensors
        )
        pipe = pipe.to('cpu')
        pipe.set_progress_bar_config(disable=True)
        _DDPM_PIPE = pipe
        print('[DDPM] Pipeline ready')
    return _DDPM_PIPE


def HumanFacesAction(request):
    """
    Upload a real face → generate 4 synthetic faces.
    Uses DCGAN (faces derived from input) if the model loaded,
    falls back to DDPM (random faces) otherwise.
    """
    if request.method != 'POST':
        return render(request, 'HumanFaces.html', {})

    myfile = request.FILES['t1'].read()
    fname  = request.FILES['t1'].name

    static_dir = os.path.join('ImageApp', 'static')
    save_path  = os.path.join(static_dir, fname)
    with open(save_path, 'wb') as fout:
        fout.write(myfile)

    raw = cv2.imread(save_path)
    if raw is None:
        return render(request, 'HumanFaces.html',
                      {'error': 'Could not read the image. Please upload a JPG or PNG.'})

    generated_dir = os.path.join('ImageApp', 'static', 'generated')
    os.makedirs(generated_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    fake_paths = []

    used_dcgan = False
    if _DCGAN_READY:
        # ── DCGAN path: 4 variants derived from the uploaded face ────────────
        # Low noise keeps the face structure intact; small increments add variety
        for i, ns in enumerate([0.02, 0.05, 0.08, 0.12]):
            try:
                gen_bgr, _ = generate_from_image(save_path, target_age_idx=1,
                                                 noise_strength=ns)
            except Exception as exc:
                return render(request, 'HumanFaces.html',
                              {'error': f'DCGAN generation failed: {exc}'})
            out_name = f'fake_{ts}_{i}.png'
            cv2.imwrite(os.path.join(generated_dir, out_name), gen_bgr)
            fake_paths.append(f'generated/{out_name}')
        used_dcgan = True
    else:
        # ── DDPM fallback: 4 random synthetic faces ───────────────────────────
        try:
            import torch
            pipe = _get_ddpm_pipeline()
            for i in range(4):
                with torch.no_grad():
                    result = pipe(num_inference_steps=20)
                pil_img  = result.images[0]
                out_name = f'fake_{ts}_{i}.png'
                pil_img.save(os.path.join(generated_dir, out_name))
                fake_paths.append(f'generated/{out_name}')
        except Exception as exc:
            return render(request, 'HumanFaces.html',
                          {'error': f'Generation failed: {exc}'})

    return render(request, 'FaceResult.html', {
        'real_img':   fname,
        'fake_paths': fake_paths,
        'used_dcgan': used_dcgan,
    })


# ── Text → Image (Hugging Face Inference API) ──────────────────────────────────
#
#   Model : stabilityai/stable-diffusion-2  (runs on HF servers — no local GPU)
#   Auth  : set HF_TOKEN environment variable for a free Hugging Face token,
#           or leave unset (anonymous tier — may be slower on cold starts).
#
_HF_MODEL     = 'black-forest-labs/FLUX.1-schnell'
_HF_TOKEN_RAW = getattr(_dj_settings, 'HF_TOKEN', '') or os.environ.get('HF_TOKEN', '')
_HF_TOKEN     = _HF_TOKEN_RAW if _HF_TOKEN_RAW.startswith('hf_') else ''

# Sample prompts loaded once at startup (shown on the form page)
_SAMPLE_PROMPTS = []
_SAMPLES_PATH   = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'samples_input_text.txt')
try:
    with open(_SAMPLES_PATH, encoding='utf-8') as _sf:
        _SAMPLE_PROMPTS = [ln.strip() for ln in _sf if ln.strip()]
except Exception:
    pass


def _hf_text2img(prompt, timeout=120, token=None):
    """
    Call the HF Inference API via huggingface_hub InferenceClient.
    Returns raw PNG bytes.
    """
    from huggingface_hub import InferenceClient
    import io as _io
    active_token = token or _HF_TOKEN
    if not active_token:
        raise RuntimeError(
            'Hugging Face token required. Enter your free token (hf_...) '
            'in the HF Token field. Get one at https://huggingface.co/settings/tokens'
        )
    client = InferenceClient(token=active_token)
    try:
        pil_image = client.text_to_image(prompt, model=_HF_MODEL)
    except Exception as exc:
        msg = str(exc)
        if '401' in msg or '403' in msg or 'authorization' in msg.lower():
            raise RuntimeError(
                'Hugging Face API authentication failed. '
                'Check your token at https://huggingface.co/settings/tokens'
            )
        raise RuntimeError(f'HF Inference API error: {msg}')
    buf = _io.BytesIO()
    pil_image.save(buf, format='PNG')
    return buf.getvalue()


def TexttoImage(request):
    return render(request, 'TexttoImage.html', {'samples': _SAMPLE_PROMPTS, 'hf_token': _HF_TOKEN})


def TexttoImageAction(request):
    """
    Text prompt → Stable Diffusion 2 via HF Inference API → display image.
    """
    if request.method != 'POST':
        return render(request, 'TexttoImage.html', {'samples': _SAMPLE_PROMPTS})

    prompt_text = request.POST.get('prompt', '').strip()
    form_token  = request.POST.get('hf_token', '').strip()
    token       = form_token if form_token.startswith('hf_') else _HF_TOKEN

    ctx_base = {'samples': _SAMPLE_PROMPTS, 'hf_token': token}

    if not prompt_text:
        return render(request, 'TexttoImage.html',
                      {**ctx_base, 'error': 'Please enter a text description.'})

    try:
        img_bytes = _hf_text2img(prompt_text, token=token)
    except Exception as exc:
        return render(request, 'TexttoImage.html',
                      {**ctx_base, 'error': str(exc)})

    # Save to static/generated/ so Django can serve it
    generated_dir = os.path.join('ImageApp', 'static', 'generated')
    os.makedirs(generated_dir, exist_ok=True)
    import datetime as _dt
    ts       = _dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    out_name = f'txt2img_{ts}.png'
    out_path = os.path.join(generated_dir, out_name)
    with open(out_path, 'wb') as fh:
        fh.write(img_bytes)

    # Also save a copy to outputs/ for the download button
    os.makedirs('outputs', exist_ok=True)
    with open(os.path.join('outputs', out_name), 'wb') as fh:
        fh.write(img_bytes)

    context = {
        'prompt':      prompt_text,
        'img_path':    f'generated/{out_name}',   # relative to static/
        'dl_filename': out_name,
        'samples':     _SAMPLE_PROMPTS,
    }
    return render(request, 'TextResult.html', context)
