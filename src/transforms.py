"""Training augmentations on numpy arrays.

Inputs:
    image   (H, W, 3) uint8
    mask    (H, W) uint8, values {0, 1, 2, 3, 255}
    extras  optional dict of extra per-pixel arrays that follow the geometry:
            "tissue": (H, W) uint8, 1 = real tissue, 0 = padding (nearest, fill 0)
            "soft":   (H, W, C) uint8 teacher probabilities (linear, fill 0)

Geometric transforms move every array together. Masks use nearest-neighbour
interpolation and fill new areas with 255; images fill with white, as the
course padding does. Colour transforms touch the image only.
"""
import cv2
import numpy as np

IGNORE_INDEX = 255  # same as src.data.IGNORE_INDEX (kept local to avoid an import cycle)

# Ruifrok & Johnston stain vectors (same matrix as skimage.color.rgb_from_hed).
RGB_FROM_HED = np.array([[0.65, 0.70, 0.29],
                         [0.07, 0.99, 0.11],
                         [0.27, 0.57, 0.78]], dtype=np.float32)
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED).astype(np.float32)


def _d4(arrays, rng):
    flip_h, flip_v, k = rng.random() < 0.5, rng.random() < 0.5, rng.integers(4)
    out = []
    for a in arrays:
        if flip_h:
            a = a[:, ::-1]
        if flip_v:
            a = a[::-1]
        out.append(np.rot90(a, k))
    return out


def _affine(image, mask, extras, rng, scale=(0.8, 1.25), max_angle=180.0):
    h, w = mask.shape
    s = rng.uniform(*scale)
    angle = rng.uniform(-max_angle, max_angle)
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, s)
    image = cv2.warpAffine(np.ascontiguousarray(image), m, (w, h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    mask = cv2.warpAffine(np.ascontiguousarray(mask), m, (w, h), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE_INDEX)
    new_extras = {}
    for key, a in extras.items():
        a = np.ascontiguousarray(a)
        if key == "soft":
            # cv2 handles at most 4 channels per call; NUM_CLASSES is 4.
            a = cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        else:
            a = cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        new_extras[key] = a
    return image, mask, new_extras


def hed_jitter(image, rng, sigma=0.05, beta_sigma=None):
    """Tellez et al. 2019 'HED-light': scale and shift each stain channel.

    Scale ~ U(1 - sigma, 1 + sigma), shift ~ U(-beta_sigma, beta_sigma) in OD
    units; beta_sigma defaults to sigma.
    """
    beta_sigma = sigma if beta_sigma is None else beta_sigma
    rgb = image.astype(np.float32) / 255.0
    od = -np.log(np.clip(rgb, 1e-6, 1.0))
    hed = od @ HED_FROM_RGB
    alpha = rng.uniform(1 - sigma, 1 + sigma, size=3).astype(np.float32)
    beta = rng.uniform(-beta_sigma, beta_sigma, size=3).astype(np.float32)
    hed = hed * alpha + beta
    rgb = np.exp(-(hed @ RGB_FROM_HED))
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def color_jitter(image, rng, hue=0.04, sat=0.2, bright=0.2, contrast=0.2, gamma=(0.8, 1.2)):
    hsv = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-hue, hue) * 180.0) % 180.0
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(1 - sat, 1 + sat), 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    mean = img.mean()
    img = (img - mean) * rng.uniform(1 - contrast, 1 + contrast) + mean
    img = img * rng.uniform(1 - bright, 1 + bright)
    img = np.clip(img, 0, 1) ** rng.uniform(*gamma)
    return (img * 255.0).astype(np.uint8)


def blur_jpeg(image, rng):
    if rng.random() < 0.3:
        image = cv2.GaussianBlur(image, (0, 0), sigmaX=rng.uniform(0.1, 1.0))
    if rng.random() < 0.3:
        ok, buf = cv2.imencode(".jpg", image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 96))])
        if ok:
            image = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return image


class Augmenter:
    def __init__(self, aug_cfg):
        self.cfg = aug_cfg or {}

    def __call__(self, image, mask, extras=None, rng=None):
        rng = rng or np.random.default_rng()
        extras = dict(extras or {})
        c = self.cfg
        if c.get("geo"):
            image, mask, extras = _affine(image, mask, extras, rng)
        if c.get("d4"):
            keys = list(extras)
            arrays = _d4([image, mask] + [extras[k] for k in keys], rng)
            image, mask = arrays[0], arrays[1]
            extras = dict(zip(keys, arrays[2:]))
        image = np.ascontiguousarray(image)
        if c.get("hed"):
            image = hed_jitter(image, rng, c.get("hed_sigma", 0.05), c.get("hed_beta_sigma"))
        if c.get("color"):
            image = color_jitter(image, rng)
        if c.get("blur"):
            image = np.ascontiguousarray(blur_jpeg(image, rng))
        return image, np.ascontiguousarray(mask), {k: np.ascontiguousarray(v) for k, v in extras.items()}
