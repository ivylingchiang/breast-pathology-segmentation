import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = {0: (222, 222, 222), 1: (207, 35, 88), 2: (38, 113, 223), 3: (20, 151, 80), 255: (23, 30, 43)}


def colorize(mask):
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for label, color in COLORS.items():
        rgb[mask == label] = color
    return Image.fromarray(rgb)


def save_comparison(image, truth, prediction, path, caption):
    width, height = image.size
    scale = min(640 / width, 640 / height, 1)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    canvas = Image.new("RGB", (size[0] * 3 + 40, size[1] + 100), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    draw.text((10, 8), caption, font=font, fill="black")
    for i, (title, view) in enumerate([("Image", image), ("Ground truth", colorize(truth)), ("Prediction", colorize(prediction))]):
        x = 10 + i * (size[0] + 10)
        draw.text((x, 34), title, font=font, fill="black")
        canvas.paste(view.resize(size, Image.Resampling.NEAREST if i else Image.Resampling.LANCZOS), (x, 60))
    draw.text((10, size[1] + 70), "Gray: other | Red: invasive | Blue: in situ | Green: normal glands | Dark: ignore", font=font, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
