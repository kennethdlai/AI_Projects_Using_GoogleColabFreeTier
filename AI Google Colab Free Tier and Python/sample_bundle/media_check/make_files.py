"""Build the made-up image and video. The wav is recorded separately."""

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
FILES = HERE / "files"
LINE = "SOUTH DOCK OPEN"


def sign() -> Image.Image:
    image = Image.new("RGB", (320, 180), (32, 40, 48))
    draw = ImageDraw.Draw(image)
    draw.rectangle((16, 48, 304, 132), outline=(220, 224, 228), width=4)
    draw.text((48, 78), LINE, fill=(236, 236, 236))
    return image


def main() -> None:
    FILES.mkdir(parents=True, exist_ok=True)
    image = sign()
    image.save(FILES / "dock-sign.png")
    frame = np.asarray(image)
    with imageio.get_writer(FILES / "dock-clip.mp4", fps=2) as writer:
        for _ in range(4):
            writer.append_data(frame)
    print("wrote", FILES / "dock-sign.png")
    print("wrote", FILES / "dock-clip.mp4")


if __name__ == "__main__":
    main()
