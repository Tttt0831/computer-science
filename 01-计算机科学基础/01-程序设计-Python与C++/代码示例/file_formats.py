import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

def validate_image(data):
    if not isinstance(data, dict):
        raise ValueError("expected object")
    width, height = data.get("width"), data.get("height")
    pixels = data.get("pixels")
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("invalid dimensions")
    if not isinstance(pixels, list) or len(pixels) != width * height:
        raise ValueError("invalid pixel count")
    if any(type(value) is not int or not 0 <= value <= 255 for value in pixels):
        raise ValueError("invalid pixel")
    return width, height, pixels

with TemporaryDirectory() as directory:
    root = Path(directory)
    data = {"width": 2, "height": 2, "pixels": [0, 85, 170, 255]}
    config = root / "image.json"
    config.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    restored = json.loads(config.read_text(encoding="utf-8"))
    width, height, pixels = validate_image(restored)
    header = f"P5\n{width} {height}\n255\n".encode("ascii")
    image = root / "image.pgm"
    image.write_bytes(header + bytes(pixels))
    assert image.read_bytes() == b"P5\n2 2\n255\n" + bytes([0, 85, 170, 255])
    payload = struct.pack("<I", 1000)
    (root / "number.bin").write_bytes(payload)
    number, = struct.unpack("<I", (root / "number.bin").read_bytes())
    assert number == 1000
    print(f"image: {width}x{height}, pixels={len(pixels)}")
    print("integer:", number, "bytes:", len(payload))
