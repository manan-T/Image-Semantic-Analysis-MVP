from pathlib import Path

from PIL import Image, ImageDraw

out = Path("samples")
out.mkdir(parents=True, exist_ok=True)

# medical.png — grayscale with a bright “lesion”
im = Image.new("L", (512, 512), 30)
d = ImageDraw.Draw(im)
d.ellipse((200, 200, 320, 320), fill=220)
im.save(out / "medical.png")

# satellite.png — green field with gray “buildings” and white “road”
im = Image.new("RGB", (512, 512), (20, 80, 20))
d = ImageDraw.Draw(im)
d.rectangle((60, 60, 150, 140), fill=(180, 180, 180))
d.rectangle((230, 90, 330, 180), fill=(180, 180, 180))
d.line((0, 260, 512, 260), fill=(240, 240, 240), width=10)
im.save(out / "satellite.png")

# industrial.png — dark background with a few bright “defects”
im = Image.new("L", (384, 384), 10)
d = ImageDraw.Draw(im)
for xy in [(120, 130), (220, 200), (300, 90)]:
    d.ellipse((xy[0] - 8, xy[1] - 8, xy[0] + 8, xy[1] + 8), fill=230)
im.convert("RGB").save(out / "industrial.png")

print("Created:", *(str(p) for p in sorted(out.glob("*.png"))), sep="\n- ")
