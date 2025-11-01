import sys

import cv2
import matplotlib.pyplot as plt

if len(sys.argv) != 3:
    print("Usage: python scripts/show_mask.py <image_path> <mask_path>")
    sys.exit(1)

image_path, mask_path = sys.argv[1], sys.argv[2]

# Load image and mask
img = cv2.imread(image_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # convert BGR → RGB for matplotlib
mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

# Plot side by side
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img)
plt.imshow(mask, cmap="Reds", alpha=0.5)  # overlay mask
plt.title("With Mask Overlay")
plt.axis("off")

plt.tight_layout()
plt.show()
