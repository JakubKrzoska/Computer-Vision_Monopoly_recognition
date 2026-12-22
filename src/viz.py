import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from src.fields import N_FIELDS, cell_edges, field_cell


def show(images, titles=None, cols=3, width=6):
  if not isinstance(images, (list, tuple)):
    images = [images]
  titles = titles or [""] * len(images)
  cols = min(cols, len(images))
  rows = (len(images) + cols - 1) // cols
  h, w = images[0].shape[:2]
  fig, axes = plt.subplots(rows, cols, figsize=(width * cols, width * h / w * rows + 0.5), squeeze=False)
  for ax in axes.flat:
    ax.set_visible(False)
  for ax, img, title in zip(axes.flat, images, titles):
    ax.set_visible(True)
    if img.ndim == 2:
      ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    else:
      ax.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
    ax.set_title(title)
  plt.tight_layout()
  plt.show()

# ============== Krok 3 - Siatka pól ==============

def draw_fields(img, H=None, color=(0, 255, 255)):
  edges = cell_edges()
  for i in range(N_FIELDS):
    row, col = field_cell(i)
    x0, x1, y0, y1 = edges[col], edges[col + 1], edges[row], edges[row + 1]
    quad = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    if H is not None:
      quad = cv.perspectiveTransform(quad, H)
    cv.polylines(img, [quad.astype(np.int32)], True, color, 2)
    cx, cy = quad.reshape(4, 2).mean(axis=0)
    cv.putText(img, str(i), (int(cx) - 10, int(cy) + 6), cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
  return img
