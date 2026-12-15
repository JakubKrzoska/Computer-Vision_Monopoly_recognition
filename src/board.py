import cv2 as cv
import numpy as np

def find_board(frame):
  gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
  blur = cv.GaussianBlur(gray, (9,9), 0)
  edge = cv.Canny(blur, 25, 75)

  kernel = np.ones((5,5), np.uint8)
  close = cv.morphologyEx(edge, cv.MORPH_CLOSE, kernel)

  contours, _ = cv.findContours(close, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)

  corners = pick_board(contours, min_area=0.2 * frame.shape[0] * frame.shape[1])

  return corners

def pick_board(contours, min_area, eps = 0.02):
  for c in sorted(contours, key=cv.contourArea, reverse=True):
    hull = cv.convexHull(c)
    approx = cv.approxPolyDP(hull, eps*cv.arcLength(hull, True), True)
    if cv.contourArea(approx) > min_area and len(approx) == 4:
      return approx.reshape(4, 2)
  return None