#!/usr/bin/env python

import cv2
import numpy as np
import os
import glob
import matplotlib.pyplot as plt

# --- Paramètres ---
CHECKERBOARD = (8, 6)   # coins intérieurs
SQUARE_SIZE = 25        # mm
ZOOM = 0.9              # 1 = pas de noir | 0.9 = petite marge | 0.8 = marge plus large
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

objpoints, imgpoints = [], []

objp = np.zeros((1, CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[0, :, :2] = SQUARE_SIZE * np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)

images = sorted(glob.glob('./photos/*.jpg'))
prev_img_shape = None
detected_images = 0

for fname in images:
    img = cv2.imread(fname)
    if img is None:
        raise RuntimeError(f"Could not read calibration image: {fname}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if prev_img_shape is None:
        prev_img_shape = gray.shape
    elif gray.shape != prev_img_shape:
        raise ValueError("Calibration images must share one resolution")

    ret, corners = cv2.findChessboardCorners(
        gray, CHECKERBOARD,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if ret:
        detected_images += 1
        objpoints.append(objp.copy())
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)

print(f"Images détectées : {detected_images}/{len(images)}")
if not objpoints:
    raise RuntimeError("No usable checkerboard detections were found")

h, w = prev_img_shape
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, (w, h), None, None)

print("Camera matrix :\n", mtx)
print("dist :\n", dist)

# --- Matrice de correction : alpha=0 (propre) puis dézoom manuel ---
new_mtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 0, (w, h))
new_mtx[0, 0] *= ZOOM   # fx
new_mtx[1, 1] *= ZOOM   # fy
new_mtx[0, 2] = w / 2   # recentre
new_mtx[1, 2] = h / 2

# --- Comparaison originales / corrigées ---
"""for fname in images:
    img = cv2.imread(fname)
    undistorted = cv2.undistort(img, mtx, dist, None, new_mtx)

    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Image originale")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(undistorted, cv2.COLOR_BGR2RGB))
    plt.title("Image corrigée")
    plt.axis("off")

    plt.suptitle(os.path.basename(fname))
    plt.tight_layout()
    plt.show()"""