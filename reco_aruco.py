#!/usr/bin/env python

import cv2
import numpy as np
import glob

# --- Calibration (issue de ta calibration, résolution 640x480 environ) ---
mtx = np.array([[315.05426514,   0.        , 295.00606318],
                [  0.        , 316.09813613, 250.88152847],
                [  0.        ,   0.        ,   1.        ]])
dist = np.array([[-3.35321010e-01, 1.30113619e-01, 7.87311260e-05,
                   1.59884297e-04, -2.47241697e-02]])

# --- Paramètres ---
ARUCO_DICT = cv2.aruco.DICT_4X4_50   # à adapter à tes marqueurs
MARKER_SIZE = 100                    # côté de la partie noire en mm
IMAGES = sorted(glob.glob('./aruco/*.jpg'))

detector = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(ARUCO_DICT),
    cv2.aruco.DetectorParameters()
)

# Coins du marqueur dans son repère (centre = origine, Z = 0)
s = MARKER_SIZE / 2
obj_pts = np.array([[-s,  s, 0],
                    [ s,  s, 0],
                    [ s, -s, 0],
                    [-s, -s, 0]], dtype=np.float32)

for fname in IMAGES:
    img = cv2.imread(fname)  # image ORIGINALE (dist est géré par solvePnP)
    corners, ids, _ = detector.detectMarkers(img)
    if ids is None:
        print(f"{fname} : aucun marqueur")
        continue

    for c, marker_id in zip(corners, ids.flatten()):
        ok, rvec, tvec = cv2.solvePnP(obj_pts, c.reshape(4, 2), mtx, dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue

        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = tvec.ravel()

        print(f"\n{fname} | ID {marker_id}")
        print("T_cam<-marqueur :\n", T)
        print("T_marqueur<-cam :\n", np.linalg.inv(T))

        cv2.drawFrameAxes(img, mtx, dist, rvec, tvec, MARKER_SIZE / 2)

    cv2.aruco.drawDetectedMarkers(img, corners, ids)
    cv2.imshow("aruco", img)
    cv2.waitKey(0)

cv2.destroyAllWindows()