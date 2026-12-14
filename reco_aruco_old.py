#!/usr/bin/env python

import cv2
import numpy as np
import glob
import matplotlib.pyplot as plt
import os

# --- Calibration ---
mtx = np.array([[315.05426514,   0.        , 295.00606318],
                [  0.        , 316.09813613, 250.88152847],
                [  0.        ,   0.        ,   1.        ]])
dist = np.array([[-3.35321010e-01, 1.30113619e-01, 7.87311260e-05,
                   1.59884297e-04, -2.47241697e-02]])

# --- Paramètres ---
MARKER_SIZE = 9    # côté de la partie noire en (cm)
H = 17             # hauteur du centre des marqueurs (cm)
normales = [(0, 1)]*4 + [(-1, 0)]*2 + [(0, -1)]*4 + [(1, 0)]*2
IMAGES = [os.path.expanduser(f'~/Documents/0_ENSTA/UE5.2/Archirob/PAF/paf_le_chien-team-repo/photos/test/aruco{n}.jpg') for n in (2, 3, 7)]
#IMAGES = sorted(glob.glob(os.path.expanduser('~/Documents/0_ENSTA/UE5.2/Archirob/PAF/paf_le_chien-team-repo/photos/test/*.jpg'))jpg') for n in (2, 3, 7)])
print(f"{len(IMAGES)} images trouvées")

# --- Paramètres Aruco ---
Aruco=np.array([[40,0],[80,0],[120,0],[160,0],[200,49],[200,98],[160,147],[120,147],[80,147],[40,147],[0,98],[0,49]])
print(len(Aruco))

# --- Dictionnaire Aruco ---
ARUCO_DICT = cv2.aruco.DICT_4X4_100

detector = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(ARUCO_DICT),
    cv2.aruco.DetectorParameters())

# Coins du marqueur dans son repère (centre = origine, Z = 0)
s = MARKER_SIZE / 2
obj_pts = np.array([[-s,  s, 0],
                    [ s,  s, 0],
                    [ s, -s, 0],
                    [-s, -s, 0]], dtype=np.float32)

# --- Conversion des coordonnées dans le repère arène ---
def T_arene_marqueur(marker_id):
    i = marker_id - 1                      # IDs 1..12 -> index 0..11
    zm = np.array([*normales[i], 0.0])
    ym = np.array([0.0, 0.0, 1.0])
    xm = np.cross(ym, zm)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([xm, ym, zm])
    T[:3, 3] = [Aruco[i][0], Aruco[i][1], H]
    return T

# --- Lecture des images ---
for fname in IMAGES:
    img = cv2.imread(fname)
    corners, ids, _ = detector.detectMarkers(img)
    if ids is None:
        print(f"\n{os.path.basename(fname)} : aucun marqueur")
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


        cv2.drawFrameAxes(img, mtx, dist, rvec, tvec, MARKER_SIZE / 2)

        # --- Position de la caméra dans le repère arène ---
        if 1 <= marker_id <= 12:
            T_arene_cam = T_arene_marqueur(marker_id) @ np.linalg.inv(T)
            x, y, z = T_arene_cam[:3, 3]
            axe = T_arene_cam[:3, 2]                        # axe optique de la caméra dans l'arène
            cap = np.degrees(np.arctan2(axe[1], axe[0]))    # 0° = vers +x, positif de x vers y
            print(f"{os.path.basename(fname)} | ID {marker_id} -> x={x:.1f}, y={y:.1f}, z={z:.1f} cm | cap={cap:.1f}°")
        else:
            print(f"{os.path.basename(fname)} : ID {marker_id} hors arène, ignoré")
    

    # --- Affichage des Aruco détectés ---
    cv2.aruco.drawDetectedMarkers(img, corners, ids)
    plt.figure(figsize=(10, 7))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(os.path.basename(fname))
    plt.axis("off")
    plt.show()