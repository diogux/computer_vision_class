import sys
import numpy as np
import cv2

src = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED)

cv2.namedWindow('Original', cv2.WINDOW_NORMAL)
cv2.imshow('Original', src)

try:
    rows, cols, channels = src.shape
except:
    rows, cols = src.shape

M = cv2.getRotationMatrix2D((0, 0), 25, 1)
M[0][2] = -50
M[1][2] = 100

dst = cv2.warpAffine(src, M, (cols, rows))
cv2.namedWindow('Rotated', cv2.WINDOW_NORMAL)
cv2.imshow('Rotated', dst)

sift = cv2.SIFT_create()

kp_src, des_src = sift.detectAndCompute(src, None)
print(f"Keypoints in Original: {len(kp_src)}")

kp_dst, des_dst = sift.detectAndCompute(dst, None)
print(f"Keypoints in Rotated: {len(kp_dst)}")

img_kp_src = cv2.drawKeypoints(src, kp_src, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv2.namedWindow('Original Keypoints', cv2.WINDOW_NORMAL)
cv2.imshow('Original Keypoints', img_kp_src)

img_kp_dst = cv2.drawKeypoints(dst, kp_dst, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv2.namedWindow('Rotated Keypoints', cv2.WINDOW_NORMAL)
cv2.imshow('Rotated Keypoints', img_kp_dst)

cv2.waitKey(0)
cv2.destroyAllWindows()


