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

# Create BFMatcher object
bf = cv2.BFMatcher(cv2.DESCRIPTOR_MATCHER_BRUTEFORCE, crossCheck=True)

matches = bf.match(des_src, des_dst)

# Sort by distance
matches = sorted(matches, key=lambda x: x.distance)

print(f"Total matches: {len(matches)}")

# Keep top 10% of matches
numGoodMatches = int(len(matches) * 0.1)
matches = matches[:numGoodMatches]

print(f"Good matches (10%): {len(matches)}")

# Draw matches
im_matches = cv2.drawMatches(
    src, kp_src, dst, kp_dst, matches, None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

cv2.namedWindow('Matches', cv2.WINDOW_NORMAL)
cv2.imshow('Matches', im_matches)

# Extract corresponding points for transform evaluation
src_pts = np.float32([kp_src[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
dst_pts = np.float32([kp_dst[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

print(f"Source points shape: {src_pts.shape}")
print(f"Destination points shape: {dst_pts.shape}")


src_pts_3 = src_pts[:3]
dst_pts_3 = dst_pts[:3]


estimated_M = cv2.getAffineTransform(src_pts_3, dst_pts_3)


print(M)
print(estimated_M)

warped_src = cv2.warpAffine(src, estimated_M, (cols, rows))
cv2.namedWindow('Warped (SIFT Estimated)', cv2.WINDOW_NORMAL)
cv2.imshow('Warped (SIFT Estimated)', warped_src)

diff = cv2.absdiff(warped_src, dst)
cv2.namedWindow('Difference (Warped vs Rotated)', cv2.WINDOW_NORMAL)
cv2.imshow('Difference (Warped vs Rotated)', diff)

mean_error = np.mean(diff)
print(f"\nMean pixel difference: {mean_error:.2f}")


cv2.waitKey(0)
cv2.destroyAllWindows()
