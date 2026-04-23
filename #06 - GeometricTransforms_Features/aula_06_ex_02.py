import sys
import numpy as np
import cv2

src = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED)

cv2.namedWindow('Orginal', cv2.WINDOW_NORMAL)
cv2.imshow('Orginal', src)

try:
    rows,cols,channels  = src.shape
except:
    rows,cols = src.shape
M = cv2.getRotationMatrix2D((0,0),25,1)
print(M)
M[0][2] = -50
M[1][2] = 100
print(M) 

dst = cv2.warpAffine(src,M,(cols,rows))
cv2.namedWindow('Rotated', cv2.WINDOW_NORMAL)
cv2.imshow('Rotated', dst)

MAX_POINTS = 3


def select_point(event, x, y, flags, params):
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    points = params["points"]
    if len(points) >= MAX_POINTS:
        return

    points.append((x, y))
    image = params["image"]
    window = params["window"]
    cv2.circle(image, (x, y), 2, (255, 0, 0), 2)
    cv2.putText(image, str(len(points)), (x+10, y+10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0))
    cv2.imshow(window, image)



srcPts = []
src_display = src.copy()
cv2.imshow('Orginal', src_display)
cv2.setMouseCallback(
    "Orginal", select_point, 
    {"points": srcPts, "image": src_display, "window": "Orginal"}
)

dstPts = []
dst_display = dst.copy()
cv2.imshow('Rotated', dst_display)
cv2.setMouseCallback(
    "Rotated", select_point, {"points": dstPts, "image": dst_display, "window": "Rotated"}
)

while len(srcPts) < MAX_POINTS or len(dstPts) < MAX_POINTS:
    cv2.waitKey(100)


np_srcPts = np.array(srcPts).astype(np.float32)
np_dstPts = np.array(dstPts).astype(np.float32)
transformation_rigid_matrix = cv2.getAffineTransform(np_srcPts, np_dstPts)

warp_dst = cv2.warpAffine(src, transformation_rigid_matrix, (src.shape[1], src.shape[0]))
cv2.namedWindow('Warped', cv2.WINDOW_NORMAL)
cv2.imshow('Warped', warp_dst)

print(transformation_rigid_matrix)

# rotate again the rotated image but with the new transformation matrix reversed
transformation_rigid_matrix_inv = cv2.invertAffineTransform(transformation_rigid_matrix)
warp_dst_inv = cv2.warpAffine(dst, transformation_rigid_matrix_inv, (dst
.shape[1], dst.shape[0]))
cv2.namedWindow('Warped Inverse', cv2.WINDOW_NORMAL)
cv2.imshow('Warped Inverse', warp_dst_inv)




cv2.waitKey(0)
cv2.destroyAllWindows()


