import sys
import numpy as np
import cv2

# for the homography samples (book_*.jpg)
BOOK_W_CM = 17.5
BOOK_H_CM = 23.5
BOOK_OUTPUT_W = 700
BOOK_OUTPUT_H = int(round(BOOK_OUTPUT_W * BOOK_H_CM / BOOK_W_CM))

# for my own images
MINE_H_CM = 19
MINE_W_CM = 13
MINE_OUTPUT_H = 700
MINE_OUTPUT_W = int(round(MINE_OUTPUT_H * MINE_W_CM / MINE_H_CM))

pixels_to_increase = 0

if len(sys.argv) < 3:
    exit("Usage: python aula_06_ex_06.py -mine|-stor <image_path>")


mode = sys.argv[1]
arg = sys.argv[2]

if mode == "-mine":
    image_path = arg
    output_w = MINE_OUTPUT_W
    output_h = MINE_OUTPUT_H
elif mode == "-stor":
    image_path = arg
    output_w = BOOK_OUTPUT_W
    output_h = BOOK_OUTPUT_H
else:
    raise ValueError("Mode must be -mine or -stor.")

image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
if image is None:
    raise ValueError(f"Could not read input image: {image_path}")

if pixels_to_increase > 0:
    image = cv2.copyMakeBorder(
        image,
        pixels_to_increase,
        pixels_to_increase,
        pixels_to_increase,
        pixels_to_increase,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )

window_name = "Input"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

display = image.copy()
points = []
MAX_POINTS = 4


def select_corner(event, x, y, flags, params):
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if len(points) >= MAX_POINTS:
        return

    points.append((x, y))

    cv2.circle(display, (x, y), 5, (0, 255, 0), -1)
    # helper text order click
    cv2.putText(
        display,
        str(len(points)),
        (x + 10, y + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )
    cv2.imshow(window_name, display)



cv2.imshow(window_name, display)
cv2.setMouseCallback(window_name, select_corner)

while len(points) < MAX_POINTS:
    cv2.waitKey(100)

src_pts = np.array(points, dtype=np.float32)
dst_pts = np.array(
    [
        [0, 0], #TL
        [output_w - 1, 0], #TR
        [output_w - 1, output_h - 1], # BR
        [0, output_h - 1],# BL
    ],
    dtype=np.float32,
)

H, status = cv2.findHomography(src_pts, dst_pts)
print("Estimated homography matrix:")
print(H)

rectified = cv2.warpPerspective(image, H, (output_w, output_h))
cv2.namedWindow("Rectified", cv2.WINDOW_NORMAL)
cv2.imshow("Rectified", rectified)

cv2.waitKey(0)
cv2.destroyAllWindows()
