import numpy as np
import cv2

image = cv2.imread("../images/lena.jpg", cv2.IMREAD_GRAYSCALE)

h, w = image.shape[:2]
mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
seed_point = (430, 30)

image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

h, w = image.shape[:2]
mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
diff = (5,5,5) # cuz now its rgb
cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
cv2.imshow("Original", image)


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        seed_point = (x, y)

        # changes inplace always lmao
        retval, _, m, rect = cv2.floodFill(image_bgr, mask, seed_point, (0, 0, 255), loDiff=diff, upDiff=diff)
        cv2.imshow("Original", image_bgr)

cv2.setMouseCallback("Original", on_mouse)



cv2.waitKey(0)
cv2.destroyAllWindows()
 