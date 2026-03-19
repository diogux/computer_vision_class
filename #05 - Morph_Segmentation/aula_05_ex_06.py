import numpy as np
import cv2

image = cv2.imread("../images/lena.jpg", cv2.IMREAD_GRAYSCALE)

h, w = image.shape[:2]
mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
seed_point = (430, 30)

image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

diff = (5,5,5) # cuz now its rgb
retval, image_filled, mask, rect = cv2.floodFill(image_bgr, mask, seed_point, (0, 0, 255), loDiff=diff, upDiff=diff)

cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
cv2.imshow("Original", image)

cv2.namedWindow("Flood Fill", cv2.WINDOW_NORMAL)
cv2.imshow("Flood Fill", image_filled)






cv2.waitKey(0)
cv2.destroyAllWindows()
 