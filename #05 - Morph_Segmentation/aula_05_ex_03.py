import sys
import numpy as np
import cv2

image = cv2.imread( "../images/mon1.bmp", cv2.IMREAD_GRAYSCALE );


cv2.namedWindow('Orginal', cv2.WINDOW_NORMAL)
cv2.imshow('Orginal', image)

_, res_bin_inv = cv2.threshold(image, 90, 255, cv2.THRESH_BINARY_INV)
cv2.imshow("THRESH_BINARY_INV", res_bin_inv)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
eroded = cv2.erode(res_bin_inv, kernel, iterations=1)
cv2.imshow("eroded once 11x11", eroded)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
eroded = cv2.erode(res_bin_inv, kernel, iterations=1)
eroded = cv2.erode(eroded, kernel, iterations=1)
cv2.imshow("eroded twice 11x11", eroded)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
eroded = cv2.erode(res_bin_inv, kernel, iterations=1)
eroded = cv2.erode(eroded, kernel, iterations=1)
cv2.imshow("eroded twice 9x9", eroded)



cv2.waitKey(0)
cv2.destroyAllWindows()


