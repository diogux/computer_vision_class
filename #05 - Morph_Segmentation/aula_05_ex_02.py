import sys
import numpy as np
import cv2

image = cv2.imread( "../images/wdg2.bmp", cv2.IMREAD_GRAYSCALE );


cv2.namedWindow('Orginal', cv2.WINDOW_NORMAL)
cv2.imshow('Orginal', image)

_, res_bin_inv = cv2.threshold(image, 120, 255, cv2.THRESH_BINARY_INV)
cv2.imshow("THRESH_BINARY_INV", res_bin_inv)


kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

eroded = cv2.erode(res_bin_inv, kernel, iterations=1)
cv2.imshow("eroded", eroded)

kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
eroded_rect = cv2.erode(res_bin_inv, kernel_rect, iterations=1)
cv2.imshow("eroded_rect", eroded_rect)

kernel_diferente = cv2.getStructuringElement(cv2.MORPH_CROSS, (11, 1))
eroded_diferente= cv2.erode(res_bin_inv, kernel_diferente, iterations=1)
cv2.imshow("eroded_rect_different", eroded_diferente)

kernel_diferente = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
eroded_diferente= cv2.erode(res_bin_inv, kernel_diferente, anchor=(1, 0), iterations=1)
cv2.imshow("eroded center changed", eroded_diferente)


cv2.waitKey(0)
cv2.destroyAllWindows()


