import sys
import numpy as np
import cv2

image = cv2.imread( "../images/art3.bmp", cv2.IMREAD_GRAYSCALE );


cv2.namedWindow('Orginal art2', cv2.WINDOW_NORMAL)
cv2.imshow('Orginal art2', image)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

# eroded = cv2.erode(image, kernel, iterations=1)
# opening = cv2.dilate(image, kernel, iterations=1)
opening = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
cv2.imshow("opening art3", opening)


image = cv2.imread( "../images/art2.bmp", cv2.IMREAD_GRAYSCALE );

cv2.namedWindow('Orginal art3', cv2.WINDOW_NORMAL)
cv2.imshow('Orginal art3', image)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
opening = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
cv2.imshow("horizontal art2", opening)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9))
opening = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
cv2.imshow("vertical art2", opening)


cv2.waitKey(0)
cv2.destroyAllWindows()


