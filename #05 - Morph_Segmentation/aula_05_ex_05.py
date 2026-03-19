import sys
import numpy as np
import cv2

image = cv2.imread( "../images/art4.bmp", cv2.IMREAD_GRAYSCALE );


cv2.namedWindow('Orginal art4', cv2.WINDOW_NORMAL)
cv2.imshow('Orginal art4', image)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (22, 22))

# dilated = cv2.dilate(image, kernel, iterations=1)
# closing = cv2.erode(image, kernel, iterations=1)
closing = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
cv2.imshow("closing art4", closing)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
closing = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
cv2.imshow("closing art4 7", closing)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (30, 30))
closing = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
cv2.imshow("closing art4 30 ", closing)


cv2.waitKey(0)
cv2.destroyAllWindows()


