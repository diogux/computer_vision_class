# Aula_04_ex_05.py
#
# Sobel Operator
#
# Paulo Dias 

#import
import sys
import numpy as np
import cv2


capture = cv2.VideoCapture(0)
while (True):

    ret, frame = capture.read()

    frame = cv2.flip(frame, 1)
    cv2.imshow('original', frame)
    frame = cv2.Canny(frame, 50,150)
    cv2.imshow('canny', frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

capture.release()
cv2.destroyAllWindows()

cv2.waitKey(0)


