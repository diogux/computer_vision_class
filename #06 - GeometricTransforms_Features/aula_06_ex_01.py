import sys
import numpy as np
import cv2

image = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED)

cv2.namedWindow('Orginal', cv2.WINDOW_NORMAL)
cv2.imshow('Orginal', image)

try:
    rows,cols,channels  = image.shape
except:
    rows,cols = image.shape
M = cv2.getRotationMatrix2D((0,0),25,1)
print(M)
M[0][2] = -50
M[1][2] = 100
print(M) 

dst = cv2.warpAffine(image,M,(cols,rows))
cv2.namedWindow('Rotated', cv2.WINDOW_NORMAL)
cv2.imshow('Rotated', dst)

# saving image as imagename_tf.jpg

img_name = sys.argv[1].split('/')[2].split('.')[0]
print(img_name)
cv2.imwrite(img_name+'_tf.jpg', dst)

img_scaled = cv2.resize(image, None, fx=2, fy=0.5, interpolation=cv2.INTER_CUBIC)
cv2.namedWindow('Scaled', cv2.WINDOW_NORMAL)
cv2.imshow('Scaled', img_scaled)


cv2.waitKey(0)
cv2.destroyAllWindows()


