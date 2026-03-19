# Aula_02_ex_03.py
#
# Historam visualization with openCV
#
# Paulo Dias

#import
import sys
import numpy as np
import cv2

# Read the image from argv
image = cv2.imread( sys.argv[1] , cv2.IMREAD_UNCHANGED );
# image = cv2.imread( "../images/lena.jpg", cv2.IMREAD_UNCHANGED );

if  np.shape(image) == ():
	# Failed Reading
	print("Image file could not be open!")
	exit(-1)

# Image characteristics
GRAY_LEVEL = True
if len (image.shape) > 2:
	exit(-1)


height, width  = image.shape
# Display the image
cv2.namedWindow("Original Image")
cv2.imshow("Original Image", image)
cv2.imshow("Original Image", image)


original = image.copy()

_, res_bin = cv2.threshold(original, 127, 255, cv2.THRESH_BINARY)
cv2.imshow("THRESH_BINARY", res_bin)

_, res_bin_inv = cv2.threshold(original, 127, 255, cv2.THRESH_BINARY_INV)
cv2.imshow("THRESH_BINARY_INV", res_bin_inv)

_, res_trunc = cv2.threshold(original, 54, 255, cv2.THRESH_TRUNC)
cv2.imshow("THRESH_TRUNC", res_trunc)

_, res_tozero = cv2.threshold(original, 100, 255, cv2.THRESH_TOZERO)
cv2.imshow("THRESH_TOZERO", res_tozero)

_, res_tozero_inv = cv2.threshold(original, 100, 255, cv2.THRESH_TOZERO_INV)
cv2.imshow("THRESH_TOZERO_INV", res_tozero_inv)



cv2.waitKey(0)
cv2.destroyAllWindows()



