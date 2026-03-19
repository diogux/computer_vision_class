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

	height, width, _ = image.shape
	GRAY_LEVEL = False
else:
	height, width  = image.shape


# Display the image
cv2.namedWindow("Original Image")
cv2.imshow("Original Image", image)

# print some features

WHITE = (255,255,255)
GRAY = (125,125,125)

color_to_use = WHITE if GRAY_LEVEL else GRAY

for x in range (0, width, 20):
	cv2.line(image, (x,0), (x,height-1), color_to_use, 1)

	cv2.line(image, (x,0), (x,height-1), color_to_use, 1)

for x in range (0, height, 20):
	cv2.line(image, (0,x), (width-1,x), color_to_use, 1)


cv2.imshow("Original Image", image)

grid_name = "grid_" + sys.argv[1].split("/")[-1]
cv2.imwrite(grid_name, image)
cv2.waitKey(0)
cv2.destroyAllWindows()



