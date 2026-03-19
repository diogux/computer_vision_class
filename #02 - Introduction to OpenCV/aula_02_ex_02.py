import numpy as np
import cv2
import sys


# try:
#      image = cv2.imread(sys.argv[1],cv2.IMREAD_UNCHANGED )
#      gray_level = int(sys.argv[2])
# except:
#     print("Usage: %s <image_file>" % (sys.argv[0]))
#     exit(-1)

image = cv2.imread(sys.argv[1],cv2.IMREAD_UNCHANGED )
image1 = cv2.imread(sys.argv[2],cv2.IMREAD_UNCHANGED )


if  np.shape(image) == ():
	print("Image file could not be open")
	exit(-1)

if  np.shape(image1) == ():
	print("Image file could not be open")
	exit(-1)


a = [x for x in image.shape]
print(a)

b = [x for x in image1.shape]
print(b)

new_image = cv2.subtract(image1, image)

cv2.namedWindow( "Display window", cv2.WINDOW_AUTOSIZE )
cv2.imshow("Display window", image)

cv2.namedWindow( "Display window1", cv2.WINDOW_AUTOSIZE )
cv2.imshow("Display window1", image)


cv2.namedWindow( "Display window2", cv2.WINDOW_AUTOSIZE )
cv2.imshow("Display window2", new_image)


cv2.waitKey( 0 )

cv2.destroyWindow( "Display window" )
cv2.destroyWindow( "Display window1" )
cv2.destroyWindow( "Display window2" )