 # Aula_01_ex_01.py
 #
 # Example of visualization of an image with openCV
 #
 # Paulo Dias

#import
import numpy as np
import cv2
import sys


try:
     image = cv2.imread(sys.argv[1],cv2.IMREAD_UNCHANGED )
     gray_level = int(sys.argv[2])
except:
    print("Usage: %s <image_file>" % (sys.argv[0]))
    exit(-1)


if  np.shape(image) == ():
	# Failed Reading
	print("Image file could not be open")
	exit(-1)

# Image characteristics
height, width = image.shape

print("Image Size: (%d,%d)" % (height, width))
print("Image Type: %s" % (image.dtype))



image_copy = image.copy()

for x in range(height):
     for y in range(width):
         if image_copy[x,y] < gray_level:
             image_copy[x,y] = 0

cv2.namedWindow( "Display window", cv2.WINDOW_AUTOSIZE )
cv2.namedWindow( "Display window1", cv2.WINDOW_AUTOSIZE )
cv2.imshow("Display window", image)
cv2.imshow("Display window1", image_copy)

cv2.waitKey( 0 )

cv2.destroyWindow( "Display window" )
cv2.destroyWindow( "Display window1" )