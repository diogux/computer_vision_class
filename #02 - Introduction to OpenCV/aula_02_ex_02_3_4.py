import numpy as np
import cv2
import sys


image = cv2.imread(sys.argv[1],cv2.IMREAD_UNCHANGED )


if  np.shape(image) == ():
	print("Image file could not be open")
	exit(-1)


cv2.namedWindow( "Display window", cv2.WINDOW_AUTOSIZE )
cv2.imshow("Display window", image)

def mouse_handler(event, x , y, flags, param):
	if event == cv2.EVENT_LBUTTONDOWN:
		print("Left button of the mouse is clicked - position (", x, ", ", y, ")")
		# cv2.circle(image, (x,y), 10, (0,255,0), -1)
		gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
		# doesnt change in-place it returns a new image
		cv2.imshow("Display window", gray)

cv2.setMouseCallback("Display window", mouse_handler, None)


cv2.waitKey( 0 )

cv2.destroyWindow( "Display window" )