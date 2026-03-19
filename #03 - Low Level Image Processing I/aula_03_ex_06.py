# Aula_02_ex_03.py
#
# RGB Histogram visualization with openCV
# Paulo Dias

# global var to toggle colored channel display
SHOW_COLORED = True

#import
import sys
import numpy as np
import cv2

# Read the image from argv
image = cv2.imread( sys.argv[1] , cv2.IMREAD_UNCHANGED );

if  np.shape(image) == ():
	# Failed Reading
	print("Image file could not be open!")
	exit(-1)

# Image characteristics
if len (image.shape) < 3:
	print ("The loaded image is NOT a COLOR image !")
	exit(-1)

(b, g, r) = cv2.split(image)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

cv2.imshow("Original", image)

if SHOW_COLORED:
	zeros = np.zeros(image.shape[:2], dtype="uint8")
	cv2.imshow("Blue", cv2.merge([b, zeros, zeros]))
	cv2.imshow("Green", cv2.merge([zeros, g, zeros]))
	cv2.imshow("Red", cv2.merge([zeros, zeros, r]))
else:
	cv2.imshow("Blue", b)
	cv2.imshow("Green", g)
	cv2.imshow("Red", r)

cv2.imshow("Gray", gray)

histSize = 256
histRange = [0, 256]
histImageWidth = 512
histImageHeight = 512
binWidth = int (np.ceil(histImageWidth*1.0 / histSize))

# easier to do bcz its for 4 images
def draw_hist(img, name, color_val):
	hist_item = cv2.calcHist([img], [0], None, [histSize], histRange)
	histImage = np.zeros((histImageWidth,histImageHeight,3), np.uint8)
	cv2.normalize(hist_item, hist_item, 0, histImageHeight, cv2.NORM_MINMAX)
	for i in range (histSize):
		cv2.rectangle(histImage,  ( i * binWidth, 0 ), ( ( i + 1 ) * binWidth, int(hist_item[i].item()) ), color_val, -1)
	histImage = np.flipud(histImage)
	cv2.imshow(name, histImage)

# Draw Histograms
draw_hist(b, "Hist Blue", (255, 0, 0))
draw_hist(g, "Hist Green", (0, 255, 0))
draw_hist(r, "Hist Red", (0, 0, 255))
draw_hist(gray, "Hist Gray", (125, 125, 125)) 
# 125 cuz ex2 also used 125

cv2.waitKey(0)
cv2.destroyAllWindows()
