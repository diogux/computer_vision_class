# Aula_02_ex_03.py
#
# Histogram equalization with openCV
#
# Paulo Dias

#import
import sys
import numpy as np
import cv2
from matplotlib import pyplot as plt

# Read the image from argv
image = cv2.imread( sys.argv[1] , cv2.IMREAD_UNCHANGED );

if  np.shape(image) == ():
	# Failed Reading
	print("Image file could not be open!")
	exit(-1)

# Image characteristics
if len (image.shape) > 2:
	print ("The loaded image is NOT a GRAY-LEVEL image !")
	exit(-1)

cv2.namedWindow("Original Image")
cv2.namedWindow("Equalized Image")
cv2.imshow("Original Image", image)

img_equalized = cv2.equalizeHist(image)

cv2.imshow("Original Image", image)
cv2.imshow("Equalized Image", img_equalized)

# Histogram 1 
histSize = 256
histRange = [0, 256]
hist_item = cv2.calcHist([image], [0], None, [histSize], histRange)

histImageWidth = 512
histImageHeight = 512
histImage = np.zeros((histImageWidth,histImageHeight,1), np.uint8)
binWidth = int (np.ceil(histImageWidth*1.0 / histSize))
cv2.normalize(hist_item, hist_item, 0, histImageHeight, cv2.NORM_MINMAX)

for i in range (histSize):
	cv2.rectangle(histImage,  ( i * binWidth, 0 ), ( ( i + 1 ) * binWidth, int(hist_item[i]) ), (125), -1)
histImage = np.flipud(histImage)
cv2.imshow('Original Histogram', histImage)

# Histogram 2 
hist_item2 = cv2.calcHist([img_equalized], [0], None, [histSize], histRange)
histImage2 = np.zeros((histImageWidth,histImageHeight,1), np.uint8)
cv2.normalize(hist_item2, hist_item2, 0, histImageHeight, cv2.NORM_MINMAX)

for i in range (histSize):
	cv2.rectangle(histImage2,  ( i * binWidth, 0 ), ( ( i + 1 ) * binWidth, int(hist_item2[i]) ), (125), -1)
histImage2 = np.flipud(histImage2)
cv2.imshow('Equalized Histogram', histImage2)

# Histograms using matplotlib
plt.figure(1)
plt.subplot(2, 1, 1)
plt.hist(image.ravel(), 256, [0, 256])
plt.title('Original Histogram')

plt.subplot(2, 1, 2)
plt.hist(img_equalized.ravel(), 256, [0, 256])
plt.title('Equalized Histogram')

plt.show()

cv2.waitKey(0)
cv2.destroyAllWindows()
