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
if len (image.shape) > 2:
	exit("The loaded image is NOT a GRAY-LEVEL image !")

# Display the image
cv2.namedWindow("Original Image")
cv2.namedWindow("Stretched Image")
cv2.imshow("Original Image", image)

# print some features
height, width = image.shape

minMaxLocResult = cv2.minMaxLoc(image)
print(minMaxLocResult)

minVal, maxVal, minLoc, maxLoc = minMaxLocResult

cv2.imshow("Original Image", image)

img_stretched = ((image - minVal) / (maxVal - minVal) * 255).astype(np.uint8)
# we dont need a loop :O, the astype is bcz np turns the results into float

cv2.imshow("Original Image", image)
cv2.imshow("Stretched Image", img_stretched)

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
hist_item2 = cv2.calcHist([img_stretched], [0], None, [histSize], histRange)
histImage2 = np.zeros((histImageWidth,histImageHeight,1), np.uint8)
cv2.normalize(hist_item2, hist_item2, 0, histImageHeight, cv2.NORM_MINMAX)

for i in range (histSize):
	cv2.rectangle(histImage2,  ( i * binWidth, 0 ), ( ( i + 1 ) * binWidth, int(hist_item2[i]) ), (125), -1)
histImage2 = np.flipud(histImage2)
cv2.imshow('Stretched Histogram', histImage2)

cv2.waitKey(0)
cv2.destroyAllWindows()



