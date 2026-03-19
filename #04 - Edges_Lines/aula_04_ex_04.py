# Aula_04_ex_02.py
#
# Mean Filter
#
# Paulo Dias 

#import
import sys
import numpy as np
import cv2

def printImageFeatures(image):
	# Image characteristics
	if len(image.shape) == 2:
		height, width = image.shape
		nchannels = 1
	else:
		height, width, nchannels = image.shape

	# print some features
	print("Image Height: %d" % height)
	print("Image Width: %d" % width)
	print("Image channels: %d" % nchannels)
	print("Number of elements : %d" % image.size)

# Read the image from argv
image = cv2.imread( sys.argv[1] , cv2.IMREAD_GRAYSCALE );
# image = cv2.imread( "./lena.jpg", cv2.IMREAD_GRAYSCALE );

if  np.shape(image) == ():
	# Failed Reading
	print("Image file could not be open!")
	exit(-1)

blur_iter = 1
if len(sys.argv) >= 3:
	blur_iter = int(sys.argv[2])

printImageFeatures(image)

cv2.namedWindow('Orginal', cv2.WINDOW_NORMAL)
cv2.imshow('Orginal', image)

def applyMeanFilter(image, kernelSize, nIter):
	result = image.copy()
	for i in range(nIter):
		result = cv2.blur( result, (kernelSize, kernelSize))
	return result

def applyMedianFilter(image, kernelSize, nIter):
	result = image.copy()
	for i in range(nIter):
		result = cv2.medianBlur( result, kernelSize)
	return result

def applyGaussianFilter(image, kernelSize, nIter):
	result = image.copy()
	for i in range(nIter):
		result = cv2.GaussianBlur(result, kernelSize, sigmaX=100, sigmaY=0.1)
	return result


# Gaussian Filter
imageAFilter3x3 = applyGaussianFilter(image, (99,99), blur_iter)
cv2.namedWindow(f'Gaussian Filter 3x3 with {blur_iter} iterations', cv2.WINDOW_NORMAL)
cv2.imshow(f'Gaussian Filter 3x3 with {blur_iter} iterations', imageAFilter3x3)




imageAFilter3x3 = applyMeanFilter(image, 3, blur_iter)
cv2.namedWindow(f'Mean Filter 3x3 with {blur_iter} iterations', cv2.WINDOW_NORMAL)
cv2.imshow(f'Mean Filter 3x3 with {blur_iter} iterations', imageAFilter3x3)

# imageAFilter7x7 = applyMeanFilter(image, 7, blur_iter)
# cv2.namedWindow(f'Mean Filter 7x7 with {blur_iter} iterations', cv2.WINDOW_NORMAL)
# cv2.imshow(f'Mean Filter 7x7 with {blur_iter} iterations', imageAFilter7x7)

imageAFilter3x3 = applyMedianFilter(image, 3, blur_iter)
cv2.namedWindow(f'Median Filter 3x3 with {blur_iter} iterations', cv2.WINDOW_NORMAL)
cv2.imshow(f'Median Filter 3x3 with {blur_iter} iterations', imageAFilter3x3)

# imageAFilter7x7 = applyMedianFilter(image, 7, blur_iter)
# cv2.namedWindow(f'Median Filter 7x7 with {blur_iter} iterations', cv2.WINDOW_NORMAL)
# cv2.imshow(f'Median Filter 7x7 with {blur_iter} iterations', imageAFilter7x7)



cv2.waitKey(0)


