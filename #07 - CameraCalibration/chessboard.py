 # Aula_01_ex_01.py
 #
 # Cheesboard Calibration
 #
 # Paulo Dias

import numpy as np
import cv2
import glob

# Board Size
board_h = 9
board_w = 6

# Arrays to store object points and image points from all the images.
objpoints = [] # 3d point in real world space
imgpoints = [] # 2d points in image plane.


def  FindAndDisplayChessboard(img):
    # Find the chess board corners
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(gray, (board_w,board_h),None)

    # If found, display image with corners
    if ret == True:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
        img = cv2.drawChessboardCorners(img, (board_w, board_h), corners, ret)
        # cv2.imshow('img',img)
        # cv2.waitKey(500)

    return ret, corners

# prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
objp = np.zeros((board_w*board_h,3), np.float32)
objp[:,:2] = np.mgrid[0:board_w,0:board_h].T.reshape(-1,2)

# Arrays to store object points and image points from all the images.
objpoints = [] # 3d point in real world space
imgpoints = [] # 2d points in image plane.

# Read images
images = sorted(glob.glob('..//images//left*.jpg'))

if not images:
    raise FileNotFoundError('No calibration images found in ..//images//left*.jpg')

for fname in images:
    img = cv2.imread(fname)
    if img is None:
        continue
    ret, corners = FindAndDisplayChessboard(img)
    if ret == True:
        objpoints.append(objp)
        imgpoints.append(corners)

if not objpoints:
    cv2.destroyAllWindows()
    raise RuntimeError('No chessboard corners were detected in the provided images')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

ret, intrinsics, distortion, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

print("Intrinsics: ")
print (intrinsics)
print("Distortion : ")
print(distortion)
for i in range(len(tvecs)):
    print ("Translations(%d) : " % i )
    print(tvecs[i])
    print ("Rotation(%d) : " % i )
    print(rvecs[i])

print('Number of images: ', len(objpoints))
print('Number of corners: ', len(imgpoints[0]))

np.savez('camera.npz', intrinsics=intrinsics, distortion=distortion )

camera_settings = np.load('camera.npz')


def addingCubeToACorner(img, cameraSettings):
    # Estimate board pose for this image from detected corners.
    intrinsics = cameraSettings['intrinsics']
    distortion = cameraSettings['distortion']

    ret, rvec, tvec = cv2.solvePnP(objp, corners, intrinsics, distortion)
    if not ret:
        return img

    cube = np.float32([[0,0,0], [1,0,0], [1,1,0], [0,1,0],
                   [0,0,-1], [1,0,-1], [1,1,-1], [0,1,-1]])

    # Project 3D points to image plane
    imgpts, jac = cv2.projectPoints(cube, rvec, tvec, intrinsics, distortion)

    # Draw the cube on the image.
    imgpts = np.int32(imgpts).reshape(-1,2)
    img = cv2.drawContours(img, [imgpts[:4]], -1, (0, 255, 0), 3)
    for i, j in zip(range(4), range(4, 8)):
        img = cv2.line(img, tuple(imgpts[i]), tuple(imgpts[j]), (0, 255, 0), 3)
    img = cv2.drawContours(img, [imgpts[4:]], -1, (0, 255, 0), 3)
    return img







for fname in images:
    print(fname)
    img = cv2.imread(fname)
    if img is None:
        continue
    ret, corners = FindAndDisplayChessboard(img)
    if not ret:
        continue

    img = addingCubeToACorner(img, camera_settings)


    cv2.imshow('img', img)
    key = cv2.waitKey(0) & 0xFF
    if key == 27 or key == ord('q'):
        break

cv2.destroyAllWindows()
