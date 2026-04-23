 # Aula_01_ex_01.py
 #
 # Cheesboard Calibration
 #
 # Paulo Dias

import numpy as np
import cv2
import glob

# Board Size
board_h = 7
board_w = 5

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

def calibrate_and_save():
    capture = cv2.VideoCapture(0)
    captures_taken = 0
    global img 
    while captures_taken < 10:
        ret, frame = capture.read()
        if not ret:
            break
        cv2.imshow('video', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == 13:
            ret, corners = FindAndDisplayChessboard(frame)
            print(ret)
            print(corners)
            captures_taken += 1
            if ret == True:
                cv2.imshow('video', cv2.drawChessboardCorners(frame.copy(), (board_w, board_h), corners, ret))
                while (cv2.waitKey(0) & 0xFF) != 13:
                    pass
                objpoints.append(objp)
                imgpoints.append(corners)
                img = frame.copy()
    capture.release()
    cv2.destroyAllWindows()

    if not objpoints:
        cv2.destroyAllWindows()
        raise RuntimeError('No chessboard corners were detected in the provided images')

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, intrinsics, distortion, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)
    np.savez('camera-real.npz', intrinsics=intrinsics, distortion=distortion )


def wow_cube_on_chessboard():
    camera_settings = np.load('camera-real.npz')
    capture = cv2.VideoCapture(0)
    while (True):
        ret, frame = capture.read()
        if not ret:
            break

        detected, corners = FindAndDisplayChessboard(frame)
        if detected:
            frame = addingCubeToACorner(frame, camera_settings, corners)

        cv2.imshow('video', frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    capture.release()
    cv2.destroyAllWindows()



def addingCubeToACorner(img, cameraSettings, corners):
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




wow_cube_on_chessboard()


cv2.destroyAllWindows()
