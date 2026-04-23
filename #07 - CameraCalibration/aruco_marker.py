import cv2
import numpy as np


MARKER_LENGTH = 0.05
AXIS_LENGTH = MARKER_LENGTH * 1.5


with np.load("camera-real.npz") as data:
    intrinsics = data["intrinsics"]
    distortion = data["distortion"]


detectors = [
    (
        "6x6_250",
        cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250),
            cv2.aruco.DetectorParameters(),
        ),
    ),
    (
        "4x4_50",
        cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
            cv2.aruco.DetectorParameters(),
        ),
    ),
    (
        "4x4_100",
        cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100),
            cv2.aruco.DetectorParameters(),
        ),
    ),
    (
        "4x4_250",
        cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250),
            cv2.aruco.DetectorParameters(),
        ),
    ),
    (
        "4x4_1000",
        cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000),
            cv2.aruco.DetectorParameters(),
        ),
    ),
]

half_length = MARKER_LENGTH / 2.0
object_points = np.array(
    [
        [-half_length, half_length, 0.0],
        [half_length, half_length, 0.0],
        [half_length, -half_length, 0.0],
        [-half_length, -half_length, 0.0],
    ],
    dtype=np.float32,
)

axis_points = np.array(
    [
        [0.0, 0.0, 0.0],
        [AXIS_LENGTH, 0.0, 0.0],
        [0.0, AXIS_LENGTH, 0.0],
        [0.0, 0.0, AXIS_LENGTH],
    ],
    dtype=np.float32,
)

capture = cv2.VideoCapture(0)

while True:
    ret, frame = capture.read()
    if not ret:
        break

    output = frame.copy()
    frame_height, frame_width = output.shape[:2]

    for dictionary_name, detector in detectors:
        corners, ids, _ = detector.detectMarkers(frame)
        if ids is None or len(ids) == 0:
            continue

        cv2.aruco.drawDetectedMarkers(output, corners)

        for marker_id, marker_corners in zip(ids.flatten(), corners):
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                marker_corners.reshape(4, 2),
                intrinsics,
                distortion,
            )
            if not success:
                continue

            projected_axes, _ = cv2.projectPoints(
                axis_points,
                rvec,
                tvec,
                intrinsics,
                distortion,
            )
            projected_axes = projected_axes.reshape(-1, 2)
            if np.all(projected_axes[:, 0] >= 0) and np.all(projected_axes[:, 0] < frame_width) and np.all(projected_axes[:, 1] >= 0) and np.all(projected_axes[:, 1] < frame_height):
                cv2.drawFrameAxes(
                    output,
                    intrinsics,
                    distortion,
                    rvec,
                    tvec,
                    AXIS_LENGTH,
                    2,
                )

            center = marker_corners.reshape(4, 2).mean(axis=0).astype(int)
            cv2.putText(
                output,
                f"{marker_id}",
                tuple(center),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

    cv2.imshow("aruco pose", output)
    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
        break

capture.release()
cv2.destroyAllWindows()
