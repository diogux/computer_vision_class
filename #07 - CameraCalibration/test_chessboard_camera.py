import ast
import pathlib
import types
import unittest


MODULE_PATH = pathlib.Path("/home/diogu/UNI/VC/#07 - CameraCalibration/chessboard_camera.py")


def load_function(function_name):
    source = MODULE_PATH.read_text()
    module_ast = ast.parse(source, filename=str(MODULE_PATH))
    for node in module_ast.body:
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            isolated_module = ast.Module(body=[node], type_ignores=[])
            namespace = {}
            exec(compile(isolated_module, str(MODULE_PATH), "exec"), namespace)
            return namespace[function_name]
    raise AssertionError(f"Function {function_name} not found")


class FakeCapture:
    def __init__(self, frames):
        self.frames = list(frames)
        self.released = False

    def read(self):
        if self.frames:
            return self.frames.pop(0)
        return False, None

    def release(self):
        self.released = True


class WowCubeLoopTests(unittest.TestCase):
    def test_wow_cube_on_chessboard_keeps_showing_frames_without_board(self):
        wow_cube_on_chessboard = load_function("wow_cube_on_chessboard")

        frame = object()
        capture = FakeCapture([(True, frame)])
        shown_frames = []
        wait_keys = [ord("q")]

        fake_cv2 = types.SimpleNamespace(
            VideoCapture=lambda index: capture,
            imshow=lambda name, img: shown_frames.append(img),
            waitKey=lambda delay: wait_keys.pop(0),
            destroyAllWindows=lambda: None,
        )

        globals_dict = wow_cube_on_chessboard.__globals__
        globals_dict["np"] = types.SimpleNamespace(
            load=lambda path: {"intrinsics": "K", "distortion": "D"}
        )
        globals_dict["cv2"] = fake_cv2
        globals_dict["FindAndDisplayChessboard"] = lambda frame: (False, None)
        globals_dict["addingCubeToACorner"] = lambda frame, settings, corners: "cube"

        wow_cube_on_chessboard()

        self.assertEqual(shown_frames, [frame])
        self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
