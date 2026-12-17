"""Run local two-photo comparison in the optional OpenCV environment."""
import base64
import json
import math
import os
from pathlib import Path
import subprocess
import threading

MAX_PHOTO_BYTES = 16 * 1024 * 1024
MODEL_NAMES = ('face_detection_yunet_2023mar.onnx', 'face_recognition_sface_2021dec.onnx')


class FaceCompareError(RuntimeError):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


class FaceComparison:
    def __init__(self):
        self.python = Path(os.getenv('OLLAMA_FACE_PYTHON', '~/venvs/face-match/bin/python')).expanduser()
        self.models = Path(os.getenv('OLLAMA_FACE_MODELS', '~/.local/share/opencv-face-match')).expanduser()
        self.lock = threading.Lock()

    def available(self):
        return (self.python.is_file() and os.access(self.python, os.X_OK)
                and all((self.models / name).is_file() for name in MODEL_NAMES))

    def compare(self, load_body):
        from image_inputs import ImageInputError, decode_image, normalize_image

        if not self.available():
            raise FaceCompareError('Face comparison is unavailable on this server.', 503)
        if not self.lock.acquire(blocking=False):
            raise FaceCompareError('Another face comparison is in progress. Try again shortly.', 409)
        try:
            body = load_body()
            photos = body.get('photos') if isinstance(body, dict) else None
            if not isinstance(photos, list) or len(photos) != 2:
                raise FaceCompareError('Supply exactly two photos.', 400)
            normalized = []
            for index, photo in enumerate(photos, 1):
                try:
                    if isinstance(photo, str) and len(photo) > 4 * ((MAX_PHOTO_BYTES + 2) // 3) + 128:
                        raise ImageInputError('Use an image at most 16 MiB.')
                    raw = decode_image(photo)
                    if len(raw) > MAX_PHOTO_BYTES:
                        raise ImageInputError('Use an image at most 16 MiB.')
                    normalized.append(normalize_image(raw)['data'])
                except ImageInputError as exc:
                    raise FaceCompareError(f'Photo {index}: {exc}', 400) from exc

            try:
                result = subprocess.run(
                    [str(self.python.absolute()), '-I', str(Path(__file__).resolve()), str(self.models.absolute())],
                    input=json.dumps(normalized), encoding='utf-8', capture_output=True, timeout=15, check=True,
                )
                output = json.loads(result.stdout)
            except subprocess.TimeoutExpired as exc:
                raise FaceCompareError('Face comparison timed out. Try again with smaller photos.', 504) from exc
            except (OSError, subprocess.CalledProcessError, ValueError) as exc:
                raise FaceCompareError('The OpenCV worker could not complete the comparison.', 503) from exc

            if isinstance(output, dict):
                count = output.get('faces')
                index = output.get('photo')
                if index in (1, 2) and count in ('none', 'multiple'):
                    message = 'No face was detected.' if count == 'none' else 'More than one face was detected.'
                    raise FaceCompareError(f'Photo {index}: {message} Choose a photo with one clear face.', 422)
                similarity = output.get('similarity')
                if type(similarity) in (float, int) and math.isfinite(similarity) and abs(similarity) <= 1.000001:
                    return max(-1.0, min(1.0, similarity))
            raise FaceCompareError('The OpenCV worker returned an invalid comparison.', 503)
        finally:
            self.lock.release()


def worker(model_dir, photos):
    import cv2
    import numpy as np

    cv2.setNumThreads(2)
    detector = cv2.FaceDetectorYN.create(str(model_dir / MODEL_NAMES[0]), '', (320, 320))
    recognizer = cv2.FaceRecognizerSF.create(str(model_dir / MODEL_NAMES[1]), '')
    embeddings = []
    for index, photo in enumerate(photos, 1):
        encoded = np.frombuffer(base64.b64decode(photo, validate=True), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        detector.setInputSize((image.shape[1], image.shape[0]))
        _, faces = detector.detect(image)
        if faces is None or len(faces) != 1:
            return {'photo': index, 'faces': 'none' if faces is None or not len(faces) else 'multiple'}
        aligned = recognizer.alignCrop(image, faces[0])
        embeddings.append(recognizer.feature(aligned).copy())
    score = recognizer.match(*embeddings, cv2.FaceRecognizerSF_FR_COSINE)
    return {'similarity': score}


if __name__ == '__main__':
    import sys

    print(json.dumps(worker(Path(sys.argv[1]), json.load(sys.stdin)), allow_nan=False))
