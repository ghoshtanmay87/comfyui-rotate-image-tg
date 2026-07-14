import numpy as np
import torch

from rotate_face_node import estimate_face_angle, rotate_image_with_padding


def test_estimate_face_angle_and_rotation():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    image[:, 80:120] = 255
    image[80:120, 90:110] = 0

    angle = estimate_face_angle(image, None)
    assert isinstance(angle, float)

    rotated = rotate_image_with_padding(image, angle)
    assert isinstance(rotated, torch.Tensor)
    assert rotated.shape[0] > 0
    assert rotated.shape[1] > 0
    assert rotated.shape[2] == 3


def test_estimate_face_angle_detects_slanted_structure():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    for i in range(200):
        x = int(round(i * 0.7))
        image[max(0, min(199, i)), max(0, min(199, x))] = 255

    angle = estimate_face_angle(image, None)
    assert abs(angle) > 0.1


def test_estimate_face_angle_accepts_nested_dwpose_payload():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    payload = [
        {
            "people": [
                {
                    "pose_keypoints_2d": [
                        100.0, 100.0, 1.0,
                        120.0, 95.0, 1.0,
                        140.0, 110.0, 1.0,
                        160.0, 125.0, 1.0,
                        180.0, 140.0, 1.0,
                        200.0, 155.0, 1.0,
                        220.0, 170.0, 1.0,
                        240.0, 185.0, 1.0,
                        260.0, 200.0, 1.0,
                        280.0, 215.0, 1.0,
                        300.0, 230.0, 1.0,
                        320.0, 245.0, 1.0,
                        340.0, 260.0, 1.0,
                        360.0, 275.0, 1.0,
                        380.0, 290.0, 1.0,
                        400.0, 305.0, 1.0,
                        420.0, 320.0, 1.0,
                    ]
                }
            ]
        }
    ]

    angle = estimate_face_angle(image, None, payload)
    assert abs(angle) > 0.1
