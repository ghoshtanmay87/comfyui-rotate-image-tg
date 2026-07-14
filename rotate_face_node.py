import math
from typing import Optional

import numpy as np
import torch

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

# DWPose body keypoint layout (18 points): index 14 = right eye, index 15 = left eye.
REYE_IDX = 14
LEYE_IDX = 15
CONF_MIN = 0.05


def _ensure_numpy_image(image) -> np.ndarray:
    if image is None:
        raise ValueError("image cannot be None")
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy() if image.is_cuda else image.detach().numpy()
    return np.array(image) if not isinstance(image, np.ndarray) else image


def _prepare_image_for_cv(image) -> np.ndarray:
    img = _ensure_numpy_image(image)
    if img.ndim == 2:
        img = img[..., None]
    if img.dtype != np.uint8:
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8) if img.max() <= 1.0 else np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    return img


def _to_comfy_image(img: np.ndarray) -> torch.Tensor:
    if isinstance(img, torch.Tensor):
        return img.float() if img.dtype != torch.float32 else img
    img = img.astype(np.float32) if img.dtype != np.float32 else img
    return torch.from_numpy(np.clip(img / 255.0, 0.0, 1.0))


def _pose_keypoints_for_frame(dwpose_data, frame_index: int = 0) -> Optional[list]:
    """Pull the first detected person's pose_keypoints_2d out of a DWPose POSE_KEYPOINT payload.

    Handles the common shapes: a single dict {"people": [...]}, or a list of such dicts
    (one per frame in a batch) as produced by DWPose detector nodes.
    """
    if dwpose_data is None:
        print("[RotateFaceNode] dwpose input is None — is it connected to a DWPose Estimator node?")
        return None

    entry = dwpose_data
    if isinstance(dwpose_data, (list, tuple)):
        if len(dwpose_data) == 0:
            print("[RotateFaceNode] dwpose input is an empty list.")
            return None
        idx = frame_index if frame_index < len(dwpose_data) else 0
        entry = dwpose_data[idx]

    if not isinstance(entry, dict):
        print(f"[RotateFaceNode] unexpected dwpose entry type: {type(entry)} — expected a dict with a 'people' key.")
        return None

    people = entry.get("people")
    if not people:
        print(f"[RotateFaceNode] no 'people' detected in this frame's dwpose data (keys present: {list(entry.keys())}).")
        return None

    pose = people[0].get("pose_keypoints_2d")
    if not isinstance(pose, (list, tuple)) or len(pose) < (LEYE_IDX + 1) * 3:
        print("[RotateFaceNode] first person has no usable pose_keypoints_2d.")
        return None
    return pose


def eye_plane_angle(pose_keypoints_2d) -> Optional[float]:
    """Angle (degrees) of the line between the two eyes: atan2(leye.y-reye.y, leye.x-reye.x).

    This is also, conveniently, exactly the angle cv2.getRotationMatrix2D needs to level the
    eyes out — no extra offset or sign flip required.
    """
    reye = pose_keypoints_2d[REYE_IDX * 3: REYE_IDX * 3 + 3]
    leye = pose_keypoints_2d[LEYE_IDX * 3: LEYE_IDX * 3 + 3]
    if len(reye) < 3 or len(leye) < 3:
        print("[RotateFaceNode] eye keypoints missing from pose_keypoints_2d array.")
        return None
    if reye[2] < CONF_MIN or leye[2] < CONF_MIN:
        print(f"[RotateFaceNode] low-confidence eyes (reye_conf={reye[2]:.2f}, leye_conf={leye[2]:.2f}) — skipping rotation for this frame.")
        return None
    if (reye[0] == 0 and reye[1] == 0) or (leye[0] == 0 and leye[1] == 0):
        print("[RotateFaceNode] an eye keypoint is at (0,0) — treated as undetected — skipping rotation for this frame.")
        return None

    dx = leye[0] - reye[0]
    dy = leye[1] - reye[1]
    angle = math.degrees(math.atan2(dy, dx))
    return ((angle + 180.0) % 360.0) - 180.0  # normalize to (-180, 180]


def estimate_face_angle(dwpose_data, frame_index: int = 0) -> float:
    """Return the eye-plane correction angle for a frame, or 0.0 if it can't be determined."""
    pose = _pose_keypoints_for_frame(dwpose_data, frame_index)
    if pose is None:
        return 0.0
    angle = eye_plane_angle(pose)
    return 0.0 if angle is None else angle


def rotate_image_with_padding(image, angle_deg: float, fill_value=(0, 0, 0)) -> torch.Tensor:
    """Rotate an image by angle_deg (degrees, CCW-positive per cv2 convention),
    expanding the canvas so no corners are cropped."""
    img = _prepare_image_for_cv(image)
    if cv2 is None:
        raise RuntimeError("opencv-python is required to rotate images (cv2 not available)")

    h, w = img.shape[:2]
    rad = math.radians(angle_deg)
    cos_a, sin_a = abs(math.cos(rad)), abs(math.sin(rad))
    new_w = int(math.ceil(h * sin_a + w * cos_a))
    new_h = int(math.ceil(h * cos_a + w * sin_a))

    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rot_mat[0, 2] += (new_w / 2.0) - w / 2.0
    rot_mat[1, 2] += (new_h / 2.0) - h / 2.0

    out = cv2.warpAffine(img, rot_mat, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=fill_value)
    return _to_comfy_image(out)


def rotate_mask_with_padding(mask, angle_deg: float) -> torch.Tensor:
    """Rotate a single-channel mask by the same angle/canvas-expansion geometry as
    rotate_image_with_padding, so image and mask stay pixel-aligned. The mask's values
    are never read or used to influence the angle — this only moves pixels around."""
    if cv2 is None:
        raise RuntimeError("opencv-python is required to rotate masks (cv2 not available)")

    m = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.array(mask)
    m = m.astype(np.float32)
    if m.ndim == 3:  # squeeze a stray channel dim, e.g. (H,W,1)
        m = m[:, :, 0] if m.shape[2] == 1 else m[0]

    h, w = m.shape[:2]
    rad = math.radians(angle_deg)
    cos_a, sin_a = abs(math.cos(rad)), abs(math.sin(rad))
    new_w = int(math.ceil(h * sin_a + w * cos_a))
    new_h = int(math.ceil(h * cos_a + w * sin_a))

    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rot_mat[0, 2] += (new_w / 2.0) - w / 2.0
    rot_mat[1, 2] += (new_h / 2.0) - h / 2.0

    out = cv2.warpAffine(m, rot_mat, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=0.0)
    return torch.from_numpy(out.astype(np.float32))


def _mask_frame(mask, frame_index: int) -> np.ndarray:
    """Pick the mask for a given batch index; broadcasts a single mask across all frames."""
    m = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.array(mask)
    if m.ndim == 3:  # (batch, H, W)
        idx = frame_index if frame_index < m.shape[0] else 0
        return m[idx]
    return m  # already (H, W)


class RotateFaceNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
            },
            "optional": {
                "angle_offset": ("FLOAT", {"default": 0.0, "min": -90.0, "max": 90.0, "step": 0.1}),
                "rotation_direction": ("FLOAT", {"default": 1.0, "min": -1.0, "max": 1.0, "step": 0.1}),
                "dwpose": ("POSE_KEYPOINT",),
            },
        }

    RETURN_TYPES = ("IMAGE", "ROTATION_INFO", "MASK")
    RETURN_NAMES = ("image", "rotation_info", "mask")
    FUNCTION = "apply"
    CATEGORY = "image/transform"

    def apply(self, image, mask, angle_offset=0.0, rotation_direction=1.0, dwpose=None):
        # NOTE: `mask` is never read to influence the angle calculation — the angle comes
        # purely from DWPose eye keypoints. The mask is only geometrically rotated by that
        # same angle (same canvas expansion as the image) and passed through as an output,
        # so it stays aligned with the rotated image for downstream compositing.
        if image is None:
            raise ValueError("image input is required")
        if rotation_direction == 0.0:
            print("[RotateFaceNode] WARNING: rotation_direction is 0.0, which zeroes out every computed "
                  "angle (angle * 0 = 0) regardless of dwpose data. Set it to 1.0 or -1.0, not 0.0.")

        img_np = _ensure_numpy_image(image)

        if img_np.ndim == 4:
            out_images, out_masks, infos = [], [], []
            for i in range(img_np.shape[0]):
                orig_h, orig_w = img_np[i].shape[:2]
                raw_angle = estimate_face_angle(dwpose, frame_index=i)
                corrected = raw_angle * rotation_direction + angle_offset
                print(f"[RotateFaceNode] frame {i}: eye_angle={raw_angle:.2f} corrected={corrected:.2f}")
                out_images.append(rotate_image_with_padding(img_np[i], corrected))
                out_masks.append(rotate_mask_with_padding(_mask_frame(mask, i), corrected))
                infos.append({"angle": float(corrected), "orig_h": int(orig_h), "orig_w": int(orig_w)})
            return (torch.stack(out_images, dim=0), infos, torch.stack(out_masks, dim=0))

        if img_np.ndim == 3:
            orig_h, orig_w = img_np.shape[:2]
            raw_angle = estimate_face_angle(dwpose, frame_index=0)
            corrected = raw_angle * rotation_direction + angle_offset
            print(f"[RotateFaceNode] single image: eye_angle={raw_angle:.2f} corrected={corrected:.2f}")
            rotated = rotate_image_with_padding(img_np, corrected)
            rotated_mask = rotate_mask_with_padding(_mask_frame(mask, 0), corrected)
            info = [{"angle": float(corrected), "orig_h": int(orig_h), "orig_w": int(orig_w)}]
            return (rotated.unsqueeze(0), info, rotated_mask.unsqueeze(0))

        raise ValueError("Unsupported image shape")


def _rotation_info_for_frame(rotation_info, frame_index: int) -> dict:
    """rotation_info is always a list of per-frame dicts (see RotateFaceNode); pick the
    right one, broadcasting a single-entry list across a larger batch if needed."""
    if isinstance(rotation_info, dict):
        return rotation_info
    if isinstance(rotation_info, (list, tuple)):
        if len(rotation_info) == 0:
            raise ValueError("rotation_info is empty")
        idx = frame_index if frame_index < len(rotation_info) else 0
        return rotation_info[idx]
    raise ValueError(f"Unsupported rotation_info type: {type(rotation_info)}")


def unrotate_and_crop(rotated_image, info: dict) -> torch.Tensor:
    """Reverse rotate_image_with_padding: derotate (re-expanding the canvas exactly like the
    forward rotation does, since the bounding box can shrink below the original size in one
    axis for non-square aspect ratios at steep angles), then center-crop back to (orig_h, orig_w)."""
    angle = info["angle"]
    orig_h, orig_w = int(info["orig_h"]), int(info["orig_w"])

    # Reuse the same expand-safe rotation used going forward. Do NOT assume the current
    # (rotated_image) canvas is already big enough to hold the derotated content — for a
    # portrait image rotated close to 90 degrees, the forward bounding box can be *narrower*
    # in height than the original, so derotating without re-expanding clips real content.
    derotated = rotate_image_with_padding(rotated_image, -angle)  # torch float tensor, HWC, expand-safe
    rh, rw = derotated.shape[0], derotated.shape[1]

    y0 = max(0, (rh - orig_h) // 2)
    x0 = max(0, (rw - orig_w) // 2)
    y1 = min(rh, y0 + orig_h)
    x1 = min(rw, x0 + orig_w)
    cropped = derotated[y0:y1, x0:x1]

    # Guard against off-by-one rounding at the edges so the output is always exactly
    # (orig_h, orig_w), padding with black in the (rare, sub-pixel) case it's short.
    if cropped.shape[0] != orig_h or cropped.shape[1] != orig_w:
        fixed = torch.zeros((orig_h, orig_w, cropped.shape[2]), dtype=cropped.dtype)
        fh, fw = min(orig_h, cropped.shape[0]), min(orig_w, cropped.shape[1])
        fixed[:fh, :fw] = cropped[:fh, :fw]
        cropped = fixed

    return _to_comfy_image(cropped)


class UnrotateAndCropNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "rotation_info": ("ROTATION_INFO",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/transform"

    def apply(self, image, rotation_info):
        if image is None:
            raise ValueError("image input is required")

        img_np = _ensure_numpy_image(image)

        if img_np.ndim == 4:
            outputs = []
            for i in range(img_np.shape[0]):
                info = _rotation_info_for_frame(rotation_info, i)
                outputs.append(unrotate_and_crop(img_np[i], info))
            return (torch.stack(outputs, dim=0),)

        if img_np.ndim == 3:
            info = _rotation_info_for_frame(rotation_info, 0)
            return (unrotate_and_crop(img_np, info).unsqueeze(0),)

        raise ValueError("Unsupported image shape")


NODE_CLASS_MAPPINGS = {
    "RotateFaceNode": RotateFaceNode,
    "UnrotateAndCropNode": UnrotateAndCropNode,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RotateFaceNode": "Rotate Face to Vertical",
    "UnrotateAndCropNode": "Unrotate Face and Crop",
}