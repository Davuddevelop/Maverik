"""
Tests for the pure geometry in vision_tracker.py (no camera, no YOLO needed).

Run:  pytest -v test_vision_tracker.py
"""

import math

import numpy as np
import pytest

from vision_tracker import Detection, compute_offset, focal_length_px, select_target

W, H, HFOV = 640, 480, 70.0


def box_centered_at(cx, cy, half=10):
    return np.array([cx - half, cy - half, cx + half, cy + half], dtype=float)


def test_centered_target_has_zero_offset():
    off = compute_offset(box_centered_at(W / 2, H / 2), W, H, HFOV)
    assert (off.dx, off.dy, off.nx, off.ny, off.yaw_deg, off.pitch_deg) == pytest.approx((0,) * 6)


def test_sign_convention_right_and_down_are_positive():
    off = compute_offset(box_centered_at(W * 0.75, H * 0.75), W, H, HFOV)
    assert off.dx > 0 and off.yaw_deg > 0      # right of center
    assert off.dy > 0 and off.pitch_deg > 0    # below center (image y points down)


def test_normalized_offset_is_plus_minus_one_at_edges():
    assert compute_offset(box_centered_at(W, H / 2), W, H, HFOV).nx == pytest.approx(1.0)
    assert compute_offset(box_centered_at(0, H / 2), W, H, HFOV).nx == pytest.approx(-1.0)


def test_image_edge_maps_to_half_fov():
    # By definition of the pinhole model, the image edge is at HFOV/2.
    off = compute_offset(box_centered_at(W, H / 2), W, H, HFOV)
    assert off.yaw_deg == pytest.approx(HFOV / 2)


def test_focal_length_90deg_fov():
    # tan(45 deg) = 1  ->  f = W/2
    assert focal_length_px(W, 90.0) == pytest.approx(W / 2)


def test_angle_is_nonlinear_in_pixels():
    # Halfway to the edge in pixels is MORE than halfway in angle: atan is
    # concave, so atan(x/2) >= atan(x)/2. Pixels near the center cover more
    # angle each than pixels near the edge.
    off = compute_offset(box_centered_at(W * 0.75, H / 2), W, H, HFOV)
    expected = math.degrees(math.atan(0.5 * math.tan(math.radians(HFOV / 2))))
    assert off.yaw_deg == pytest.approx(expected)
    assert off.yaw_deg > HFOV / 4


def test_select_target_picks_highest_confidence_or_none():
    dets = [Detection("bird", 0.4, box_centered_at(1, 1)), Detection("kite", 0.9, box_centered_at(2, 2))]
    assert select_target(dets).class_name == "kite"
    assert select_target([]) is None
