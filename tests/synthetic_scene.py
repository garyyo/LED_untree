"""Seeded camera fixtures. Units: scene metres, image pixels, uint8 BGR.

This is an illustrative image-formation model, not a fitted model of the user's
camera. Ground truth comes from geometry, never from the detector/reconstructor.
"""
from dataclasses import dataclass
import math
import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Camera:
    width: int = 480
    height: int = 360
    focal: float = 900.0
    distance: float = 12.0

    @property
    def center(self):
        return self.width / 2, self.height / 2

    @property
    def scale(self):
        return self.focal / self.distance

    def project(self, points, angle):
        theta = math.radians(angle)
        # A rigid rotation about the vertical pole, followed by a pinhole camera.
        rotation = np.array([[math.cos(theta), 0, math.sin(theta)],
                             [0, 1, 0], [-math.sin(theta), 0, math.cos(theta)]])
        rotated = np.asarray(points) @ rotation.T
        depth = rotated[:, 2] + self.distance
        if np.any(depth <= 0):
            raise ValueError('Point is behind the camera')
        u = self.center[0] + self.focal * rotated[:, 0] / depth
        v = self.center[1] - self.focal * rotated[:, 1] / depth
        return np.column_stack((u, v))


def layout(seed=17, count=24):
    """Irregular tapered 3D spiral with reproducible placement jitter."""
    rng = np.random.default_rng(seed)
    y = np.linspace(-0.8, 0.8, count)
    theta = np.arange(count) * 2.39996 + rng.normal(0, .07, count)
    radius = .6 * (1 - .7 * (y + .8) / 1.6)
    radius *= rng.uniform(.85, 1.1, count)
    return np.column_stack((radius * np.cos(theta), y, radius * np.sin(theta)))


class Scene:
    def __init__(self, seed=17, count=24, camera=None):
        self.seed = seed
        self.points = layout(seed, count)
        self.camera = camera or Camera()
        self.yy, self.xx = np.mgrid[:self.camera.height, :self.camera.width]

    def background(self, angle):
        rng = np.random.default_rng(self.seed)
        # Dim room: coloured texture, illumination gradient, a pole and wires.
        base = 12 + 14 * self.yy / self.camera.height + 3 * np.sin(self.xx / 38)
        texture = rng.normal(0, 2, base.shape)
        gray = np.clip(base + texture, 0, 255).astype('float32')
        image = np.stack((gray*.9, gray, gray*1.1), axis=2)
        points = self.camera.project(self.points, angle)
        cv.line(image, (int(self.camera.center[0]), 105),
                (int(self.camera.center[0]), 270), (28, 30, 34), 3)
        for i, point in enumerate(points):
            pixel = tuple(np.rint(point).astype(int))
            cv.circle(image, pixel, 2, (32, 34, 36), -1)
            if i:
                cv.line(image, tuple(np.rint(points[i-1]).astype(int)), pixel, (23, 26, 28), 1)
        # Static bright room detail: subtraction should eliminate it.
        cv.rectangle(image, (25, 30), (60, 70), (150, 160, 170), -1)
        return image

    def spot(self, center, amplitude=170, sigma=1.5):
        u, v = center
        r2 = (self.xx-u)**2 + (self.yy-v)**2
        # Sharp emitter plus broad, weak optical halo, at a subpixel center.
        core = np.exp(-r2 / (2*sigma*sigma))
        halo = .06 * np.exp(-r2 / (2*(sigma*3)**2))
        return amplitude * (core + halo)

    def pair(self, index, angle, *, noise=2, shot=0.25, amplitude=170,
             sigma=1.5, exposure=1.0, occluded=False, half_occluded=False,
             hot_pixels=0, reflection=None):
        """Independent sensor noise in each exposure; occlusion blocks LED light.

        reflection = (du, dv, relative_amplitude, sigma), relative to the real LED.
        hot_pixels are transient lit-frame defects (harder than fixed defects).
        """
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, index, int(angle*100)]))
        truth = self.camera.project(self.points, angle)[index]
        dark = self.background(angle)
        lit = dark * exposure
        if not occluded:
            emission = self.spot(truth, amplitude, sigma)
            if half_occluded:
                emission = np.where(self.xx < truth[0], 0, emission)
            lit = lit + emission[:, :, None] * np.array([.93, 1, 1])
        if reflection is not None:
            du, dv, fraction, width = reflection
            reflected = self.spot(truth + [du, dv], amplitude*fraction, width)
            lit = lit + reflected[:, :, None]
        images = []
        for source in (dark, lit):
            # Read noise plus signal-dependent shot-noise approximation, then
            # sensor clipping and 8-bit quantization. No detector-derived masks.
            deviation = np.sqrt(noise**2 + shot*np.maximum(source, 0))
            observed = source + rng.normal(size=source.shape)*deviation
            images.append(np.clip(np.rint(observed), 0, 255).astype('uint8'))
        if hot_pixels:
            ys = rng.integers(0, self.camera.height, hot_pixels)
            xs = rng.integers(0, self.camera.width, hot_pixels)
            images[1][ys, xs] = 255
        return images[0], images[1], truth
