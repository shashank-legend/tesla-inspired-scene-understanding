"""Module 3 - Per-object Kalman filter in road coordinates.

Raw monocular positions jitter. A constant-velocity Kalman filter smooths them and,
crucially, gives us each object's VELOCITY relative to the ego car - which is what
time-to-collision and trajectory prediction need.

State: [x, z, vx, vz]

Outlier gating: monocular depth occasionally jumps (a box merges with its neighbour, a
bonnet reflection...). A measurement whose Mahalanobis distance exceeds GATE is not trusted
at face value - its noise is inflated so it only nudges the state - unless it persists for
MAX_REJECT frames in a row, which means the object really did move and the filter re-acquires.
"""
import numpy as np

GATE = 9.21          # chi-square, 2 d.o.f., 99 %
MAX_REJECT = 3       # consecutive gated frames before we trust the measurement again


class KalmanTrack:
    def __init__(self, x: float, z: float, t: float):
        self.s = np.array([x, z, 0.0, 0.0])
        self.P = np.diag([1.0, 4.0, 10.0, 10.0])
        self.t = t
        self.hits = 1
        self.rejected = 0

    def update(self, x: float, z: float, t: float, meas_conf: float = 1.0):
        dt = float(np.clip(t - self.t, 1e-3, 1.0))
        self.t = t

        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        q = 2.0  # process noise (how fast objects can accelerate, m/s^2)
        G = np.array([[0.5 * dt**2, 0], [0, 0.5 * dt**2], [dt, 0], [0, dt]])
        Q = G @ G.T * q**2

        # predict
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + Q

        # measurement noise grows with distance (monocular depth error ~ z^2)
        zdist = max(self.s[1], 1.0)
        r_z = (0.05 * zdist) ** 2 / max(meas_conf, 0.2) + 0.25
        r_x = (0.02 * zdist) ** 2 + 0.05
        R = np.diag([r_x, r_z])
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)

        y = np.array([x, z]) - H @ self.s
        S = H @ self.P @ H.T + R
        d2 = float(y @ np.linalg.solve(S, y))
        if self.hits >= 4 and d2 > GATE and self.rejected < MAX_REJECT:
            self.rejected += 1
            R = R * (d2 / GATE) ** 2          # soft gate: treat the outlier as very noisy
            S = H @ self.P @ H.T + R
        else:
            self.rejected = 0
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P
        self.hits += 1

    @property
    def pos(self):
        return float(self.s[0]), float(self.s[1])

    @property
    def vel(self):
        # ignore velocity until the filter has seen a few frames
        if self.hits < 4:
            return 0.0, 0.0
        return float(self.s[2]), float(self.s[3])
