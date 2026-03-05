"""
Multi-Object Tracker — Manages Multiple Kalman Filters Simultaneously
=====================================================================
Maintains a dictionary of KalmanFilter2D instances keyed by track ID.
Automatically creates new filters when new IDs appear, updates existing
ones, and removes stale tracks that haven't been updated for too long.

Features:
    - Automatic filter lifecycle management (create/update/remove)
    - Per-track age and hit counter for reliability scoring
    - Bulk predict/update with a single call
    - Configurable stale track removal (max_age)
    - Dictionary-style access to individual tracks

Author: ByIbos
License: MIT
"""

import numpy as np
from hawkeye.kalman_filter import KalmanFilter2D


class TrackedObject:
    """
    Wrapper around a single KalmanFilter2D with metadata.

    Attributes:
        track_id: Unique identifier for this track.
        kf: The KalmanFilter2D instance.
        age: Number of frames since this track was created.
        hits: Number of frames this track has been updated with a measurement.
        time_since_update: Frames since last measurement update.
    """

    def __init__(self, track_id, x, y, dt=1/30, process_noise=1.0):
        self.track_id = track_id
        self.kf = KalmanFilter2D(dt=dt, process_noise=process_noise)
        self.kf.init_state(x, y)
        self.age = 0
        self.hits = 1
        self.time_since_update = 0

    @property
    def position(self):
        """Current filtered position (x, y)."""
        return self.kf.position

    @property
    def speed(self):
        """Current estimated speed (pixels/sec)."""
        return self.kf.speed

    @property
    def is_confirmed(self):
        """Track is considered confirmed after 3+ hits."""
        return self.hits >= 3


class MultiTracker:
    """
    Multi-object tracker using independent Kalman filters per target.

    Automatically manages the lifecycle of KalmanFilter2D instances:
    new IDs get a fresh filter, existing IDs get updated, and stale
    tracks are removed after `max_age` frames without a measurement.

    Args:
        dt: Time step between frames (default: 1/30 for 30 FPS).
        process_noise: Kalman filter process noise scaling.
        max_age: Maximum frames a track can survive without update
            before being removed (default: 30).

    Example:
        >>> tracker = MultiTracker(dt=1/30, max_age=30)
        >>> # Each frame, pass all detections:
        >>> detections = {1: (100, 200), 2: (300, 400)}  # {id: (cx, cy)}
        >>> results = tracker.update(detections)
        >>> for tid, info in results.items():
        ...     print(f"Track {tid}: pos={info['position']}, speed={info['speed']:.1f}")
    """

    def __init__(self, dt=1/30, process_noise=1.0, max_age=30):
        self.dt = dt
        self.process_noise = process_noise
        self.max_age = max_age
        self.tracks = {}  # {track_id: TrackedObject}

    def predict_all(self):
        """
        Run prediction step for all active tracks.

        Should be called once per frame before `update()`.

        Returns:
            dict: {track_id: (predicted_x, predicted_y)} for all tracks.
        """
        predictions = {}
        for tid, track in self.tracks.items():
            px, py = track.kf.predict()
            track.age += 1
            track.time_since_update += 1
            predictions[tid] = (px, py)
        return predictions

    def update(self, detections):
        """
        Update all tracks with current frame detections.

        Automatically creates new filters for unseen IDs, updates
        existing ones, and increments stale counters for missing IDs.

        Args:
            detections: Dictionary of {track_id: (center_x, center_y)}.
                Only include IDs that were detected this frame.

        Returns:
            dict: {track_id: {'position': (x,y), 'speed': float,
                   'predicted': bool, 'confirmed': bool}}
                for all active (non-stale) tracks.
        """
        # Predict first
        self.predict_all()

        # Update existing or create new
        for tid, (cx, cy) in detections.items():
            if tid in self.tracks:
                track = self.tracks[tid]
                track.kf.update(cx, cy)
                track.hits += 1
                track.time_since_update = 0
            else:
                self.tracks[tid] = TrackedObject(
                    tid, cx, cy, self.dt, self.process_noise
                )

        # Remove stale tracks
        self._remove_stale()

        # Build results
        results = {}
        for tid, track in self.tracks.items():
            results[tid] = {
                'position': track.position,
                'speed': track.speed,
                'predicted': track.time_since_update > 0,
                'confirmed': track.is_confirmed,
                'age': track.age,
                'hits': track.hits,
            }
        return results

    def _remove_stale(self):
        """Remove tracks that haven't been updated for max_age frames."""
        stale_ids = [
            tid for tid, track in self.tracks.items()
            if track.time_since_update > self.max_age
        ]
        for tid in stale_ids:
            del self.tracks[tid]

    def get_track(self, track_id):
        """
        Get a specific TrackedObject by ID.

        Args:
            track_id: The track identifier.

        Returns:
            TrackedObject or None if not found.
        """
        return self.tracks.get(track_id)

    def active_count(self):
        """Return the number of currently active tracks."""
        return len(self.tracks)

    def confirmed_ids(self):
        """Return list of track IDs that have been confirmed (3+ hits)."""
        return [tid for tid, t in self.tracks.items() if t.is_confirmed]

    def reset(self):
        """Clear all tracks."""
        self.tracks.clear()
