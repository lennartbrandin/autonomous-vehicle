import numpy as np


def compute_trajectory(angle_deg: float, speed: float, time_horizon: float, wheelbase: float):
    """Compute a 2D (x,y) trajectory for a commanded steering angle using a bicycle model.

    angle_deg: steering angle in degrees
    speed: longitudinal speed in m/s
    time_horizon: seconds to project forward
    wheelbase: vehicle wheelbase in meters
    Returns: np.ndarray shape (N,2) with columns [x, y]
    """
    num_steps = int(time_horizon * speed * 2)
    if num_steps <= 0:
        return np.zeros((0, 2), dtype=float)

    t_values = np.arange(num_steps) / 10.0

    if abs(angle_deg) <= 1e-6:
        x_vals = speed * t_values
        y_vals = np.zeros_like(t_values)
    else:
        steering_angle_rad = np.deg2rad(angle_deg)
        radius = wheelbase / np.tan(steering_angle_rad)
        theta_values = (speed / radius) * t_values
        x_vals = radius * np.sin(theta_values)
        y_vals = radius * (1.0 - np.cos(theta_values))

    return np.column_stack((x_vals, y_vals))
