"""Kinematics, Jacobian velocity mapping, and base compensation (E5-E8)."""
import numpy as np

# Robot & environment constants (SI units)
LINK_1, LINK_2, GRIP_LEN = 0.45, 0.40, 0.12
BASE_SHOULDER_DX, BASE_SHOULDER_DY = 0.15, 0.45
WHEEL_RADIUS = 0.10
X_BASE_INIT = 0.30
CARTON_POS_E6 = np.array([1.48, 0.82])
CARTON_POS_E8 = np.array([1.67, 0.45])


def compute_tcp_pose(x_base, joint_angles):
    """Return [x_tcp, y_tcp, phi_g] from base x and joint angles [q1, q2, q3]."""
    q1, q2, q3 = joint_angles
    phi_g = q1 + q2 + q3
    x_shoulder = x_base + BASE_SHOULDER_DX
    y_shoulder = BASE_SHOULDER_DY

    x_tcp = (
        x_shoulder
        + LINK_1 * np.cos(q1)
        + LINK_2 * np.cos(q1 + q2)
        + GRIP_LEN * np.cos(phi_g)
    )
    y_tcp = (
        y_shoulder
        + LINK_1 * np.sin(q1)
        + LINK_2 * np.sin(q1 + q2)
        + GRIP_LEN * np.sin(phi_g)
    )
    return np.array([x_tcp, y_tcp, phi_g])


def compute_jacobian(joint_angles):
    """Return 3x3 analytical Jacobian d[x_tcp, y_tcp, phi_g]/d[q1, q2, q3]."""
    q1, q2, q3 = joint_angles
    s1, s12, s123 = np.sin(q1), np.sin(q1 + q2), np.sin(q1 + q2 + q3)
    c1, c12, c123 = np.cos(q1), np.cos(q1 + q2), np.cos(q1 + q2 + q3)

    return np.array([
        [-LINK_1 * s1 - LINK_2 * s12 - GRIP_LEN * s123, -LINK_2 * s12 - GRIP_LEN * s123, -GRIP_LEN * s123],
        [ LINK_1 * c1 + LINK_2 * c12 + GRIP_LEN * c123,  LINK_2 * c12 + GRIP_LEN * c123,  GRIP_LEN * c123],
        [1.0, 1.0, 1.0],
    ])


def solve_elbow_up_ik(x_base, tcp_goal, phi_goal=0.0):
    """Solve planar elbow-up (q2 < 0) IK for a given TCP goal and gripper angle."""
    x_wrist_goal = tcp_goal[0] - GRIP_LEN * np.cos(phi_goal)
    y_wrist_goal = tcp_goal[1] - GRIP_LEN * np.sin(phi_goal)

    dx = x_wrist_goal - (x_base + BASE_SHOULDER_DX)
    dy = y_wrist_goal - BASE_SHOULDER_DY
    reach_dist = np.hypot(dx, dy)

    if reach_dist > (LINK_1 + LINK_2) or reach_dist < abs(LINK_1 - LINK_2):
        return None, reach_dist

    c2 = (reach_dist**2 - LINK_1**2 - LINK_2**2) / (2.0 * LINK_1 * LINK_2)
    q2 = -np.arccos(np.clip(c2, -1.0, 1.0))
    q1 = np.arctan2(dy, dx) - np.arctan2(
        LINK_2 * np.sin(q2), LINK_1 + LINK_2 * np.cos(q2)
    )
    q3 = phi_goal - q1 - q2
    return np.array([q1, q2, q3]), reach_dist


def run_kinematics_checks():
    # E5
    tcp_zero = compute_tcp_pose(X_BASE_INIT, [0.0, 0.0, 0.0])
    print(f"[E5] Initial stretched TCP: x={tcp_zero[0]:.2f} m, y={tcp_zero[1]:.2f} m, phi={np.degrees(tcp_zero[2]):.1f} deg")

    # E6
    _, d_blocked = solve_elbow_up_ik(X_BASE_INIT, CARTON_POS_E6, phi_goal=0.0)
    print(f"[E6] Base at {X_BASE_INIT:.2f} m -> wrist distance {d_blocked:.4f} m vs max {LINK_1 + LINK_2:.2f} m (unreachable)")

    x_base_e6 = 0.55
    q_sol, d_ok = solve_elbow_up_ik(x_base_e6, CARTON_POS_E6, phi_goal=0.0)
    fk_verify = compute_tcp_pose(x_base_e6, q_sol)
    print(f"[E6] Base at {x_base_e6:.2f} m -> distance {d_ok:.4f} m, q_deg={np.round(np.degrees(q_sol), 3)}")
    print(f"     FK check -> ({fk_verify[0]:.4f}, {fk_verify[1]:.4f}, {np.degrees(fk_verify[2]):.2f} deg)")

    # E7
    J_mat = compute_jacobian(q_sol)
    v_cart = np.array([0.15, 0.0, 0.0])
    q_rates = np.linalg.solve(J_mat, v_cart)
    print("[E7] Jacobian at E6 pose:\n", np.round(J_mat, 4))
    print(f"     det(J) = {np.linalg.det(J_mat):.5f}")
    print(f"     q_dot [rad/s] = {np.round(q_rates, 4)} | [deg/s] = {np.round(np.degrees(q_rates), 2)}")

    # E8
    J_sing = compute_jacobian([0.0, 0.0, 0.0])
    print(f"[E8] Stretched singularity det(J) = {np.linalg.det(J_sing):.4f}, rank(J) = {np.linalg.matrix_rank(J_sing)}")

    q2_set = np.radians(-45.0)
    q1_set = np.arctan2(-LINK_2 * np.sin(q2_set), LINK_1 + LINK_2 * np.cos(q2_set))
    q3_set = -(q1_set + q2_set)
    x_wrist_target = CARTON_POS_E8[0] - GRIP_LEN
    x_span = LINK_1 * np.cos(q1_set) + LINK_2 * np.cos(q1_set + q2_set)
    x_base_target = (x_wrist_target - x_span) - BASE_SHOULDER_DX
    base_shift = x_base_target - X_BASE_INIT
    wheel_angle = base_shift / WHEEL_RADIUS

    print(f"[E8] Elbow -45 deg pose: q_deg={np.round(np.degrees([q1_set, q2_set, q3_set]), 2)}")
    print(f"     Target base x = {x_base_target:.4f} m, shift dx = {base_shift:.4f} m")
    print(f"     Wheel angle d_phi_w = {wheel_angle:.4f} rad ({np.degrees(wheel_angle):.2f} deg)")


if __name__ == "__main__":
    run_kinematics_checks()
