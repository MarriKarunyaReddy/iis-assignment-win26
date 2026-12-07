"""Grasp stability, carton wall compliance, moisture effect, and wrench mapping (E12-E15)."""
import numpy as np
from kinematics_solver import compute_jacobian, solve_elbow_up_ik

G_ACCEL = 9.81
CARTON_MASS = 1.06
CARTON_WIDTH = 0.08
MU_STATIC_DRY = 0.35
MU_STATIC_WET = 0.18
WALL_STIFFNESS = 800.0
MAX_INDENTATION = 0.030
LIFT_ACCEL = 2.0


def min_normal_force(mu, ay=LIFT_ACCEL):
    return (CARTON_MASS * (G_ACCEL + ay)) / (2.0 * mu)


def run_grasping_checks():
    # E12
    f_req_up = CARTON_MASS * (G_ACCEL + LIFT_ACCEL)
    fn_lo = min_normal_force(MU_STATIC_DRY, LIFT_ACCEL)
    print(f"[E12] Upward force demand m*(g+a_y) = {f_req_up:.3f} N -> Fn_min = {fn_lo:.2f} N/finger")

    # E13
    fn_hi = WALL_STIFFNESS * MAX_INDENTATION
    d_lo = fn_lo / WALL_STIFFNESS
    gap_narrow = (CARTON_WIDTH - 2.0 * MAX_INDENTATION) * 1000.0
    gap_wide = (CARTON_WIDTH - 2.0 * d_lo) * 1000.0
    print(f"[E13] Force corridor: [{fn_lo:.2f}, {fn_hi:.2f}] N")
    print(f"      Indentation per wall: [{d_lo*1000:.2f}, {MAX_INDENTATION*1000:.1f}] mm")
    print(f"      Finger gap window: [{gap_narrow:.1f}, {gap_wide:.1f}] mm")

    # E14
    fn_wet = min_normal_force(MU_STATIC_WET, LIFT_ACCEL)
    indent_wet_mm = (fn_wet / WALL_STIFFNESS) * 1000.0
    fn_wet_static = (CARTON_MASS * G_ACCEL) / (2.0 * MU_STATIC_WET)
    mu_min_needed = f_req_up / (2.0 * fn_hi)
    print(f"[E14] Wet Fn_min = {fn_wet:.2f} N -> wall indentation = {indent_wet_mm:.1f} mm (> 30 mm)")
    print(f"      Even static hold needs {fn_wet_static:.2f} N (> {fn_hi:.1f} N); min mu for lift = {mu_min_needed:.3f}")

    # E15
    q_grasp, _ = solve_elbow_up_ik(0.55, [1.48, 0.82], phi_goal=0.0)
    J_grasp = compute_jacobian(q_grasp)
    f_payload = np.array([0.0, -CARTON_MASS * G_ACCEL, 0.0])
    delta_tau = -J_grasp.T @ f_payload
    print("[E15] Payload torque increment delta_tau = -J^T f_ext [N*m]:", np.round(delta_tau, 3))


if __name__ == "__main__":
    run_grasping_checks()
