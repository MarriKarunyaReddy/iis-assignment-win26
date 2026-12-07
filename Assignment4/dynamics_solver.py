"""Simplified planar rigid-body dynamics for base and arm joints (E9-E11)."""
import numpy as np

GRAV = 9.81
MASS_BASE = 25.0
MASS_LINK1, MASS_LINK2, MASS_GRIP = 3.0, 2.0, 0.5
LEN_1, LEN_2, LEN_G = 0.45, 0.40, 0.12
WHEEL_R = 0.10


def base_traction_and_torque(accel_x=0.8):
    total_mass = MASS_BASE + MASS_LINK1 + MASS_LINK2 + MASS_GRIP
    force_x = total_mass * accel_x
    torque_w = force_x * WHEEL_R
    return total_mass, force_x, torque_w


def static_gravity_vector():
    tau_shoulder = GRAV * (
        MASS_LINK1 * LEN_1
        + MASS_LINK2 * (LEN_1 + LEN_2)
        + MASS_GRIP * (LEN_1 + LEN_2 + LEN_G)
    )
    tau_elbow = GRAV * (
        MASS_LINK2 * LEN_2 + MASS_GRIP * (LEN_2 + LEN_G)
    )
    tau_wrist = GRAV * (MASS_GRIP * LEN_G)
    return np.array([tau_shoulder, tau_elbow, tau_wrist])


def elbow_lift_torque(q2_acc=1.5):
    g_vec = static_gravity_vector()
    inertia_22 = MASS_LINK2 * (LEN_2**2) + MASS_GRIP * ((LEN_2 + LEN_G)**2)
    tau_e = inertia_22 * q2_acc + g_vec[1]
    return inertia_22, tau_e


def run_dynamics_checks():
    m_tot, f_w, t_w = base_traction_and_torque(0.8)
    print(f"[E9]  Total mass = {m_tot:.1f} kg | F_wheel = {f_w:.2f} N | tau_w = {t_w:.3f} N*m")

    g_0 = static_gravity_vector()
    print(f"[E10] Gravity torques at q=0: [{g_0[0]:.3f}, {g_0[1]:.3f}, {g_0[2]:.3f}] N*m")

    i22, tau2 = elbow_lift_torque(1.5)
    print(f"[E11] I22 = {i22:.4f} kg*m^2 | Elbow torque tau_2 = {tau2:.3f} N*m")


if __name__ == "__main__":
    run_dynamics_checks()
