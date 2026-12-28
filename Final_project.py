import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

g = 9.81
l = 1.00
alpha = np.pi / 2
omega = 0.0
y = np.array([alpha, omega])

t_0, t_f = 0, 5
h = 0.01
N = int((t_f - t_0) / h)
t = np.linspace(t_0, t_f, N + 1)


def f(t, y):
    return np.array([
        y[1],
        -g * np.sin(y[0])
    ])


# QUESTION 4 ---------------------------------------------------------------------
def newton_method(y, h):
    alpha_n = y[0]
    omega_n = y[1]

    x = np.array([alpha_n, omega_n])

    for k in range(20):
        alpha_n1 = x[0]
        omega_n1 = x[1]

        F = np.array([
            alpha_n1 - alpha_n - h / 2 * (omega_n + omega_n1),
            omega_n1 - omega_n + (g / l) * h / 2
            * (np.sin(alpha_n) + np.sin(alpha_n1))
        ])

        J = np.array([
            [1, -h / 2],
            [(g / l) * h / 2 * np.cos(alpha_n1), 1]
        ])

        J_inv = np.linalg.inv(J)
        delta_x = J_inv @ F
        x = x - delta_x

        if np.linalg.norm(delta_x, ord=np.inf) < 1e-12:
            break

    return x


for n in range(N):
    y = newton_method(y, h)

print("Final angle:", y[0])
print("Final angular velocity:", y[1])

# QUESTION 6 ---------------------------------------------------------------------
