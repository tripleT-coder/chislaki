import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar

def ode(x, y):
    return [y[1], (2 / np.cos(x)**2) * y[0]]

def shoot(s):
    sol = solve_ivp(ode, [0, np.pi/4], [s, 1], t_eval=[np.pi/4], method='RK45')
    return sol.y[0, -1] - 1

res = root_scalar(shoot, bracket=[-1, 1], method='brentq')
s_opt = res.root

x_shoot = np.linspace(0, np.pi/4, 11)
sol_shoot = solve_ivp(ode, [0, np.pi/4], [s_opt, 1], t_eval=x_shoot, method='RK45')
y_shoot = sol_shoot.y[0]

N = 10
h = (np.pi/4) / N
x_fd = np.linspace(0, np.pi/4, N + 1)
q = 2 / np.cos(x_fd)**2

A = np.zeros((N, N))
b = np.zeros(N)

A[0, 0] = -2/h**2 - q[0]
A[0, 1] = 2/h**2
b[0] = 2/h

for i in range(1, N - 1):
    A[i, i-1] = 1/h**2
    A[i, i] = -2/h**2 - q[i]
    A[i, i+1] = 1/h**2
    b[i] = 0

A[N-1, N-2] = 1/h**2
A[N-1, N-1] = -2/h**2 - q[N-1]
b[N-1] = -1/h**2

y_inner = np.linalg.solve(A, b)
y_fd = np.append(y_inner, 1.0)

y_exact = np.tan(x_fd)

print(f"Начальное значение y(0) (метод стрельбы): {s_opt:.6f}\n")
print(f"{'x':>6} | {'Точное':>10} | {'Стрельба':>10} | {'Конеч-разн':>10}")
print("-" * 46)
for i in range(len(x_fd)):
    print(f"{x_fd[i]:6.4f} | {y_exact[i]:10.6f} | {y_shoot[i]:10.6f} | {y_fd[i]:10.6f}")