import numpy as np

x = np.array([0.1, 0.5, 0.9, 1.3, 1.7])
y = np.array([-2.3026, -0.69315, -0.10536, 0.26236, 0.53063])
x_star = 0.8
n = len(x) - 1

h = np.diff(x)

A = np.zeros((n - 1, n - 1))
d = np.zeros(n - 1)

for i in range(1, n):
    mu = h[i-1] / (h[i-1] + h[i])
    lam = h[i] / (h[i-1] + h[i])
    
    if i > 1:
        A[i-1, i-2] = mu
    A[i-1, i-1] = 2.0
    if i < n - 1:
        A[i-1, i] = lam
        
    d[i-1] = 6.0 / (h[i-1] + h[i]) * ((y[i+1] - y[i]) / h[i] - (y[i] - y[i-1]) / h[i-1])

M = np.zeros(n + 1)
M[1:n] = np.linalg.solve(A, d)

for i in range(1, n + 1):
    if x[i-1] <= x_star <= x[i]:
        idx = i
        break

h_i = h[idx-1]
term1 = (M[idx-1] / (6 * h_i)) * (x[idx] - x_star)**3
term2 = (M[idx] / (6 * h_i)) * (x_star - x[idx-1])**3
term3 = (y[idx-1] - M[idx-1] * h_i**2 / 6) * (x[idx] - x_star) / h_i
term4 = (y[idx] - M[idx] * h_i**2 / 6) * (x_star - x[idx-1]) / h_i

result = term1 + term2 + term3 + term4
print(f"{result:.5f}")

import matplotlib.pyplot as plt

x = np.array([0.1, 0.5, 0.9, 1.3, 1.7, 2.1])
y = np.array([-2.3026, -0.69315, -0.10536, 0.26236, 0.53063, 0.74194])
n = len(x)

Sx = np.sum(x)
Sx2 = np.sum(x**2)
Sx3 = np.sum(x**3)
Sx4 = np.sum(x**4)
Sy = np.sum(y)
Sxy = np.sum(x * y)
Sx2y = np.sum(x**2 * y)

A1 = np.array([[n, Sx], [Sx, Sx2]])
B1 = np.array([Sy, Sxy])
a_lin = np.linalg.solve(A1, B1)

P1 = lambda x_val: a_lin[0] + a_lin[1] * x_val
Phi1 = np.sum((P1(x) - y)**2)

A2 = np.array([[n, Sx, Sx2], [Sx, Sx2, Sx3], [Sx2, Sx3, Sx4]])
B2 = np.array([Sy, Sxy, Sx2y])
a_quad = np.linalg.solve(A2, B2)

P2 = lambda x_val: a_quad[0] + a_quad[1] * x_val + a_quad[2] * x_val**2
Phi2 = np.sum((P2(x) - y)**2)

print(f"а) Многочлен 1-й степени: P1(x) = {a_lin[0]:.5f} + {a_lin[1]:.5f} * x")
print(f"   Сумма квадратов ошибок Ф1 = {Phi1:.6e}\n")
print(f"б) Многочлен 2-й степени: P2(x) = {a_quad[0]:.5f} + {a_quad[1]:.5f} * x + {a_quad[2]:.5f} * x^2")
print(f"   Сумма квадратов ошибок Ф2 = {Phi2:.6e}")

x_plot = np.linspace(0, 2.2, 200)

plt.figure(figsize=(8, 5))
plt.scatter(x, y, color='black', label='Исходные данные', zorder=5)
plt.plot(x_plot, P1(x_plot), 'r-', label=f'P1(x), Ф={Phi1:.4e}')
plt.plot(x_plot, P2(x_plot), 'b--', label=f'P2(x), Ф={Phi2:.4e}')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Аппроксимация методом наименьших квадратов')
plt.legend()
plt.grid(True)
plt.show()