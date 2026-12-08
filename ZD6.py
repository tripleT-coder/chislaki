
import numpy as np
import matplotlib.pyplot as plt

def f(x):
    x1, x2 = x
    return np.array([
        x1 - np.cos(x2) - 1,
        x2 - np.log10(x1 + 1) - 2
    ])

def J(x):
    x1, x2 = x
    return np.array([
        [1, np.sin(x2)],
        [-1 / ((x1 + 1) * np.log(10)), 1]
    ])

x1 = np.linspace(0, 2, 500)

plt.plot(x1, np.arccos(x1 - 1), label='x2 = arccos(x1 - 1)')
plt.plot(x1, 2 + np.log10(x1 + 1), label='x2 = 2 + lg(x1 + 1)')
plt.grid()
plt.xlabel('x1')
plt.ylabel('x2')
plt.legend()
plt.show()

x = np.array([0.5, 2.2])
eps = 1e-10
n = 0

while True:
    dx = np.linalg.solve(J(x), -f(x))
    x = x + dx
    n += 1

    print(f'Итерация {n}: x1 = {x[0]:.12f}, x2 = {x[1]:.12f}')

    if np.max(np.abs(dx)) < eps:
        break

print('\nРезультат:')
print(f'x1 = {x[0]:.12f}')
print(f'x2 = {x[1]:.12f}')
print(f'f1 = {f(x)[0]:.12e}')
print(f'f2 = {f(x)[1]:.12e}')
print(f'Количество итераций: {n}')