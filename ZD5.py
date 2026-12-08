
import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return np.cos(x) + 0.25*x - 0.5

def df(x):
    return -np.sin(x) + 0.25

def simple_iteration(x0, lam, eps=1e-10):
    x = x0
    n = 0
    while True:
        xn = x - lam*f(x)
        n += 1
        if abs(xn - x) < eps:
            return xn, n
        x = xn

def newton(x0, eps=1e-10):
    x = x0
    n = 0
    while True:
        xn = x - f(x)/df(x)
        n += 1
        if abs(xn - x) < eps:
            return xn, n
        x = xn

x = np.linspace(0, 7, 1000)

plt.plot(x, np.cos(x), label='y = cos(x)')
plt.plot(x, 0.5 - 0.25*x, label='y = 0.5 - 0.25x')
plt.axhline(0, color='black', linewidth=0.5)
plt.grid()
plt.legend()
plt.xlabel('x')
plt.ylabel('y')
plt.title('Графическое определение корней')
plt.show()

roots = [(1.4, -0.5), (4.2, 0.5)]

for x0, lam in roots:
    a, na = simple_iteration(x0, lam)
    b, nb = newton(x0)

    print(f'\nНачальное приближение: {x0}')
    print(f'Метод простой итерации: x = {a:.10f}, итераций: {na}')
    print(f'Метод Ньютона: x = {b:.10f}, итераций: {nb}')
    print(f'f(x) = {f(b):.12e}')