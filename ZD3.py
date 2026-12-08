import numpy as np

np.set_printoptions(suppress=True)

A = np.array([
    [20,  5,  7,   1],
    [-1, 13,  0,  -7],
    [ 4, -6, 17,   5],
    [-9,  8,  4, -25],
], dtype=float)
b = np.array([-117, -1, 49, -21], dtype=float)
n = len(b)
eps = 0.01

B = -A / np.diag(A).reshape(-1, 1)
np.fill_diagonal(B, 0)
c = b / np.diag(A)


def simple_iteration(B, c, eps):
    x = c.copy()
    k = 0
    while True:
        x_new = B @ x + c
        k += 1
        if np.max(np.abs(x_new - x)) < eps:
            return x_new, k
        x = x_new


def seidel(B, c, eps):
    x = c.copy()
    k = 0
    while True:
        x_new = x.copy()
        for i in range(n):
            x_new[i] = B[i] @ x_new + c[i]
        k += 1
        if np.max(np.abs(x_new - x)) < eps:
            return x_new, k
        x = x_new


x1, k1 = simple_iteration(B, c, eps)
x2, k2 = seidel(B, c, eps)
print("Метод простых итераций: x =", np.round(x1, 4), ", итераций:", k1)
print("Метод Зейделя:          x =", np.round(x2, 4), ", итераций:", k2)