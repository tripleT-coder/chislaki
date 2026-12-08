import numpy as np

np.set_printoptions(precision=6, suppress=True, linewidth=120)

A = np.array([
    [ 3, -8,  1, -7],
    [ 6,  4,  8,  5],
    [-1,  1, -9, -3],
    [-6,  6,  9, -4],
], dtype=float)
b = np.array([96, -13, -54, 82], dtype=float)
n = len(b)


def gauss_solve(A, b):
    M = np.hstack([A.copy(), b.reshape(-1, 1)])
    det = 1.0
    for k in range(n):
        p = k + np.argmax(np.abs(M[k:, k]))
        if p != k:
            M[[k, p]] = M[[p, k]]
            det = -det
        det *= M[k, k]
        for i in range(k + 1, n):
            M[i, k:] -= M[i, k] / M[k, k] * M[k, k:]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, n] - M[i, i + 1:n] @ x[i + 1:]) / M[i, i]
    return x, det


def gauss_inverse(A):
    M = np.hstack([A.copy(), np.eye(n)])
    for k in range(n):
        p = k + np.argmax(np.abs(M[k:, k]))
        if p != k:
            M[[k, p]] = M[[p, k]]
        M[k] /= M[k, k]
        for i in range(n):
            if i != k:
                M[i] -= M[i, k] * M[k]
    return M[:, n:]


x, det = gauss_solve(A, b)
A_inv = gauss_inverse(A)
print("Решение x =", x)
print("det(A)    =", round(det, 6))
print("Обратная матрица A^-1 =")
print(A_inv)