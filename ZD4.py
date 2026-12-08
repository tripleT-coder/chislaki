import numpy as np

np.set_printoptions(suppress=True, precision=4)

A = np.array([
    [ 0, -7,  7],
    [-7, -9, -5],
    [ 7, -5, -1],
], dtype=float)
n = len(A)
eps = 1

def off_norm(A):
    return np.sqrt(np.sum(A ** 2) - np.sum(np.diag(A) ** 2))


A_k = A.copy()
V = np.eye(n)
k = 0
while off_norm(A_k) >= eps:
    B = np.abs(A_k - np.diag(np.diag(A_k)))
    i, j = np.unravel_index(np.argmax(B), B.shape)
    phi = 0.5 * np.arctan2(2 * A_k[i, j], A_k[i, i] - A_k[j, j])
    c, s = np.cos(phi), np.sin(phi)
    U = np.eye(n)
    U[i, i] = U[j, j] = c
    U[i, j] = -s
    U[j, i] = s
    A_k = U.T @ A_k @ U
    V = V @ U
    k += 1
    print(f"Итерация {k}: a[{i + 1}{j + 1}], φ = {phi:.4f}, t(A) = {off_norm(A_k):.4f}")

lam = np.diag(A_k)

print("\nСобственные значения:", lam)
for m in range(n):
    print(f"h{m + 1} =", V[:, m])