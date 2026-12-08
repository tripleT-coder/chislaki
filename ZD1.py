import numpy as np
a = [0, -5, -5, -9, 1]
b = [8, 22, -11, -15, 7]
c = [4, 8, 1, 1, 0]
d = [48, 125, -43, 18, -23]
n = len(d)

alpha, beta = np.zeros(n), np.zeros(n)
alpha[0] = -c[0] / b[0]
beta[0] = d[0] / b[0]
for i in range(1, n):
    den = b[i] + a[i] * alpha[i - 1]
    alpha[i] = -c[i] / den
    beta[i] = (d[i] - a[i] * beta[i - 1]) / den

x = np.zeros(n)
x[-1] = beta[-1]
for i in range(n - 2, -1, -1):
    x[i] = alpha[i] * x[i + 1] + beta[i]
print("alpha =", np.round(alpha, 6))
print("beta  =", np.round(beta, 6))
for i in range(n):
    print(f"x{i + 1} = {x[i]:.6f}")