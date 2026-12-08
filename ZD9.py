import numpy as np

x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
y = np.array([0.0, 1.0, 1.4142, 1.7321, 2.0])
x_star = 2.0

i = np.where(x == x_star)[0][0]
h = x[1] - x[0]

dy = (y[i+1] - y[i-1]) / (2 * h)
ddy = (y[i+1] - 2 * y[i] + y[i-1]) / (h**2)

print(f"Первая производная: {dy:.5f}")
print(f"Вторая производная: {ddy:.5f}")

def f(x):
    return 1 / ((2 * x + 7) * (3 * x + 4))

a = -1.0
b = 1.0
h1 = 0.5
h2 = 0.25

def rect(f, a, b, h):
    n = int(round((b - a) / h))
    x = np.linspace(a, b, n + 1)
    xm = (x[:-1] + x[1:]) / 2
    return h * np.sum(f(xm))

def trap(f, a, b, h):
    n = int(round((b - a) / h))
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return (h / 2) * (y[0] + 2 * np.sum(y[1:-1]) + y[-1])

def simp(f, a, b, h):
    n = int(round((b - a) / h))
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return (h / 3) * (y[0] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-1:2]) + y[-1])

I_rect_1 = rect(f, a, b, h1)
I_rect_2 = rect(f, a, b, h2)
R_rect = (I_rect_2 - I_rect_1) / 3
I_rect_ref = I_rect_2 + R_rect
err_rect = abs(R_rect)

I_trap_1 = trap(f, a, b, h1)
I_trap_2 = trap(f, a, b, h2)
R_trap = (I_trap_2 - I_trap_1) / 3
I_trap_ref = I_trap_2 + R_trap
err_trap = abs(R_trap)

I_simp_1 = simp(f, a, b, h1)
I_simp_2 = simp(f, a, b, h2)
R_simp = (I_simp_2 - I_simp_1) / 15
I_simp_ref = I_simp_2 + R_simp
err_simp = abs(R_simp)

print("Метод прямоугольников (средних):")
print(f"  Значение при h1={h1}: {I_rect_1:.6f}")
print(f"  Значение при h2={h2}: {I_rect_2:.6f}")
print(f"  Уточненное значение по Рунге-Ромбергу: {I_rect_ref:.6f}")
print(f"  Оценка погрешности (3.28): {err_rect:.2e}\n")

print("Метод трапеций:")
print(f"  Значение при h1={h1}: {I_trap_1:.6f}")
print(f"  Значение при h2={h2}: {I_trap_2:.6f}")
print(f"  Уточненное значение по Рунге-Ромбергу: {I_trap_ref:.6f}")
print(f"  Оценка погрешности (3.30): {err_trap:.2e}\n")

print("Метод Симпсона:")
print(f"  Значение при h1={h1}: {I_simp_1:.6f}")
print(f"  Значение при h2={h2}: {I_simp_2:.6f}")
print(f"  Уточненное значение по Рунге-Ромбергу: {I_simp_ref:.6f}")
print(f"  Оценка погрешности (3.33): {err_simp:.2e}")