def f(x, y):
    return (-3 * y * x + 8 * y - x**2) / (x**2 - 5 * x + 6)

def exact_sol(x):
    return (-(1/4) * x**4 + (2/3) * x**3 + 12) / ((x - 2)**2 * (x - 3))

def euler(f, x0, y0, h, x_end):
    x_vals, y_vals = [x0], [y0]
    x, y = x0, y0
    while x < x_end - 1e-9:
        y += h * f(x, y)
        x += h
        x_vals.append(x)
        y_vals.append(y)
    return x_vals, y_vals

def improved_euler(f, x0, y0, h, x_end):
    x_vals, y_vals = [x0], [y0]
    x, y = x0, y0
    while x < x_end - 1e-9:
        k1 = f(x, y)
        k2 = f(x + h, y + h * k1)
        y += (h / 2) * (k1 + k2)
        x += h
        x_vals.append(x)
        y_vals.append(y)
    return x_vals, y_vals

def rk4(f, x0, y0, h, x_end):
    x_vals, y_vals = [x0], [y0]
    x, y = x0, y0
    while x < x_end - 1e-9:
        k1 = f(x, y)
        k2 = f(x + h / 2, y + h / 2 * k1)
        k3 = f(x + h / 2, y + h / 2 * k2)
        k4 = f(x + h, y + h * k3)
        y += (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        x += h
        x_vals.append(x)
        y_vals.append(y)
    return x_vals, y_vals

x0, y0 = 0.0, -1.0
h = 0.1
x_end = 1.0

xe, ye = euler(f, x0, y0, h, x_end)
xi, yi = improved_euler(f, x0, y0, h, x_end)
xr, yr = rk4(f, x0, y0, h, x_end)

print(f"{'x':>4} | {'Точное':>10} | {'Эйлер':>10} | {'Улучш. Эйлер':>14} | {'Рунге-Кутта 4':>15}")
print("-" * 65)
for i in range(len(xe)):
    ex = exact_sol(xe[i])
    print(f"{xe[i]:4.1f} | {ex:10.6f} | {ye[i]:10.6f} | {yi[i]:14.6f} | {yr[i]:15.6f}")