import math

def lagrange(x, x_nodes, y_nodes):
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        term = y_nodes[i]
        for j in range(n):
            if i != j:
                term *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += term
    return result

def newton(x, x_nodes, y_nodes):
    n = len(x_nodes)
    div_diff = [[0.0] * n for _ in range(n)]
    for i in range(n):
        div_diff[i][0] = y_nodes[i]
    for j in range(1, n):
        for i in range(n - j):
            div_diff[i][j] = (div_diff[i+1][j-1] - div_diff[i][j-1]) / (x_nodes[i+j] - x_nodes[i])
    
    result = div_diff[0][0]
    product = 1.0
    for j in range(1, n):
        product *= (x - x_nodes[j-1])
        result += div_diff[0][j] * product
    return result

x_star = 0.8
exact_value = math.log(x_star)

variants = {
    "а": [0.2, 0.6, 1.0, 1.4],
    "б": [0.2, 0.6, 1.2, 1.4]
}

for name, nodes in variants.items():
    y_nodes = [math.log(x) for x in nodes]
    
    L_val = lagrange(x_star, nodes, y_nodes)
    N_val = newton(x_star, nodes, y_nodes)
    
    err_L = abs(L_val - exact_value)
    err_N = abs(N_val - exact_value)
    
    M4 = 6 / (0.2 ** 4)
    omega = 1.0
    for x in nodes:
        omega *= (x_star - x)
    
    estimate = (M4 / 24) * abs(omega)
    
    print(f"Вариант {name}:")
    print(f"Узлы X_i: {nodes}")
    print(f"Значения Y_i: {[round(y, 5) for y in y_nodes]}")
    print(f"Точное значение f({x_star}): {exact_value:.6f}")
    print(f"Многочлен Лагранжа: {L_val:.6f}")
    print(f"Многочлен Ньютона: {N_val:.6f}")
    print(f"Фактическая погрешность Лагранжа: {err_L:.2e}")
    print(f"Фактическая погрешность Ньютона: {err_N:.2e}")
    print(f"Оценка погрешности (3.9): {estimate:.2e}")
    print("-" * 55)