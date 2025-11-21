import numpy as np

def grad_U(x, y, z):
    f1 = 3 * x ** 2 - 2 * y ** 2 + z - 1.8
    f2 = 2 * x ** 2 + y - z ** 2 - 2.36
    f3 = x + y ** 2 - 2 * z - 0.4

    dU_dx = 2 * f1 * (6 * x) + 2 * f2 * (4 * x) + 2 * f3 * (1)
    dU_dy = 2 * f1 * (-4 * y) + 2 * f2 * (1) + 2 * f3 * (2 * y)
    dU_dz = 2 * f1 * (1) + 2 * f2 * (-2 * z) + 2 * f3 * (-2)

    return np.array([dU_dx, dU_dy, dU_dz])

x, y, z = 0.0, 0.0, 0.0
lam = 1e-6
eps = 1e-4

print("Обчислення Ітерацій")

total_iterations = 0

while True:
    total_iterations += 1

    g = grad_U(x, y, z)
    grad_norm = np.linalg.norm(g)

    if total_iterations <= 6:
        dx = lam * g[0]
        dy = lam * g[1]
        dz = lam * g[2]

        x = x - dx
        y = y - dy
        z = z - dz

        print(f"Ітерація {total_iterations}:")
        print(f"   x = {x:.2e}")
        print(f"   y = {y:.2e}")
        print(f"   z = {z:.2e}")

        max_val = np.max(np.abs(g))
        print(f"   max(|grad|) = {max_val:.2f}")
        print("-" * 30)

        if total_iterations == 6:
            lam = 0.01

    else:

        x = x - lam * g[0]
        y = y - lam * g[1]
        z = z - lam * g[2]

    if grad_norm < eps:
        break

    if total_iterations > 1000000:
        print("Перевищено ліміт ітерацій!")
        break

print("\n Кінцевий розв'язок")
print(f"Всього виконано ітерацій: {total_iterations}")
print(f"Знайдені корені:")
print(f"x = {x:.5f}")
print(f"y = {y:.5f}")
print(f"z = {z:.5f}")

check = 3 * x ** 2 - 2 * y ** 2 + z - 1.8
print(f"Перевірка (підстановка в 1-ше рівняння): {check:.9f}")