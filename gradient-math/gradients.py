# x^2
def f1(x):
    return x**2


def f2(x):
    return 3 * x**2 + 2 * x + 5


def f3(x):
    return (x - 5) ** 2


def f4(x, y):
    return x**2 + y**2


def f5(x, y):
    return x**2 + x * y + y**2


def derivative(f, x):
    h = 0.00001
    return (f(x + h) - f(x)) / h


def partial_x(f, x, y):
    h = 0.00001
    return (f(x + h, y) - f(x, y)) / h


def partial_y(f, x, y):
    h = 0.00001
    return (f(x, y + h) - f(x, y)) / h


# print(f"{numerical_derivative(f1, 3)}")
# print(f"{numerical_derivative(f2, 2)}")
# print(f"{numerical_derivative(f3, 2)}")

# x = 0
# learning_rate = 0.1
#
# for i in range(50):
#     x = x - learning_rate * derivative(f3, x)
#
#     if i % 5 == 0:
#         print(f"step: {i},\tx: {x},\tloss: {f3(x)}")
#
# print(x)


x = 5.0
y = 8.0
learning_rate = 0.1

for i in range(50):
    grad_x = partial_x(f5, x, y)
    grad_y = partial_y(f5, x, y)

    x = x - learning_rate * grad_x
    y = y - learning_rate * grad_y

    if i % 5 == 0:
        print(f"step: {i},\tx: {x:.4f},\ty: {y:.4f},\tloss: {f4(x, y):.4f}")
