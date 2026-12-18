def derivative(f, x):
    h = 0.00001
    return (f(x + h) - f(x)) / h


# f(x) = (3x + 2)^2


def inner(x):
    return 3 * x + 2


def outer(u):
    return u**2


def f(x):
    return outer(inner(x))


# f(x) =  ((2x + 1)^3 + 4)^2


def outer_f2(u):
    return u**2


def outer2_f2(v):
    return v**3 + 4


def inner_f2(x):
    return 2 * x + 1


def f2(x):
    return outer_f2(outer2_f2(inner_f2(x)))


def main():
    x = 2

    res = derivative(outer, inner(x)) * derivative(inner, x)
    res2 = derivative(f, x)
    print(res)
    print(res2)

    res = (
        derivative(inner_f2, x)
        * derivative(outer2_f2, inner_f2(x))
        * derivative(outer_f2, outer2_f2(inner_f2(x)))
    )
    res2 = derivative(f2, x)
    print(res)
    print(res2)


if __name__ == "__main__":
    main()
