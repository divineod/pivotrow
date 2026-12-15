import random

import numpy as np


def solve(values, rows, limits):
    """Maximise values @ x subject to rows @ x <= limits, x >= 0, with limits >= 0."""
    if min(limits) < 0:
        raise ValueError("limits must not be negative")
    m, n = rows.shape
    table = np.zeros((m + 1, n + m + 1))
    table[:m, :n] = rows
    table[:m, n:-1] = np.eye(m)
    table[:m, -1] = limits
    table[m, :n] = -values
    basis = list(range(n, n + m))

    while (table[m, :-1] < -1e-9).any():
        column = int(np.argmin(table[m, :-1]))
        usable = [i for i in range(m) if table[i, column] > 1e-9]
        if not usable:
            raise ValueError("no limit on the total value")
        row = min(usable, key=lambda i: table[i, -1] / table[i, column])
        table[row] /= table[row, column]
        for i in range(m + 1):
            if i != row:
                table[i] -= table[i, column] * table[row]
        basis[row] = column

    x = np.zeros(n + m)
    x[basis] = table[:m, -1]
    return x[:n]


def main():
    rng = random.Random(4)
    goods = ["grain", "timber", "tiles", "paper"]
    limits = {"weight": 900.0, "volume": 700.0, "handling": 400.0}
    values = np.array([rng.randint(20, 60) for _ in goods], dtype=float)
    rows = np.array([[rng.randint(1, 9) for _ in goods] for _ in limits], dtype=float)

    load = solve(values, rows, np.array(list(limits.values())))
    for name, amount in zip(goods, load):
        print(f"{name:<9}{amount:8.2f} pallets")
    for (name, limit), used in zip(limits.items(), rows @ load):
        print(f"{name:<9}{used:8.2f} of {limit:.0f}")
    print(f"{'value':<9}{values @ load:8.2f}")


if __name__ == "__main__":
    main()
