import math
from typing import override


def squared_error(prediction, target):
    return (prediction - target) ** 2


class Value:
    ###
    def __init__(self, data, _parents=(), _op="") -> None:
        self.data = data
        self.grad = 0.0
        self._parents = set(_parents)
        self._op = _op
        self._backward = lambda: None

    ###
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = backward
        return out

    def __radd__(self, other):
        return self + other

    ###
    def __neg__(self):
        out = Value(-self.data, (self,), "-")

        def backward():
            self.grad += -1.0 * out.grad

        out._backward = backward
        return out

    ###
    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return self + (-other)

    ###
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = backward
        return out

    def __rmul__(self, other):
        return self * other

    ###
    def __pow__(self, other: int):
        assert isinstance(other, (int, float)), "only numeric exponents supported"

        out = Value(self.data**other, (self,), f"**{other}")

        def backward():
            self.grad += (other * self.data ** (other - 1)) * out.grad

        out._backward = backward
        return out

    ###
    def __truediv__(self, other):
        return self * (other**-1)

    def __rtruediv__(self, other):
        return self * (other**-1)

    ###
    def exp(self):
        out = Value(math.exp(self.data), (self,), "exp")

        def backward():
            self.grad += out.data * out.grad

        out._backward = backward
        return out

    ###
    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)

                for p in v._parents:
                    build_topo(p)

                topo.append(v)

        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

    ###
    def relu(self):
        out = Value(max(0.0, self.data), (self,), "ReLU")

        def backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out._backward = backward
        return out

    @override
    def __repr__(self) -> str:
        return f"Value(data={self.data}, grad={self.grad})"
