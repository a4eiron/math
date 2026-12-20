import random

from autodiff.value import Value


class Neuron:
    def __init__(self, n_inputs):
        self.weights = [Value(random.uniform(-1, 1)) for _ in range(n_inputs)]
        self.bias = Value(0.0)

    def __call__(self, x):
        activation = self.bias

        for w, xi in zip(self.weights, x):
            activation += w * xi

        return activation.relu()


class Layer:
    def __init__(self, n_neurons, n_inputs):
        self.neurons = [Neuron(n_inputs) for _ in range(n_neurons)]

    def __call__(self, x):
        output = []
        for n in self.neurons:
            o = n(x)
            output.append(o)

        return output


def main():
    layer = Layer(2, 2)

    layer.neurons[0].weights[0].data = 4
    layer.neurons[0].weights[1].data = 5
    layer.neurons[0].bias.data = 1

    layer.neurons[1].weights[0].data = -2
    layer.neurons[1].weights[1].data = 3
    layer.neurons[1].bias.data = -4

    output = layer([Value(2.0), Value(3.0)])

    print(output)


if __name__ == "__main__":
    main()
