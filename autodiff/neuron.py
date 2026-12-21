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

    def parameters(self):
        return self.weights + [self.bias]


class Layer:
    def __init__(self, n_neurons, n_inputs):
        self.neurons = [Neuron(n_inputs) for _ in range(n_neurons)]

    def __call__(self, x):
        output = []
        for n in self.neurons:
            o = n(x)
            output.append(o)

        return output

    def parameters(self):
        params = []
        for neuron in self.neurons:
            params.extend(neuron.parameters())
        return params


class MLP:
    def __init__(self, n_inputs, layer_sizes):
        self.layers = []

        prev_size = n_inputs
        for size in layer_sizes:
            self.layers.append(Layer(size, prev_size))
            prev_size = size

    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            if i == len(self.layers) - 1:
                output = []
                for neuron in layer.neurons:
                    activation = neuron.bias
                    for w, xi in zip(neuron.weights, x):
                        activation += w * xi
                    output.append(activation)
                x = output
            else:
                x = layer(x)

        return x

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0


def main():
    model = MLP(2, [3, 4, 1])
    dataset = [
        ([1.0, 1.0], 5.0),
        ([2.0, 1.0], 7.0),
        ([1.0, 2.0], 8.0),
        ([3.0, 2.0], 12.0),
    ]

    epochs = 100
    lr = 0.01

    print("\nPredictions:")

    for inputs, target in dataset:
        x = [Value(v) for v in inputs]
        prediction = model(x)[0]

        print(f"input={inputs}, target={target}, prediction={prediction.data:.4f}")

    print()

    for epoch in range(epochs):
        total_loss = 0.0

        for inputs, target in dataset:
            x = [Value(v) for v in inputs]

            prediction = model(x)[0]
            loss = (prediction - target) ** 2

            model.zero_grad()
            loss.backward()

            total_loss += loss.data

            for p in model.parameters():
                p.data -= lr * p.grad

        if epoch % 10 == 0:
            print(f"epoch {epoch} | average loss = {total_loss / len(dataset):.6f}")

    print()

    print("\nPredictions:")

    for inputs, target in dataset:
        x = [Value(v) for v in inputs]
        prediction = model(x)[0]

        print(f"input={inputs}, target={target}, prediction={prediction.data:.4f}")

    x = [Value(4.0), Value(3.0)]
    prediction = model(x)[0]

    print("unseen input prediction:", prediction.data)


if __name__ == "__main__":
    main()
