"""Two stacked recurrent layers trained by backpropagation through time."""

import numpy as np


class MelodyRNN:
    def __init__(self, vocabulary_size, hidden_size, rng):
        def weight(rows, columns):
            return rng.normal(0, 1 / np.sqrt(rows), (rows, columns))

        self.params = {
            "input": weight(vocabulary_size, hidden_size),
            "recurrent1": weight(hidden_size, hidden_size),
            "between": weight(hidden_size, hidden_size),
            "recurrent2": weight(hidden_size, hidden_size),
            "output": weight(hidden_size, vocabulary_size),
            "bias1": np.zeros(hidden_size),
            "bias2": np.zeros(hidden_size),
            "bias_out": np.zeros(vocabulary_size),
        }
        self.hidden_size = hidden_size

    def initial_state(self, batch_size):
        return np.zeros((2, batch_size, self.hidden_size))

    def step(self, tokens, state):
        p = self.params
        layer1 = np.tanh(p["input"][tokens] + state[0] @ p["recurrent1"] + p["bias1"])
        layer2 = np.tanh(layer1 @ p["between"] + state[1] @ p["recurrent2"] + p["bias2"])
        logits = layer2 @ p["output"] + p["bias_out"]
        return logits, (layer1, layer2)

    def loss_and_gradients(self, inputs, targets):
        p = self.params
        batch_size, context = inputs.shape
        states = [self.initial_state(batch_size)]
        output_gradients = []
        loss = 0.0
        rows = np.arange(batch_size)
        for tokens, expected in zip(inputs.T, targets.T):
            logits, state = self.step(tokens, states[-1])
            states.append(state)
            probabilities = softmax(logits)
            loss -= np.log(probabilities[rows, expected].clip(min=1e-12)).sum()
            probabilities[rows, expected] -= 1
            output_gradients.append(probabilities / (batch_size * context))

        gradients = {name: np.zeros_like(values) for name, values in p.items()}
        next1, next2 = self.initial_state(batch_size)
        for time in reversed(range(context)):
            previous1, previous2 = states[time]
            layer1, layer2 = states[time + 1]
            out_grad = output_gradients[time]
            gradients["output"] += layer2.T @ out_grad
            gradients["bias_out"] += out_grad.sum(axis=0)
            grad2 = (out_grad @ p["output"].T + next2) * (1 - layer2**2)
            gradients["between"] += layer1.T @ grad2
            gradients["recurrent2"] += previous2.T @ grad2
            gradients["bias2"] += grad2.sum(axis=0)
            grad1 = (grad2 @ p["between"].T + next1) * (1 - layer1**2)
            np.add.at(gradients["input"], inputs[:, time], grad1)
            gradients["recurrent1"] += previous1.T @ grad1
            gradients["bias1"] += grad1.sum(axis=0)
            next1 = grad1 @ p["recurrent1"].T
            next2 = grad2 @ p["recurrent2"].T
        return loss / (batch_size * context), gradients


def softmax(logits):
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def train(model, inputs, targets, epochs, rng):
    first = {name: np.zeros_like(values) for name, values in model.params.items()}
    second = {name: np.zeros_like(values) for name, values in model.params.items()}
    step = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(inputs))
        total_loss = 0.0
        for start in range(0, len(order), 64):
            batch = order[start:start + 64]
            loss, gradients = model.loss_and_gradients(inputs[batch], targets[batch])
            total_loss += loss * len(batch)
            step += 1
            for name, parameter in model.params.items():
                gradient = gradients[name].clip(-1, 1)
                first[name] = 0.9 * first[name] + 0.1 * gradient
                second[name] = 0.999 * second[name] + 0.001 * gradient**2
                mean = first[name] / (1 - 0.9**step)
                variance = second[name] / (1 - 0.999**step)
                parameter -= 0.003 * mean / (np.sqrt(variance) + 1e-8)
        if epoch in (1, epochs) or epoch % 10 == 0:
            print(f"Epoch {epoch:>2}/{epochs} | next-note loss {total_loss / len(inputs):.3f}")
