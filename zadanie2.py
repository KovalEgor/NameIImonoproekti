"""Многослойный перцептрон на чистом Python: сигмоида и backpropagation."""
import math
import random


def sigmoid(x):
    """Численно устойчивая сигмоида."""
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1 + exp_x)


def sigmoid_derivative_from_output(output):
    """Производная сигмоиды по уже вычисленному выходу нейрона."""
    return output * (1 - output)


class MLP_SigmoidBackpropOptimized:
    """Полносвязная сеть с одним скрытым слоем и сигмоидой."""

    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.5, seed=None):
        if any(not isinstance(n, int) or n <= 0 for n in (input_size, hidden_size, output_size)):
            raise ValueError("Размеры слоёв должны быть положительными целыми числами")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Скорость обучения должна быть положительной и конечной")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self._rng = random.Random(seed) if seed is not None else random
        self.w1, self.b1 = self._initialize_layer(input_size, hidden_size)
        self.w2, self.b2 = self._initialize_layer(hidden_size, output_size)
        self.hidden_outputs = [0.0] * hidden_size
        self.final_outputs = [0.0] * output_size

    def _initialize_layer(self, input_size, output_size):
        """Инициализация весов и смещений одного слоя."""
        weights = [[self._rng.uniform(-1, 1) for _ in range(input_size)]
                   for _ in range(output_size)]
        biases = [self._rng.uniform(-1, 1) for _ in range(output_size)]
        return weights, biases

    @staticmethod
    def _activate_layer(inputs, weights, biases):
        """Прямой проход через произвольный полносвязный слой."""
        return [sigmoid(sum(w * value for w, value in zip(row, inputs)) + bias)
                for row, bias in zip(weights, biases)]

    def forward(self, x):
        """Прямое распространение сигнала через оба слоя."""
        if len(x) != self.input_size:
            raise ValueError("Неверное число входных признаков")
        self.hidden_outputs = self._activate_layer(x, self.w1, self.b1)
        self.final_outputs = self._activate_layer(self.hidden_outputs, self.w2, self.b2)
        return self.final_outputs.copy()

    def _target_vector(self, target):
        """Поддержка скалярной метки и вектора выходных значений."""
        values = [target] if isinstance(target, (int, float)) else list(target)
        if len(values) != self.output_size:
            raise ValueError("Неверное число целевых значений")
        return values

    @staticmethod
    def _squared_error(target, prediction):
        return sum((expected - actual) ** 2 for expected, actual in zip(target, prediction))

    def _update_layer(self, inputs, weights, biases, errors):
        """Общее правило обновления весов и смещений слоя."""
        for i, error in enumerate(errors):
            step = self.learning_rate * error
            for j, value in enumerate(inputs):
                weights[i][j] += step * value
            biases[i] += step

    def backward(self, x, y_true):
        """Обратное распространение ошибки после forward(x)."""
        targets = self._target_vector(y_true)
        final_errors = [(target - output) * sigmoid_derivative_from_output(output)
                        for target, output in zip(targets, self.final_outputs)]
        # Ошибки скрытого слоя вычисляются до изменения весов выходного слоя.
        hidden_errors = [
            sum(row[j] * error for row, error in zip(self.w2, final_errors))
            * sigmoid_derivative_from_output(output)
            for j, output in enumerate(self.hidden_outputs)
        ]
        self._update_layer(self.hidden_outputs, self.w2, self.b2, final_errors)
        self._update_layer(x, self.w1, self.b1, hidden_errors)

    def train(self, X, Y, epochs=10000, log_every=1000):
        """Обучение по одному примеру; возвращает историю суммы квадратов ошибок."""
        if len(X) != len(Y) or not X:
            raise ValueError("X и Y должны содержать одинаковое ненулевое число примеров")
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("Число эпох должно быть положительным целым числом")
        if not isinstance(log_every, int) or log_every < 0:
            raise ValueError("Интервал вывода должен быть неотрицательным целым числом")
        targets = [self._target_vector(y) for y in Y]
        if any(len(x) != self.input_size for x in X):
            raise ValueError("Неверное число входных признаков")
        history = []
        for epoch in range(epochs):
            total_loss = 0.0
            for x, target in zip(X, targets):
                prediction = self.forward(x)
                total_loss += self._squared_error(target, prediction)
                self.backward(x, target)
            history.append(total_loss)
            if log_every and epoch % log_every == 0:
                print(f"Epoch {epoch}, Loss: {total_loss:.4f}")
        return history

    def predict_proba(self, x):
        """Непрерывные выходы сети от 0 до 1."""
        return self.forward(x)

    def predict(self, x):
        """Бинарный класс (или список классов для нескольких выходов)."""
        result = [round(value) for value in self.predict_proba(x)]
        return result[0] if self.output_size == 1 else result


def main():
    X_xor = [[0, 0], [0, 1], [1, 0], [1, 1]]
    Y_xor = [0, 1, 1, 0]
    mlp = MLP_SigmoidBackpropOptimized(2, 2, 1, learning_rate=0.5, seed=42)
    history = mlp.train(X_xor, Y_xor)
    print("\nMLP — XOR:")
    predictions = []
    for x, y_true in zip(X_xor, Y_xor):
        probability = mlp.predict_proba(x)[0]
        pred = mlp.predict(x)
        predictions.append(pred)
        print(f"Вход: {x}, Истинное: {y_true}, Предсказанное: {pred}, Выход: {probability:.4f}")
    accuracy = sum(p == y for p, y in zip(predictions, Y_xor)) / len(Y_xor)
    print(f"Точность: {accuracy:.0%}; начальная ошибка: {history[0]:.6f}; конечная: {history[-1]:.6f}")
    return mlp, history, predictions


if __name__ == "__main__":
    main()
