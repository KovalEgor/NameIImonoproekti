import random


def threshold(z):
    """Пороговая функция активации."""
    return 1 if z >= 0.5 else 0


class PerceptronPurePython:
    """Однослойный перцептрон для бинарной классификации."""

    def __init__(self, learning_rate=0.1):
        self.learning_rate = learning_rate
        self.weights = []
        self.bias = 0

    def _initialize_parameters(self, n_features):
        """Начальная установка весов и смещения."""
        self.weights = [random.uniform(-0.5, 0.5)
                        for _ in range(n_features)]
        self.bias = random.uniform(-0.5, 0.5)

    def _predict_one(self, x):
        """Предсказание для одного объекта."""
        linear_output = sum(w * xi for w, xi in zip(self.weights, x))
        return threshold(linear_output + self.bias)

    def _update_parameters(self, x, target, prediction):
        """Корректировка весов и смещения по ошибке предсказания."""
        update = self.learning_rate * (target - prediction)
        for j, xi in enumerate(x):
            self.weights[j] += update * xi
        self.bias += update

    def fit(self, X, y, epochs=10):
        """Обучение модели на входных данных X и ответах y."""
        self._initialize_parameters(len(X[0]))

        for _ in range(epochs):
            for x, target in zip(X, y):
                prediction = self._predict_one(x)
                self._update_parameters(x, target, prediction)

    def predict(self, X):
        """Предсказание для всех входных объектов."""
        return [self._predict_one(x) for x in X]


if __name__ == "__main__":
    # Обучающие данные для логических функций AND, OR и NOT
    X_and = [[1, 1], [1, 0], [0, 1], [0, 0]]
    y_and = [1, 0, 0, 0]

    X_or = [[1, 1], [1, 0], [0, 1], [0, 0]]
    y_or = [1, 1, 1, 0]

    X_not = [[1], [0]]
    y_not = [0, 1]


    def demonstrate(name, X, y, epochs=100):
        """Обучение отдельной модели, вывод результатов и проверка."""
        model = PerceptronPurePython()
        model.fit(X, y, epochs=epochs)
        predictions = model.predict(X)

        print(f"Логическая функция {name}:")
        for x, target, prediction in zip(X, y, predictions):
            print(f"Вход: {x}, Истинное: {target}, Предсказанное: {prediction}")

        correct = sum(target == pred for target, pred in zip(y, predictions))
        print(f"Точность: {correct / len(y):.0%}")
        assert predictions == y, f"Ошибка при проверке {name}"
        print()
        return model


    # Фиксируем генератор случайных чисел для воспроизводимости примера.
    random.seed(42)

    model_and = demonstrate("AND", X_and, y_and)
    model_or = demonstrate("OR", X_or, y_or)
    model_not = demonstrate("NOT", X_not, y_not)

    print("Все три логические функции успешно проверены.")
