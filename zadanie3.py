"""Учебная CNN: фиксированная свёртка и обучаемый полносвязный слой."""
import math
import random
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def matrix_shape(matrix):
    """Размер непустой прямоугольной матрицы."""
    if len(matrix) == 0 or len(matrix[0]) == 0:
        raise ValueError('Пустая матрица')
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ValueError('Матрица должна быть прямоугольной')
    return len(matrix), width


def softmax(logits):
    maximum = max(logits)
    exps = [math.exp(value - maximum) for value in logits]
    denominator = sum(exps)
    return [value / denominator for value in exps]


def relu(value):
    return max(0, value)


def flatten(matrix):
    return [value for row in matrix for value in row]


def convolve(image, kernel):
    """Свёртка valid (кросс-корреляция), шаг 1."""
    h, w = matrix_shape(image)
    kh, kw = matrix_shape(kernel)
    if kh > h or kw > w:
        raise ValueError('Ядро больше изображения')
    return [[sum(image[i + ki][j + kj] * kernel[ki][kj]
                 for ki in range(kh) for kj in range(kw))
             for j in range(w - kw + 1)] for i in range(h - kh + 1)]


def pool(image, size=2, stride=2):
    """Max pooling: используются только полные окна."""
    h, w = matrix_shape(image)
    if size <= 0 or stride <= 0 or size > min(h, w):
        raise ValueError('Некорректные параметры пулинга')
    return [[max(image[i + di][j + dj]
                 for di in range(size) for dj in range(size))
             for j in range(0, w - size + 1, stride)]
            for i in range(0, h - size + 1, stride)]


def cross_entropy(target, probabilities):
    """Функция потерь из исходной реализации."""
    return -sum(t * math.log(p + 1e-9) for t, p in zip(target, probabilities))


def to_one_hot(labels, num_classes=10):
    result = []
    for label in labels:
        if not isinstance(label, int) or not 0 <= label < num_classes:
            raise ValueError('Метка класса вне допустимого диапазона')
        row = [0] * num_classes
        row[label] = 1
        result.append(row)
    return result


class SimpleCNN:
    """Conv → ReLU → MaxPool → Flatten → Dense → Softmax.

    Как в исходном коде, ядро свёртки фиксировано: SGD обучает только Dense.
    """
    def __init__(self, num_classes=10, learning_rate=0.01, seed=42,
                 image_shape=(8, 8), kernel_size=3, pool_size=2, pool_stride=2):
        if num_classes < 2 or learning_rate <= 0:
            raise ValueError('Некорректные параметры модели')
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.image_shape = tuple(image_shape)
        self.pool_size = pool_size
        self.pool_stride = pool_stride
        h, w = self.image_shape
        if kernel_size <= 0 or pool_size <= 0 or pool_stride <= 0:
            raise ValueError('Размеры и шаг должны быть положительными')
        conv_h, conv_w = h - kernel_size + 1, w - kernel_size + 1
        if min(conv_h, conv_w) < pool_size:
            raise ValueError('Изображение слишком мало для выбранных слоёв')
        self.conv_shape = (conv_h, conv_w)
        self.pool_shape = ((conv_h - pool_size) // pool_stride + 1,
                           (conv_w - pool_size) // pool_stride + 1)
        self.feature_count = self.pool_shape[0] * self.pool_shape[1]
        self._rng = random.Random(seed)
        self.kernel = self._random_matrix(kernel_size, kernel_size)
        self.fc_weights = self._random_matrix(num_classes, self.feature_count)
        self.fc_bias = self._random_matrix(1, num_classes)[0]
        self.loss_history = []

    def _random_matrix(self, rows, cols):
        return [[self._rng.uniform(-0.5, 0.5) for _ in range(cols)]
                for _ in range(rows)]

    def extract_features(self, image):
        """Извлечение признаков фиксированным фильтром."""
        if matrix_shape(image) != self.image_shape:
            raise ValueError(f'Ожидается изображение размера {self.image_shape}')
        conv_out = convolve(image, self.kernel)
        activated = [[relu(value) for value in row] for row in conv_out]
        return flatten(pool(activated, self.pool_size, self.pool_stride))

    def _classify_features(self, features):
        logits = [sum(x * w for x, w in zip(features, weights)) + bias
                  for weights, bias in zip(self.fc_weights, self.fc_bias)]
        return softmax(logits)

    def forward(self, image):
        """Прямой проход без изменяемого промежуточного состояния."""
        return self._classify_features(self.extract_features(image))

    def _update_dense(self, features, target, probabilities):
        """SGD: градиент по логитам p − y, как в исходном коде."""
        gradients = [p - t for p, t in zip(probabilities, target)]
        for i, gradient in enumerate(gradients):
            for j, feature in enumerate(features):
                self.fc_weights[i][j] -= self.learning_rate * (gradient * feature)
            self.fc_bias[i] -= self.learning_rate * gradient

    def train_batch(self, X, Y_onehot, epochs=50, verbose=True):
        """Обучение по одному объекту (SGD), не mini-batch."""
        if len(X) != len(Y_onehot) or len(X) == 0 or epochs <= 0:
            raise ValueError('Некорректные обучающие данные или число эпох')
        if any(len(t) != self.num_classes or any(v not in (0, 1) for v in t)
               or sum(t) != 1 for t in Y_onehot):
            raise ValueError('Ожидаются корректные one-hot метки')
        # Ядро не обучается: признаки вычисляются один раз за вызов обучения.
        features = [self.extract_features(image) for image in X]
        self.loss_history = []
        for epoch in range(epochs):
            total_loss = 0.0
            for vector, target in zip(features, Y_onehot):
                probabilities = self._classify_features(vector)
                total_loss += cross_entropy(target, probabilities)
                self._update_dense(vector, target, probabilities)
            self.loss_history.append(total_loss)
            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f'Epoch {epoch}, Loss: {total_loss:.4f}')
        return self.loss_history[:]

    def predict(self, image):
        probabilities = self.forward(image)
        return probabilities.index(max(probabilities))

    def evaluate(self, X, labels):
        if len(X) != len(labels) or len(X) == 0:
            raise ValueError('Некорректные тестовые данные')
        return sum(self.predict(img) == label for img, label in zip(X, labels)) / len(labels)


def load_data():
    digits = load_digits()
    # Исходный масштаб пикселей 0..16 и разбиение сохранены.
    return train_test_split(digits.images.tolist(), digits.target.tolist(),
                            test_size=0.2, random_state=42)


def visualize_prediction(model, image, true_label):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(3, 3))
    plt.imshow(image, cmap='gray')
    plt.title(f'Истинное: {true_label}; прогноз: {model.predict(image)}')
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def main():
    X_train, X_test, y_train, y_test = load_data()
    cnn = SimpleCNN(num_classes=10, learning_rate=0.001, seed=42)
    print(f'Обучение: {len(X_train)}, тест: {len(X_test)}')
    print(f'Свёртка: {cnn.conv_shape}; пулинг: {cnn.pool_shape}; признаков: {cnn.feature_count}')
    cnn.train_batch(X_train, to_one_hot(y_train), epochs=80)
    print(f'\nTest Accuracy: {cnn.evaluate(X_test, y_test):.4f}')
    return cnn, X_test, y_test


if __name__ == '__main__':
    main()
