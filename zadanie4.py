"""Учебная многослойная RNN: NumPy, ручной BPTT и Adam."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
from pathlib import Path
import numpy as np

TOKEN_SIZE = 3
CONTEXT_LENGTH = 32
HIDDEN_SIZE = 48
NUM_LAYERS = 3
EPOCHS = 80
BATCH_SIZE = 16
LEARNING_RATE = 0.003
SEED = 42


class Tokenizer:
    """Токены фиксированной длины; последний дополняется пробелами."""
    def __init__(self, text, token_size=TOKEN_SIZE):
        if not text or token_size < 1:
            raise ValueError('Некорректный текст или размер токена')
        self.token_size = token_size
        self.tokens = sorted(set(self.split(text)))
        self.token_to_idx = {t: i for i, t in enumerate(self.tokens)}

    def split(self, text):
        text += ' ' * (-len(text) % self.token_size)
        return [text[i:i+self.token_size] for i in range(0, len(text), self.token_size)]

    def encode(self, text):
        return np.array([self.token_to_idx[t] for t in self.split(text)], dtype=np.int64)

    def decode(self, ids):
        return ''.join(self.tokens[int(i)] for i in ids)

    def __len__(self):
        return len(self.tokens)


def make_sequences(ids, length=CONTEXT_LENGTH):
    """Входные окна и целевые окна, сдвинутые на один токен."""
    if length < 1 or len(ids) <= length:
        raise ValueError('Недостаточная длина текста')
    last = len(ids) - length - 1
    starts = list(range(0, last+1, length))
    if starts[-1] != last:
        starts.append(last)
    return (np.stack([ids[i:i+length] for i in starts]),
            np.stack([ids[i+1:i+length+1] for i in starts]))


def softmax(logits):
    exps = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exps / exps.sum(axis=-1, keepdims=True)


class StackedRNN:
    """Произвольное число рекуррентных tanh-слоёв."""
    def __init__(self, vocab_size, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS,
                 learning_rate=LEARNING_RATE, seed=SEED):
        if min(vocab_size, hidden_size, num_layers) < 1 or learning_rate <= 0:
            raise ValueError('Некорректные параметры модели')
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.learning_rate = learning_rate
        self.rng = np.random.default_rng(seed)
        self.params = {}
        for l in range(num_layers):
            width = vocab_size if l == 0 else hidden_size
            self.params[f'Wx{l}'] = self._weights(width, hidden_size)
            self.params[f'Wh{l}'] = self._weights(hidden_size, hidden_size)
            self.params[f'b{l}'] = np.zeros(hidden_size)
        self.params['Wo'] = self._weights(hidden_size, vocab_size)
        self.params['bo'] = np.zeros(vocab_size)
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step = 0
        self.loss_history = []

    def _weights(self, fan_in, fan_out):
        limit = np.sqrt(6 / (fan_in + fan_out))
        return self.rng.uniform(-limit, limit, (fan_in, fan_out))

    def reset_state(self, batch_size=1):
        return [np.zeros((batch_size, self.hidden_size)) for _ in range(self.num_layers)]

    def forward(self, X, initial_state=None):
        """Прямой проход с сохранением состояний для BPTT."""
        X = np.asarray(X, dtype=np.int64)
        if X.ndim != 2 or min(X.shape) < 1 or np.any((X < 0) | (X >= self.vocab_size)):
            raise ValueError('Некорректные ID или форма входа')
        batch, steps = X.shape
        state = self.reset_state(batch) if initial_state is None else initial_state
        hs = [np.empty((steps+1, batch, self.hidden_size)) for _ in range(self.num_layers)]
        for l in range(self.num_layers):
            hs[l][0] = state[l]
        p = self.params
        for t in range(steps):
            for l in range(self.num_layers):
                # Индексация строки весов эквивалентна умножению one-hot вектора.
                incoming = p['Wx0'][X[:, t]] if l == 0 else hs[l-1][t+1] @ p[f'Wx{l}']
                hs[l][t+1] = np.tanh(incoming + hs[l][t] @ p[f'Wh{l}'] + p[f'b{l}'])
        logits = hs[-1][1:] @ p['Wo'] + p['bo']
        return logits, (X, hs), [h[-1].copy() for h in hs]

    def loss_and_gradients(self, X, Y):
        """Cross-entropy и обратное распространение по времени и слоям."""
        logits, (X, hs), _ = self.forward(X)
        Y = np.asarray(Y, dtype=np.int64)
        if Y.shape != X.shape or np.any((Y < 0) | (Y >= self.vocab_size)):
            raise ValueError('Некорректные целевые ID')
        batch, steps = X.shape
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exps = np.exp(shifted)
        denom = exps.sum(axis=-1, keepdims=True)
        ti, bi = np.arange(steps)[:, None], np.arange(batch)[None, :]
        loss = np.mean(np.log(denom[..., 0]) - shifted[ti, bi, Y.T])
        dz = exps / denom
        dz[ti, bi, Y.T] -= 1
        dz /= batch * steps
        p = self.params
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g['Wo'] = hs[-1][1:].reshape(-1, self.hidden_size).T @ dz.reshape(-1, self.vocab_size)
        g['bo'] = dz.sum(axis=(0, 1))
        output_grad = dz @ p['Wo'].T
        future = self.reset_state(batch)
        for t in range(steps-1, -1, -1):
            upper = output_grad[t]
            for l in range(self.num_layers-1, -1, -1):
                h = hs[l][t+1]
                delta = (upper + future[l]) * (1 - h*h)
                g[f'Wh{l}'] += hs[l][t].T @ delta
                g[f'b{l}'] += delta.sum(axis=0)
                if l == 0:
                    np.add.at(g['Wx0'], X[:, t], delta)
                else:
                    g[f'Wx{l}'] += hs[l-1][t+1].T @ delta
                    upper = delta @ p[f'Wx{l}'].T
                future[l] = delta @ p[f'Wh{l}'].T
        return float(loss), g

    def _update(self, grads, clip_norm=5.0):
        """Ограничение глобальной нормы градиента и Adam."""
        norm = np.sqrt(sum(np.sum(g*g) for g in grads.values()))
        scale = min(1.0, clip_norm / max(float(norm), 1e-12))
        self.step += 1
        for key, grad in grads.items():
            grad = grad * scale
            self.m[key] = 0.9*self.m[key] + 0.1*grad
            self.v[key] = 0.999*self.v[key] + 0.001*grad*grad
            m_hat = self.m[key] / (1 - 0.9**self.step)
            v_hat = self.v[key] / (1 - 0.999**self.step)
            self.params[key] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)

    def train(self, X, Y, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=True):
        if len(X) != len(Y) or len(X) == 0 or epochs < 1 or batch_size < 1:
            raise ValueError('Некорректные параметры обучения')
        self.loss_history = []
        for epoch in range(epochs):
            total = 0.0
            order = self.rng.permutation(len(X))
            for start in range(0, len(X), batch_size):
                idx = order[start:start+batch_size]
                loss, grads = self.loss_and_gradients(X[idx], Y[idx])
                self._update(grads)
                total += loss * len(idx)
            mean = total / len(X)
            self.loss_history.append(mean)
            if verbose and (epoch % 10 == 0 or epoch == epochs-1):
                print(f'Epoch {epoch+1:3d}/{epochs}, Loss: {mean:.4f}')
        return self.loss_history

    def generate(self, tokenizer, prompt, length=40, temperature=0.6, seed=SEED):
        """Генерация новых токенов с переносом состояний всех слоёв."""
        if not prompt or len(prompt) % tokenizer.token_size or length < 0 or temperature <= 0:
            raise ValueError('Промпт должен состоять из целых известных токенов')
        if len(tokenizer) != self.vocab_size:
            raise ValueError('Словарь не соответствует модели')
        ids = tokenizer.encode(prompt).tolist()
        rng = np.random.default_rng(seed)
        logits, _, state = self.forward(np.array([ids]))
        for _ in range(length):
            probs = softmax(logits[-1, 0] / temperature)
            idx = int(rng.choice(self.vocab_size, p=probs))
            ids.append(idx)
            logits, _, state = self.forward(np.array([[idx]]), state)
        return tokenizer.decode(ids)

    def evaluate(self, X, Y):
        """Средняя cross-entropy и доля верно предсказанных токенов."""
        logits, _, _ = self.forward(X)
        shifted = logits - logits.max(axis=-1, keepdims=True)
        labels = np.asarray(Y).T
        selected = np.take_along_axis(shifted, labels[..., None], axis=-1)[..., 0]
        loss = (np.log(np.exp(shifted).sum(axis=-1)) - selected).mean()
        accuracy = (logits.argmax(axis=-1) == labels).mean()
        return float(loss), float(accuracy)


def run_checks():
    """Тесты токенизации, состояний и численных градиентов."""
    text = 'abc def abc def '
    tok = Tokenizer(text)
    assert tok.decode(tok.encode(text)) == text + ' ' * (-len(text)%3)
    assert all(len(t) == 3 for t in tok.tokens)
    X, Y = make_sequences(np.arange(12), 4)
    assert np.array_equal(X[:, 1:], Y[:, :-1]) and Y[-1, -1] == 11
    model = StackedRNN(5, hidden_size=4, num_layers=3, seed=7)
    X = np.array([[1, 2, 1], [3, 0, 2]])
    Y = np.array([[2, 1, 4], [0, 2, 3]])
    logits, _, states = model.forward(X)
    assert logits.shape == (3, 2, 5) and len(states) == 3
    assert np.allclose(softmax(logits).sum(axis=-1), 1)
    _, grads = model.loss_and_gradients(X, Y)
    rng = np.random.default_rng(9)
    count, max_error, eps = 0, 0.0, 1e-5
    for name, weights in model.params.items():
        for flat_idx in rng.choice(weights.size, min(3, weights.size), replace=False):
            idx = np.unravel_index(flat_idx, weights.shape)
            old = weights[idx]
            weights[idx] = old + eps
            plus = model.loss_and_gradients(X, Y)[0]
            weights[idx] = old - eps
            minus = model.loss_and_gradients(X, Y)[0]
            weights[idx] = old
            error = abs((plus-minus)/(2*eps) - grads[name][idx])
            assert error < 1e-7, (name, idx, error)
            max_error = max(max_error, error)
            count += 1
    whole, _, _ = model.forward(X[:1])
    state, outputs = None, []
    for i in range(X.shape[1]):
        out, _, state = model.forward(X[:1, i:i+1], state)
        outputs.append(out)
    assert np.allclose(whole, np.concatenate(outputs, axis=0))
    print(f'Проверки пройдены. Численные градиенты: {count}; максимальная ошибка: {max_error:.2e}.')


def main():
    run_checks()
    text = Path(__file__).with_name('rnn_training_text.txt').read_text(encoding='utf-8')
    tokenizer = Tokenizer(text)
    X, Y = make_sequences(tokenizer.encode(text))
    model = StackedRNN(len(tokenizer))
    print(f'Символов: {len(text)}; токенов: {len(tokenizer.encode(text))}; словарь: {len(tokenizer)}; окон: {len(X)}')
    print(f'Параметров: {sum(v.size for v in model.params.values())}')
    before = model.evaluate(X, Y)
    model.train(X, Y)
    after = model.evaluate(X, Y)
    print(f'Loss до/после: {before[0]:.4f} / {after[0]:.4f}')
    print(f'Точность на обучающих окнах: {before[1]:.2%} / {after[1]:.2%}')
    print('Generated Text:', model.generate(tokenizer, text[:TOKEN_SIZE]))


if __name__ == '__main__':
    main()
