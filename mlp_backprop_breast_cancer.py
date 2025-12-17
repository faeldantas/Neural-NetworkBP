import numpy as np
from sklearn.datasets import load_breast_cancer
import matplotlib.pyplot as plt

# ======================================================
# REDE NEURAL COM BACKPROPAGATION
# ======================================================

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, learning_rate):
        self.learning_rate = learning_rate

        # Inicialização dos pesos
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(hidden_size, 1) * 0.01
        self.b2 = np.zeros((1, 1))

        # self.loss_history = []

    # -------------------------
    # Funções de ativação
    # -------------------------
    def relu(self, z):
        return np.maximum(0, z)

    def relu_derivative(self, z):
        return (z > 0).astype(float)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    # -------------------------
    # Forward pass
    # -------------------------
    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.relu(self.Z1)

        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.sigmoid(self.Z2)

        return self.A2

    # -------------------------
    # Função de custo
    # -------------------------
    def compute_loss(self, y, y_pred):
        m = y.shape[0]
        y_pred = np.clip(y_pred, 1e-8, 1 - 1e-8)

        loss = - (1 / m) * np.sum(
            y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred)
        )
        return loss

    # -------------------------
    # Backpropagation
    # -------------------------
    def backward(self, X, y):
        m = y.shape[0]

        dZ2 = self.A2 - y
        dW2 = (1 / m) * np.dot(self.A1.T, dZ2)
        db2 = (1 / m) * np.sum(dZ2, axis=0, keepdims=True)

        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.relu_derivative(self.Z1)
        dW1 = (1 / m) * np.dot(X.T, dZ1)
        db1 = (1 / m) * np.sum(dZ1, axis=0, keepdims=True)

        # Atualização dos pesos
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1

    # -------------------------
    # Treinamento
    # -------------------------

    def fit(self, X, y, epochs):
        self.loss_history = []

        for epoch in range(epochs):
            y_pred = self.forward(X)
            loss = self.compute_loss(y, y_pred)
            self.backward(X, y)

            self.loss_history.append(loss)

            if epoch % 100 == 0:
                print(f"Epoch {epoch} | Loss: {loss:.4f}")
            
        #plotar gráfico epoch x loss
        plt.figure()
        plt.plot(nn.loss_history)
        plt.xlabel("Épocas")
        plt.ylabel("Loss")
        plt.title("Curva de Aprendizado - Rede Neural")
        plt.show()


    # -------------------------
    # Predição
    # -------------------------
    def predict(self, X, threshold=0.5):
        y_pred = self.forward(X)
        return (y_pred >= threshold).astype(int)


# ======================================================
# FUNÇÕES AUXILIARES
# ======================================================

def normalize(X):
    return (X - X.mean(axis=0)) / X.std(axis=0)


def confusion_matrix(y_true, y_pred):
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    return TP, TN, FP, FN


def metrics(y_true, y_pred):
    TP, TN, FP, FN = confusion_matrix(y_true, y_pred)

    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return accuracy, precision, recall, f1


# ======================================================
# MAIN
# ======================================================

if __name__ == "__main__":
    # Carregar dataset
    data = load_breast_cancer()
    X = data.data
    y = data.target.reshape(-1, 1)

    # Normalização
    X = normalize(X)

    # Split 80% treino / 20% teste
    split = int(0.8 * X.shape[0])
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Instanciar rede
    nn = NeuralNetwork(
        input_size=30,
        hidden_size=10,
        learning_rate=0.01
    )

    # Treinar
    nn.fit(X_train, y_train, epochs=2000)

    # Testar
    y_pred = nn.predict(X_test)

    acc, prec, rec, f1 = metrics(y_test, y_pred)

    print("\nResultados no conjunto de teste:")
    print(f"Acurácia : {acc:.4f}")
    print(f"Precisão : {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")


