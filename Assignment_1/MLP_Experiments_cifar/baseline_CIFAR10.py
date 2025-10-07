# cifar10_baseline_relu_sgd.py
import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import confusion_matrix, classification_report

tf.random.set_seed(42); np.random.seed(42)

# Loading data CIFAR-10
(X_train_full, y_train_full), (X_test, y_test) = keras.datasets.cifar10.load_data()
y_train_full = y_train_full.squeeze(); y_test = y_test.squeeze()

X_valid, X_train = X_train_full[:5000]/255.0, X_train_full[5000:]/255.0
y_valid, y_train = y_train_full[:5000],    y_train_full[5000:]
X_test = X_test/255.0

CIFAR_CLASS_NAMES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

print("Train", X_train.shape, y_train.shape)
print("Valid", X_valid.shape, y_valid.shape)
print("Test ", X_test.shape,  y_test.shape)

def plot_history(history, fname):
    hist = pd.DataFrame(history.history)
    ax = hist[["loss","val_loss","accuracy","val_accuracy"]].plot(figsize=(8,5), grid=True)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Value")
    plt.savefig("learning_curves_baseline_CIFAR10.png", dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved learning curves to learning_curves_baseline_CIFAR10.png")

# Baseline model
model = keras.Sequential([
    keras.Input(shape=(32,32,3)),
    keras.layers.Flatten(),
    keras.layers.Dense(300, activation="relu"),
    keras.layers.Dense(100, activation="relu"),
    keras.layers.Dense(10, activation="softmax"),
])

model.compile(loss="sparse_categorical_crossentropy",
              optimizer=keras.optimizers.SGD(learning_rate=0.01),
              metrics=["accuracy"])

ckpt = keras.callbacks.ModelCheckpoint("cifar_baseline.keras", save_best_only=True)
es   = keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)

history = model.fit(X_train, y_train, epochs=30, batch_size=128,  # batch a bit larger for CIFAR
                    validation_data=(X_valid, y_valid),
                    callbacks=[ckpt, es], verbose=2)

plot_history(history, "learning_curves_baseline_CIFAR10.png")

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"[CIFAR Baseline] best val_acc={max(history.history['val_accuracy']):.4f} | test_acc={test_acc:.4f}")

y_pred = model.predict(X_test, verbose=0).argmax(axis=1)
cm = confusion_matrix(y_test, y_pred)
print(pd.DataFrame(cm, index=CIFAR_CLASS_NAMES, columns=CIFAR_CLASS_NAMES))
print("\nClassification report:\n",
      classification_report(y_test, y_pred, target_names=CIFAR_CLASS_NAMES))