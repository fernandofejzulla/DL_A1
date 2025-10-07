import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"  # reduce TF noise
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import confusion_matrix, classification_report

tf.random.set_seed(42); np.random.seed(42)  # reproducibility

# Loading Fashion MNIST
fashion_mnist = tf.keras.datasets.fashion_mnist
(x_train_full, y_train_full), (x_test, y_test) = fashion_mnist.load_data()

# Normalize + split
x_valid, x_train = x_train_full[:5000] / 255.0, x_train_full[5000:] / 255.0
y_valid, y_train = y_train_full[:5000],      y_train_full[5000:]
x_test = x_test / 255.0

FMNIST_CLASS_NAMES = [
    "T-shirt/Top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

print("Train", x_train.shape, y_train.shape)
print("Valid", x_valid.shape, y_valid.shape)
print("Test ", x_test.shape,  y_test.shape)

def plot_history(history, for_script=True):
    hist = pd.DataFrame(history.history)
    ax = hist[["loss","val_loss","accuracy","val_accuracy"]].plot(figsize=(8,5), grid=True)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Value")
    if for_script:
        plt.savefig("learning_curves_Experiment_D.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved learning curves to learning_curves_Experiment_D.png")
    else:
        plt.show()

# ---------- Experiment D ----------
print("\n=== EXPERIMENT D: ReLU + Adam(0.001) + L2(1e-4), 300-100 ===")

reg = keras.regularizers.l2(1e-4)
model = keras.Sequential([
    keras.Input(shape=(28,28)),
    keras.layers.Flatten(),
    keras.layers.Dense(300, activation="relu", kernel_regularizer=reg),
    keras.layers.Dense(100, activation="relu", kernel_regularizer=reg),
    keras.layers.Dense(10, activation="softmax"),
])

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    metrics=["accuracy"]
)

ckpt = keras.callbacks.ModelCheckpoint("expD_fmnist.keras", save_best_only=True)
es   = keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)

history = model.fit(
    x_train, y_train,
    epochs=30, batch_size=64,
    validation_data=(x_valid, y_valid),
    callbacks=[ckpt, es],
    verbose=2
)

plot_history(history, for_script=True)
val_acc = max(history.history["val_accuracy"])
test_acc = model.evaluate(x_test, y_test, verbose=0)[1]
print(f"[D] best val_acc={val_acc:.4f} | test_acc={test_acc:.4f}")

# Evaluation
y_proba = model.predict(x_test, verbose=0)
y_pred = y_proba.argmax(axis=1)

cm = confusion_matrix(y_test, y_pred)
print(pd.DataFrame(cm, index=FMNIST_CLASS_NAMES, columns=FMNIST_CLASS_NAMES))
print("\nClassification report:\n",
      classification_report(y_test, y_pred, target_names=FMNIST_CLASS_NAMES))