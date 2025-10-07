# cnn_exp3_l2_fmnist.py
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"

import numpy as np, pandas as pd, matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report

tf.random.set_seed(42); np.random.seed(42)

# ---------- Load Fashion-MNIST ----------
(x_train_full, y_train_full), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
x_train_full = x_train_full[..., np.newaxis] / 255.0
x_test = x_test[..., np.newaxis] / 255.0
x_valid, x_train = x_train_full[:5000], x_train_full[5000:]
y_valid, y_train = y_train_full[:5000], y_train_full[5000:]

FMNIST_CLASSES = ["T-shirt/top","Trouser","Pullover","Dress","Coat",
                  "Sandal","Shirt","Sneaker","Bag","Ankle boot"]

print("Train", x_train.shape, y_train.shape)
print("Valid", x_valid.shape, y_valid.shape)
print("Test ", x_test.shape,  y_test.shape)

# ---------- Model ----------
reg = keras.regularizers.l2(1e-4)   # L2 regularization strength

model = keras.Sequential([
    keras.layers.Conv2D(32, 3, activation="relu", padding="same", input_shape=[28, 28, 1]),
    keras.layers.MaxPooling2D(2),
    keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
    keras.layers.MaxPooling2D(2),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation="relu", kernel_regularizer=reg),  # <— L2 added here
    keras.layers.Dense(10, activation="softmax"),
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

ckpt = keras.callbacks.ModelCheckpoint("cnn_exp3_l2_fmnist.keras", save_best_only=True)
es   = keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)

# ---------- Training ----------
history = model.fit(
    x_train, y_train,
    epochs=30, batch_size=64,
    validation_data=(x_valid, y_valid),
    callbacks=[ckpt, es],
    verbose=2
)

# ---------- Plot Learning Curves ----------
hist = pd.DataFrame(history.history)
ax = hist[["loss","val_loss","accuracy","val_accuracy"]].plot(figsize=(8,5), grid=True)
ax.set_xlabel("Epoch"); ax.set_ylabel("Value")
plt.savefig("learning_curves_CNN_Exp3_L2.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved learning curves to learning_curves_CNN_Exp3_L2.png")

# ---------- Evaluation ----------
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
best_val_acc = max(history.history["val_accuracy"])
print(f"[CNN Exp3 L2] best val_acc={best_val_acc:.4f} | test_acc={test_acc:.4f}")

# ---------- Classification Report ----------
y_pred = model.predict(x_test, verbose=0).argmax(axis=1)
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=FMNIST_CLASSES))