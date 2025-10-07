import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"

import numpy as np, pandas as pd, matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report

tf.random.set_seed(42); np.random.seed(42)

# Loading CIFAR-10
(X_train_full, y_train_full), (X_test, y_test) = keras.datasets.cifar10.load_data()
y_train_full = y_train_full.squeeze()
y_test = y_test.squeeze()

X_train_full = X_train_full.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
X_valid, X_train = X_train_full[:5000], X_train_full[5000:]
y_valid, y_train = y_train_full[:5000], y_train_full[5000:]

CIFAR10_CLASSES = [
    "airplane","automobile","bird","cat","deer",
    "dog","frog","horse","ship","truck"
]

print("Train", X_train.shape, y_train.shape)
print("Valid", X_valid.shape, y_valid.shape)
print("Test ", X_test.shape,  y_test.shape)

# Baseline CNN model with Dropout
model = keras.Sequential([
    keras.layers.Conv2D(32, 3, activation="relu", padding="same", input_shape=[32, 32, 3]),
    keras.layers.MaxPooling2D(2),
    keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
    keras.layers.MaxPooling2D(2),
    keras.layers.Flatten(),
    keras.layers.Dropout(0.30),                 # Experiment
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dense(10, activation="softmax"),
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

ckpt = keras.callbacks.ModelCheckpoint("cnn_exp2_dropout_cifar10.keras", save_best_only=True)
es   = keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=30, batch_size=128,
    validation_data=(X_valid, y_valid),
    callbacks=[ckpt, es],
    verbose=2
)

# Ploting learning curves
hist = pd.DataFrame(history.history)
ax = hist[["loss","val_loss","accuracy","val_accuracy"]].plot(figsize=(8,5), grid=True)
ax.set_xlabel("Epoch"); ax.set_ylabel("Value")
plt.savefig("learning_curves_CNN_Exp2_Dropout_CIFAR10.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved learning_curves_CNN_Exp2_Dropout_CIFAR10.png")

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
best_val = max(history.history["val_accuracy"])
print(f"[CNN Exp2 Dropout CIFAR-10] best val_acc={best_val:.4f} | test_acc={test_acc:.4f}")

y_pred = model.predict(X_test, verbose=0).argmax(axis=1)
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=CIFAR10_CLASSES))