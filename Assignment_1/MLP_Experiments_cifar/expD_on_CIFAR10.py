# cifar10_expD_relu_adam_l2.py
import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import confusion_matrix, classification_report

tf.random.set_seed(42); np.random.seed(42)

(X_train_full, y_train_full), (X_test, y_test) = keras.datasets.cifar10.load_data()
y_train_full = y_train_full.squeeze(); y_test = y_test.squeeze()
X_valid, X_train = X_train_full[:5000]/255.0, X_train_full[5000:]/255.0
y_valid, y_train = y_train_full[:5000],    y_train_full[5000:]
X_test = X_test/255.0

CIFAR_CLASS_NAMES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

def plot_history(h, fname):
    hist = pd.DataFrame(h.history)
    ax = hist[["loss","val_loss","accuracy","val_accuracy"]].plot(figsize=(8,5), grid=True)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Value")
    plt.savefig("learning_curves_expD_CIFAR10.png", dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved learning curves to learning_curves_expD_CIFAR10.png")

print("\n=== CIFAR-10: Experiment D (ReLU + Adam 0.001 + L2=1e-4) ===")
reg = keras.regularizers.l2(1e-4)
model = keras.Sequential([
    keras.Input(shape=(32,32,3)),
    keras.layers.Flatten(),
    keras.layers.Dense(300, activation="relu", kernel_regularizer=reg),
    keras.layers.Dense(100, activation="relu", kernel_regularizer=reg),
    keras.layers.Dense(10, activation="softmax"),
])

model.compile(loss="sparse_categorical_crossentropy",
              optimizer=keras.optimizers.Adam(learning_rate=0.001),
              metrics=["accuracy"])

ckpt = keras.callbacks.ModelCheckpoint("cifar_expD_relu_l2.keras", save_best_only=True)
es   = keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)

h = model.fit(X_train, y_train, epochs=30, batch_size=128,
              validation_data=(X_valid, y_valid),
              callbacks=[ckpt, es], verbose=2)

plot_history(h, "learning_curves_expD_CIFAR10.png")

test_acc = model.evaluate(X_test, y_test, verbose=0)[1]
print(f"[CIFAR ExpD] best val_acc={max(h.history['val_accuracy']):.4f} | test_acc={test_acc:.4f}")

y_pred = model.predict(X_test, verbose=0).argmax(axis=1)
cm = confusion_matrix(y_test, y_pred)
print(pd.DataFrame(cm, index=CIFAR_CLASS_NAMES, columns=CIFAR_CLASS_NAMES))
print("\nClassification report:\n",
      classification_report(y_test, y_pred, target_names=CIFAR_CLASS_NAMES))