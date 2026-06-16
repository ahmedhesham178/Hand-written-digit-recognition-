import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import confusion_matrix


print("Loading model and data...")
model = tf.keras.models.load_model("digit_recognition_model.h5")
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_test_norm = x_test.astype("float32") / 255.0
x_test_norm = np.expand_dims(x_test_norm, -1)

print("Predicting...")
y_pred_probs = model.predict(x_test_norm)
y_pred_classes = np.argmax(y_pred_probs, axis=1) # تحويل النسب لأرقام صحيحة

cm = confusion_matrix(y_test, y_pred_classes)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Confusion Matrix (AI Performance)', fontsize=16)
plt.xlabel('Predicted Label (What AI said)', fontsize=12)
plt.ylabel('True Label (Real Number)', fontsize=12)
plt.show()