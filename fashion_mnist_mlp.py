import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# 1. LOAD DATASET
print("Loading Fashion-MNIST data...")
(train_images, train_labels), (test_images, test_labels) = \
    tf.keras.datasets.fashion_mnist.load_data()

# Class names for the output labels
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# 2. DATA PRE-PROCESSING (Normalization)
# Scale pixel values from [0, 255] to [0, 1] for faster convergence
train_images = train_images / 255.0
test_images = test_images / 255.0

# 3. BUILD TOPOLOGY (Multilayer Feed-Forward Network)
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),    # Input layer: flattens 28x28 to 784
    layers.Dense(128, activation='relu'),    # Hidden Layer 1: 128 neurons
    layers.Dense(64, activation='relu'),     # Hidden Layer 2: 64 neurons
    layers.Dense(10, activation='softmax')   # Output Layer: 10 neurons (one per class)
])

# 4. COMPILE & TRAIN (Backpropagation & Optimization)
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("\nStarting Training...")
history = model.fit(train_images, train_labels, epochs=10,
                    validation_split=0.2, verbose=1)

# 5. EVALUATION
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print(f'\nFinal Test Accuracy: {test_acc*100:.2f}%')
# 6. PRESENTABLE OUTPUT: VISUALIZATION
# Plot Training vs Validation Accuracy
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Confusion Matrix for detailed performance
plt.subplot(1, 2, 2)
predictions = model.predict(test_images)
pred_labels = np.argmax(predictions, axis=1)
cm = confusion_matrix(test_labels, pred_labels)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')

plt.tight_layout()
plt.show()

# 7. FINAL REPORT
print("\nClassification Report:\n")
print(classification_report(test_labels, pred_labels, target_names=class_names))
