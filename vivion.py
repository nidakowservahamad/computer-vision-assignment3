import tensorflow as tf
from tensorflow.keras import layers, models

# 1. LOAD DATA (This happens automatically over the internet)
print("Step 1: Downloading MNIST Digit Dataset...")
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. COMPUTER VISION PRE-PROCESSING
# Normalize pixel values to be between 0 and 1
x_train, x_test = x_train / 255.0, x_test / 255.0

# Reshape data to include the 'channel' (grayscale = 1)
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# 3. BUILD CONVOLUTIONAL NEURAL NETWORK (CNN)
model = models.Sequential([
    # Convolution Layer: Scans for features like edges
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)), # Reduces image size
    
    # Second Convolution Layer: Scans for complex shapes
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Flattening: Converting 2D images into 1D data for the 'brain'
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax') # 10 outputs for digits 0-9
])

# 4. COMPILE AND TRAIN
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("\nStep 2: Training the AI (Assignment 3)...")
model.fit(x_train, y_train, epochs=2) # 2 rounds is fast and accurate

# 5. FINAL ACCURACY
print("\nStep 3: Evaluating Performance...")
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f'\n--- FINAL ASSIGNMENT 3 ACCURACY: {test_acc*100:.2f}% ---')
import matplotlib.pyplot as plt

# This code picks the first 5 images from your test set and shows them
plt.figure(figsize=(10, 4))
for i in range(5):
    plt.subplot(1, 5, i+1)
    # Reshape the data back to a 28x28 square image
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title(f"AI: {y_test[i]}")
    plt.axis('off')
plt.show() # THIS COMMAND OPENS THE WINDOW