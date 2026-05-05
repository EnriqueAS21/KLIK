import os, struct, json, shutil
import numpy as np
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
import tf2onnx

def load_mnist(path):
    def read_images(f):
        with open(f, 'rb') as fp:
            magic, n, r, c = struct.unpack('>IIII', fp.read(16))
            return np.frombuffer(fp.read(), np.uint8).reshape(n, r, c)
    def read_labels(f):
        with open(f, 'rb') as fp:
            magic, n = struct.unpack('>II', fp.read(8))
            return np.frombuffer(fp.read(), np.uint8)
    x_train = read_images(f'{path}/train-images-idx3-ubyte/train-images-idx3-ubyte')
    y_train = read_labels(f'{path}/train-labels-idx1-ubyte/train-labels-idx1-ubyte')
    x_test  = read_images(f'{path}/t10k-images-idx3-ubyte/t10k-images-idx3-ubyte')
    y_test  = read_labels(f'{path}/t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte')
    return (x_train, y_train), (x_test, y_test)

(x_train, y_train), (x_test, y_test) = load_mnist('mnist-dataset')
x_train = x_train.astype('float32') / 255.0
x_test  = x_test.astype('float32') / 255.0
x_train = x_train[..., np.newaxis]
x_test  = x_test[..., np.newaxis]
print(f'Train: {x_train.shape} | Test: {x_test.shape}')

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(10, activation='softmax')
], name='klik_mnist')

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

print('\nEntrenando...')
model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1, verbose=1)

loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f'\nPrecision en test: {acc*100:.2f}%')

# Verificar predicciones
print('\nVerificando modelo...')
preds = model.predict(x_test[:10], verbose=0)
for i in range(10):
    print(f'  Real: {y_test[i]} | Predicho: {np.argmax(preds[i])} | Confianza: {np.max(preds[i])*100:.1f}%')

# Limpiar carpeta model
if os.path.exists('model'):
    shutil.rmtree('model')
os.makedirs('model')

# Exportar a ONNX
print('\nExportando a ONNX...')
model.export('model_saved')

# Convertir desde SavedModel
import subprocess
result = subprocess.run([
    'python3', '-m', 'tf2onnx.convert',
    '--saved-model', 'model_saved',
    '--output', 'model/klik.onnx',
    '--opset', '13'
], capture_output=True, text=True)
print(result.stdout)
print(result.stderr)
print(f'Tamaño: {os.path.getsize("model/klik.onnx")/1024/1024:.1f} MB')