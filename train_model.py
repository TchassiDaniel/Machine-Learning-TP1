import tensorflow as tf
from tensorflow import keras
import mlflow
import mlflow.tensorflow

# Configuration MLflow
mlflow.set_tracking_uri(uri="http://localhost:5000")
mlflow.set_experiment("MNIST_Classification")

# Chargement et préparation des données
(x_train_full, y_train_full), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train_full = x_train_full.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_val = x_train_full[54000:]
y_val = y_train_full[54000:]
x_train = x_train_full[:54000]
y_train = y_train_full[:54000]

x_train = x_train.reshape((-1, 784))
x_val = x_val.reshape((-1, 784))
x_test = x_test.reshape((-1, 784))

# Paramètres
EPOCHS = 5
BATCH_SIZE = 128

# Activation de l'autologging
mlflow.tensorflow.autolog()

with mlflow.start_run(run_name="Batch_Normalization_Experiment"):
    
    # Définition du modèle selon le Listing 3 du TP
    model = keras.Sequential([
        keras.layers.Dense(512, activation='relu', input_shape=(784,)),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(x_val, y_val)
    )

    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"Test Accuracy: {test_acc:.4f}")
    
    mlflow.log_metric("final_test_accuracy", test_acc)