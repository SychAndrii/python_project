import os
from keras.models import Sequential
from keras.layers import Lambda, Conv2D, Dense, Flatten
from keras.optimizers import Adam

def save_model(model, out_dir: str, filename: str = "model.h5") -> str:
    """
    Save a Keras model to the specified directory.

    Parameters
    ----------
    model : keras.Model
        Trained Keras model.
    out_dir : str
        Directory to save the model file.
    filename : str
        Filename to use for saving.

    Returns
    -------
    str
        Full path to the saved model file.
    """
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, filename)
    model.save(model_path)
    print(f"Model saved to: {model_path}")
    return model_path


def build_nvidia_model(input_shape=(66, 200, 3), learning_rate=0.001):
    """
    Build and compile the Nvidia CNN model for steering angle prediction.
    """
    model = Sequential()
    model.add(Lambda(lambda x: x, input_shape=input_shape))  # no-op; normalization is done already

    model.add(Conv2D(24, (5, 5), strides=(2, 2), activation='relu'))
    model.add(Conv2D(36, (5, 5), strides=(2, 2), activation='relu'))
    model.add(Conv2D(48, (5, 5), strides=(2, 2), activation='relu'))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(Conv2D(64, (3, 3), activation='relu'))

    model.add(Flatten())
    model.add(Dense(1164, activation='relu'))
    model.add(Dense(100, activation='relu'))
    model.add(Dense(50, activation='relu'))
    model.add(Dense(10, activation='relu'))
    model.add(Dense(1))  # regression output: steering angle

    model.compile(loss='mse', optimizer=Adam(learning_rate=learning_rate),  metrics=['mse'])
    return model


def train_model(model, X_train, y_train, X_val, y_val,
                batch_size=64, epochs=20, out_dir="model_output"):
    """
    Train the model on preprocessed data and save the final model.
    
    Returns
    -------
    keras.callbacks.History
        History object containing training loss and validation loss per epoch.
    """
    os.makedirs(out_dir, exist_ok=True)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=batch_size,
        epochs=epochs,
        shuffle=True,
        verbose=1
    )

    return history
