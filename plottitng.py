import os
import pandas as pd
import matplotlib.pyplot as plt

def plot_training_loss(history, out_dir):
    """
    Plot and save training/validation loss curve.

    Parameters
    ----------
    history : keras.callbacks.History
        Training history returned by model.fit().
    out_dir : str
        Directory to save the figure.

    Returns
    -------
    str
        Path to saved loss plot.
    """
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "training_loss.png")

    plt.figure(figsize=(10, 5))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title("Loss During Training")
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()

    print(f"Saved training loss plot to: {fig_path}")
    return fig_path

def plot_steering_histogram(df,
                            out_dir,
                            bins = 50,
                            show = True):
    """
    Plot and save the steering-angle histogram of the original dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Original dataset (no augmentation).
    out_dir : str
        Directory to save the figure.
    bins : int
        Number of histogram bins.
    show : bool
        If True, display the figure interactively.

    Returns
    -------
    str
        Path to the saved PNG figure.
    """
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "steering_hist_before.png")

    plt.figure(figsize=(10, 6))
    plt.hist(df["steering"].values, bins=bins, edgecolor="black")
    plt.title("Steering Angle Distribution (ORIGINAL)")
    plt.xlabel("Steering Angle"); plt.ylabel("Frequency")
    plt.grid(True); plt.tight_layout()
    plt.savefig(fig_path, dpi=120)
    if show:
        plt.show()
    plt.close()

    print(f"Saved original steering histogram to: {fig_path}")
    return fig_path