# 🛣️ Self-Driving Car: End-to-End Steering Angle Prediction

## 🚧 Project Status: *Partially Functional*

> Due to time constraints and challenges with data imbalance, I was **unable to achieve reliable driving performance** in the simulator. The car tends to veer left during inference, likely due to biases in the dataset or augmentation pipeline.

Despite that, all major components of the self-driving pipeline were implemented.

---

## 📁 Project Structure

- `main.py`: Runs the full training pipeline:
  - Loads raw driving logs
  - Applies data augmentation
  - Preprocesses images (NVIDIA-style)
  - Trains a CNN (based on NVIDIA architecture)
  - Saves the model and training loss plot
- `augmentation.py`: Handles all image augmentation and CSV generation.
- `preprocess.py`: Applies cropping, resizing, RGB→YUV conversion, Gaussian blur, and normalization.
- `training.py`: Builds and trains the NVIDIA model using MSE loss.
- `io_utils.py`: Utility functions for loading/saving images, reading CSVs, and copying files.
- `plottitng.py`: Histogram of steering angles and training/validation loss visualization.
- `drive.py`: Inference script to run the trained model in the simulator via SocketIO.
- `data/`: Expected to contain `driving_log.csv` and the `IMG/` folder from the simulator.

---

## ✅ What Was Completed

### ✔️ Data Augmentation
- Added brightness, zoom, pan, rotation, and flipping.
- Configurable via `PROBS` and `RANGES`.
- All augmentation applied to the training set only.
- Augmented data is saved with updated CSVs.

### ✔️ NVIDIA Preprocessing Pipeline
- Crops top/bottom of image
- Converts to YUV
- Resizes to 66x200
- Normalizes pixel values to `[-1, 1]`

### ✔️ Training
- Model follows the official [NVIDIA end-to-end architecture](https://developer.nvidia.com/blog/deep-learning-self-driving-cars/)
- Trained using MSE loss on augmented data.
- Includes validation set split and early saving.

### ✔️ Inference
- `TestSimulation.py` receives images from the simulator, preprocesses them, and predicts steering angle in real-time.

---

## ⚠️ Known Issues

- **Inference fails to drive straight** — the car consistently turns left.
- Steering predictions are biased, likely due to:
  - Overrepresentation of left turns in the dataset.
  - Augmentation/flip not fully balancing the dataset.
  - No filtering of left-biased data (due to time).

---