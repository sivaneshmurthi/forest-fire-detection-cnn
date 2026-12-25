# Forest Fire Detection with a CNN and SMS Alerts

A computer vision system that watches a camera feed, classifies frames as **fire** or **no fire** with a convolutional neural network, and sends an SMS alert when it detects fire.

Built for the IBM Nalaiya Thiran program (2022) under the title *Emerging Methods for the Early Detection of Forest Fires*.

## How it works

```mermaid
flowchart LR
    A[Camera feed] --> B[Capture frame with OpenCV]
    B --> C[Resize to 128 x 128]
    C --> D[CNN classifier]
    D -->|No fire| A
    D -->|Fire| E[Twilio SMS and alarm sound]
    E --> A
```

## Results

| Metric | Value |
|---|---|
| Final validation accuracy (epoch 10) | 95.04% |
| Best validation accuracy (epoch 8) | 98.35% |
| Final training accuracy | 92.89% |
| Final validation loss | 0.168 |

Validation used the 121-image test set, so these numbers are a guide rather than a fully independent test.

![Training log](images/training-log.png)

SMS alert received during testing:

![SMS alert](images/sms-alert.png)

## Dataset

| Split | Images | Classes |
|---|---|---|
| Training | 454 | 2 (fire, no fire) |
| Test | 121 | 2 (fire, no fire) |

Images are scaled to the 0-1 range. Training images are also augmented with shear (0.2), zoom (0.2), rotation (up to 180 degrees) and horizontal flips.

## Model

| Layer | Details |
|---|---|
| Input | 128 x 128 x 3 |
| Conv2D | 32 filters, 3 x 3, ReLU |
| MaxPooling2D | 2 x 2 |
| Flatten | |
| Dense | 150 units, ReLU |
| Dense (output) | 1 unit, sigmoid |

Trained for 10 epochs with the Adam optimizer, binary cross-entropy loss and a batch size of 32.

## Tech stack

Python, TensorFlow/Keras, OpenCV, NumPy, Twilio API, Google Colab

## Repository contents

- **Notebooks (`.ipynb`)**: one per stage, covering image preprocessing, building and training the model, predictions, and video processing
- **`Forest_Fire.py`**: Python script for the project

## Running it

The project was trained on Google Colab with Python 3.7 and TensorFlow 2.9. Newer versions have removed some of the Keras functions it uses.

1. Install the packages:

   ```bash
   pip install tensorflow==2.9.2 keras-preprocessing opencv-python numpy pillow twilio playsound==1.2.2
   ```

2. Update the dataset and alarm sound paths, which point to the original Google Drive folder.
3. Run the notebooks in order to train the model and save it as `forest1.h5`.
4. Set your own Twilio details as environment variables:

   ```bash
   export TWILIO_ACCOUNT_SID="your_account_sid"
   export TWILIO_AUTH_TOKEN="your_auth_token"
   export TWILIO_FROM_NUMBER="your_twilio_number"
   export TWILIO_TO_NUMBER="number_to_alert"
   ```

5. Run the video detection code on a computer with a webcam. Press `a` in the video window to stop.

Credentials were moved to environment variables before this code was published.

## Known limitations

- **Scaling mismatch:** training images are scaled to 0-1, but live frames are not. Frames should be divided by 255 before prediction.
- **Strict threshold:** an alert needs a prediction of exactly 1. A threshold such as 0.5, tuned on validation data, would be more reliable.
- **Repeated alerts:** every frame classified as fire sends another SMS. A cooldown would prevent this.
- **Small dataset:** 575 images is not enough to show how the model handles sunsets, fog, smoke or night scenes.

## Future work

- Fix the scaling, threshold and repeated alerts listed above
- Use transfer learning (for example, MobileNetV2) and a larger dataset
- Report precision, recall and a confusion matrix on a separate test set
- Run the model on an edge device connected to a fixed camera or drone

## Team

Department of Electronics and Communication Engineering, Government College of Technology, Coimbatore.

- **Sivanesh M**: dataset collection, OpenCV video processing and Twilio SMS alerts
- Siva Sankar R
- Sethuraman P
- Sathish R

Preprocessing, model building and project design were shared by the whole team.
