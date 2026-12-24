# Flood vs Non-Flood Image Classification

Binary image classification of **flooded** vs **non-flooded** scenes using a custom CNN and a transfer-learning model (MobileNetV2), including an investigation of a shortcut-learning problem found in the dataset.

## Course Information

| | |
|---|---|
| Course | Digital Image Processing Lab (7DCSE 440) |
| Instructor | Jannatul Naima |
| Project | Group Project: Binary Image Classification |

## Team

| Name | Student ID |
|---|---|
| Md. Saidul Islam | 243000822E |
| Mir Mosarrof Hossen | 243002222E |

## 1. What this project does

Given a photo of a scene, the model predicts whether it shows a **flooded** area or a **normal (non-flooded)** area. We trained three models and compared them:

1. **Custom CNN** (baseline, built from scratch)
2. **MobileNetV2 v1** (transfer learning)
3. **MobileNetV2 v2** (transfer learning, trained with blur/compression augmentation to reduce a shortcut we discovered)

Flooding is a recurring problem in Bangladesh, so automatic flood detection from photos is a relevant use case.

## 2. Dataset

- **Name:** Flood Classification Dataset (Kaggle, uploaded by `roham1`)
- **Link:** https://www.kaggle.com/datasets/roham1/flood-classification-dataset
- **License:** CC0: Public Domain
- **Size:** 3,000 images, 1,500 per class (`Flood`, `Non_Flood`), perfectly balanced
- **Origin:** According to its Kaggle page, it is part of the *Flood Classification Dataset* by Dhawal Srivastava (https://www.kaggle.com/datasets/dhawalsrivastava2583/flood-classification-dataset), which combines two public datasets: *FloodIMG* and *Flooded Images Dataset* by Armaan Oajay. Please cite the original datasets as well.

The dataset is **not** included in this repository because of its size (about 1.8 GB). Download it from the link above.

## 3. Preprocessing and augmentation

- **Split:** stratified 70 / 15 / 15 (train 2,100 / validation 450 / test 450), `random_state=42`. Test images are never used during training.
- **Resize:** every image is resized to 224 x 224.
- **Normalization:** pixel values are rescaled inside the model (0-1 for the CNN, -1 to 1 for MobileNetV2).
- **Augmentation (training only):** random horizontal flip, rotation (0.1), zoom (0.1), contrast (0.1).
- **v2 only:** random blur (image shrunk to 20-100% of its size and scaled back, applied with probability 0.7) and random JPEG compression (quality 20-95), applied to **both** classes.

Examples of augmented training images:

![Augmented samples](results/augmented_samples.png)

## 4. Models

### Custom CNN
Input 224x224x3, Rescaling(1/255), then four Conv2D + MaxPooling blocks (32, 64, 128, 128 filters, 3x3, ReLU), Flatten, Dropout(0.5), Dense(128, ReLU), Dense(1, sigmoid).

### MobileNetV2 (v1 and v2)
MobileNetV2 pretrained on ImageNet (frozen), followed by GlobalAveragePooling2D, Dropout(0.3) and Dense(1, sigmoid).

### Training
- Loss: binary cross-entropy, optimizer: Adam
- Custom CNN: up to 20 epochs, EarlyStopping (patience 4, best weights restored)
- MobileNetV2 v1: up to 10 epochs, EarlyStopping (patience 3)
- MobileNetV2 v2: up to 12 epochs, EarlyStopping (patience 3), trained with the blur/compression augmentation
- Hardware: Google Colab, T4 GPU

## 5. Results

### Test set (450 images, never seen during training)

| Model | Test accuracy | Wrong predictions |
|---|---|---|
| Custom CNN | about 97.1% | 13 |
| MobileNetV2 v1 | 99.78% | 1 |
| MobileNetV2 v2 | 98.89% | n/a |

### Test set after blurring/compressing both classes

| Model | Accuracy |
|---|---|
| MobileNetV2 v1 | 90.0% |
| MobileNetV2 v2 | 94.89% |

### Plots

**Custom CNN**

![CNN curves](results/cnn_curves.png)
![CNN confusion matrix](results/cnn_confusion_matrix.png)

**MobileNetV2 v1**

![MobileNet curves](results/mobilenet_curves.png)
![MobileNet confusion matrix](results/mobilenet_confusion_matrix.png)

**Sample predictions (MobileNetV2 v1)**

![Sample predictions](results/sample_predictions.png)

Note: the training curves and confusion matrix of MobileNetV2 v2 were not saved (the Colab session was reset after training), so v2 is reported with the numbers above only.

## 6. Error analysis

The custom CNN made 13 mistakes on the test set, all of them **non-flood images predicted as flood** (no flood image was missed). The mistakes are dominated by wet or shiny roads, stormy water and cloudy skies, mountains and forests, and a stone building. These scenes share dark, gray or watery textures with flood images.

![CNN errors](results/cnn_errors.png)
![MobileNet errors](results/mobilenet_errors.png)

## 7. Shortcut learning discovered (important finding)

Our first MobileNetV2 reached 99.78% test accuracy, but it did not work on real photos we collected ourselves. We found why:

- In the dataset, all `Non_Flood` images are small (224x224) and low quality, while `Flood` images are large and sharp.
- Some `Flood` images contain USGS logos or text captions, and `Non_Flood` images are mostly landscapes (sea, mountains, forests, buildings).
- When we blurred 4 real flood photos on purpose, the predicted flood probability dropped from about 0.93-1.00 to about 0.01-0.12. This indicates that the model relies partly on image sharpness and quality, not only on flood content (our interpretation of this experiment).

To reduce this, MobileNetV2 v2 was trained with random blur and JPEG compression on both classes. It improved on blurred test images (90.0% to 94.89%) with a small loss on clean test images (99.78% to 98.89%).

### External test (11 photos we collected: 4 flood, 7 non-flood)

| Model | Correct |
|---|---|
| MobileNetV2 v1 | 4 / 11 |
| MobileNetV2 v2 | 6 / 11 |

![External test](results/external_test.png)

Raw numbers: `results/external_test_results.csv`

## 8. Limitations

- Test accuracy is high mainly because the dataset is easy and contains shortcuts (image quality, logos, scene type). It does not mean the model works well on all real-world photos.
- On our external photos the models labelled calm rivers, a busy Dhaka intersection and a highway as flood, so false alarms are common on real images.
- `Non_Flood` lacks hard negatives (calm rivers, ponds, wet roads, cities).
- The external test set is very small (11 images), so these numbers are only indicative.
- Future work: add hard negative images, collect Bangladesh-specific photos, train with consistent image quality for both classes, and use Grad-CAM to inspect what the model looks at.

## 9. How to run

1. Open `flood_classification.ipynb` in Google Colab and select a **GPU runtime** (Runtime, Change runtime type, T4 GPU).
2. Download the dataset from the Kaggle link above, zip it, and upload it to Google Drive (the notebook expects `flood_data.zip` in `My Drive`).
3. Run the cells in order. They mount Drive, unzip the data, split it, train the models and save the plots.

Main dependencies: `tensorflow`, `scikit-learn`, `matplotlib`, `numpy`, `pillow`. All of them are preinstalled in Colab. Our runs used TensorFlow 2.22 on Colab.

## 10. Saved models

| File | Notes |
|---|---|
| `models/best_mobilenet.keras` | MobileNetV2 v1 |
| `models/best_mobilenet_v2.keras` | MobileNetV2 v2 |
| `best_cnn.keras` (29.8 MB) | Custom CNN. Too large for a normal GitHub upload, so it is hosted on Google Drive: [Download from Google Drive](https://drive.google.com/file/d/15Bt6DZEYNhxfog51nbIZtZv0uOolqra3/view?usp=sharing) |

Load a model and predict:

    import tensorflow as tf, numpy as np
    from PIL import Image

    model = tf.keras.models.load_model("models/best_mobilenet_v2.keras")
    img = Image.open("photo.jpg").convert("RGB").resize((224, 224))
    x = np.expand_dims(np.array(img, dtype="float32"), 0)
    p = float(model.predict(x)[0][0])
    print("Flood" if p > 0.5 else "Non_Flood", p)

## 11. Repository structure

    flood-vs-nonflood-classifier/
    |-- README.md
    |-- flood_classification.ipynb
    |-- models/      (MobileNetV2 v1 and v2)
    |-- results/     (curves, confusion matrices, errors, sample predictions, external test)

## 12. Acknowledgements and citations

- Dataset: *Flood Classification Dataset* (roham1, Kaggle), derived from the dataset of Dhawal Srivastava (Kaggle), which combines *FloodIMG* and Armaan Oajay's *Flooded Images Dataset*.
- MobileNetV2 weights pretrained on ImageNet, via TensorFlow / Keras.
