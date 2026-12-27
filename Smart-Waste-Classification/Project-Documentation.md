# WASTE CLASSIFICATION USING DEEP LEARNING
## Complete Project Documentation

**Project Type:** Deep Learning – Image Classification  
**Model:** Custom Convolutional Neural Network (CNN)  
**Framework:** TensorFlow and Keras  
**Platform:** Google Colab  
**Programming Language:** Python  
**Number of Classes:** 4  
**Image Resolution:** 384 × 384 pixels

# Project Overview

## Introduction

Waste management is an important environmental challenge. Different types of waste require different disposal and recycling processes. However, manually identifying and separating waste can be time-consuming and inconsistent.

This project develops an image classification system that uses Deep Learning to automatically identify four categories of waste:

1. Plastic
2. Paper
3. Metal
4. Glass

The system takes an image as input, processes it using a trained Convolutional Neural Network (CNN), and predicts which waste category the image belongs to.

For example:

- If a user uploads an image of a plastic bottle, the model should predict Plastic.
- If a user uploads an image of a newspaper, the model should predict Paper.
- If a user uploads an image of an aluminium can, the model should predict Metal.
- If a user uploads an image of a glass bottle, the model should predict Glass.

The main objective is to develop an image classification model that can learn visual patterns from waste images and classify previously unseen images.

## Problem Statement

Traditional waste segregation often requires manual identification of waste materials. Manual classification can be inefficient, particularly when dealing with large quantities of waste.

The problem addressed by this project is:

**How can Deep Learning and image processing techniques be used to automatically classify waste images into different material categories?**

The proposed solution uses a CNN-based image classification model trained on labelled waste images.

## Project Objectives

The objectives are:

- To understand and explore a real-world waste image dataset.
- To select relevant waste categories.
- To perform image preprocessing and normalization.
- To encode categorical labels into numerical values.
- To create an efficient TensorFlow data pipeline.
- To develop a custom CNN architecture.
- To train the model using labelled images.
- To evaluate the model using appropriate classification metrics.
- To experiment with data augmentation and class weighting.
- To build an image prediction system using the trained model.

# Dataset Collection and Understanding

## Dataset Source

The project uses the Kaggle dataset:

**Garbage Classification V2**

The dataset was downloaded in Google Colab using the Kaggle dataset access mechanism.

Dataset location:

`/kaggle/input/garbage-classification-v2`

The downloaded dataset contained three image directories:

- `standardized_384`
- `standardized_256`
- `original`

These directories represent different versions of the image dataset.

## Why Did We Select standardized_384?

We selected the `standardized_384` directory.

The reason was to work with a consistent image resolution of 384 × 384 pixels.

Consistent image dimensions are important because CNN models generally expect input images to have the same height, width, and number of colour channels.

We did not combine all three directories because they contain alternative versions of the dataset. Combining them without checking for duplicate or related images could introduce data leakage or duplicate samples.

## Selection of Four Classes

The dataset contained multiple waste categories. For this project, we selected four classes:

| Category | Number of Images |
|---|---:|
| Plastic | 1,597 |
| Paper | 1,336 |
| Metal | 930 |
| Glass | 1,736 |
| **Total** | **5,599** |

### Why Did We Select Only Four Classes?

Working with four categories allows us to develop and evaluate a focused classification system.

It also makes it easier to understand class-wise model performance and identify which materials are difficult for the model to distinguish.

For example, a model may find it easier to recognize a transparent glass bottle than a small metal object.

# Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed before model training to understand the dataset and identify potential data quality issues.

## Dataset Structure Inspection

We inspected the dataset directories and checked the availability of the selected category folders.

**Why did we do this?**

To ensure that the dataset was downloaded correctly and that the selected image folders were accessible.

Without this step, missing folders or incorrect file paths could cause errors during training.

## Image Visualization

We displayed sample images from all four categories.

**Why did we do this?**

Image visualization helps us understand what the model will learn from.

It can reveal:

- Whether the images actually represent their assigned classes.
- Whether images have different backgrounds.
- Whether objects are centred or positioned differently.
- Whether images contain unusual borders or padding.
- Whether some labels appear ambiguous.

**Example:**

A photograph of a plastic bottle should belong to the Plastic category. If the image contains a glass bottle but is labelled Plastic, it may represent label noise.

Visual inspection helps identify such potential problems.

## Image Dimension Verification

We checked the dimensions of the dataset images.

**Observed result:**

384 × 384 pixels.

**Why is this important?**

CNN models process numerical image tensors. Consistent dimensions ensure that images can be combined into batches and passed through the network.

For example:

An RGB image of 384 × 384 pixels contains three colour channels:

- Red
- Green
- Blue

Its tensor shape is:

`(384, 384, 3)`

## Image Colour Mode Verification

All 5,599 selected images were found to use RGB colour mode.

**Why RGB?**

RGB represents an image using three colour channels. This allows the model to learn colour-related features in addition to shapes and textures.

For example, a green plastic bottle and a transparent glass bottle may have different visual patterns.

## Image Format Verification

All selected images were JPEG files.

This allowed us to use TensorFlow's JPEG decoding functionality during image loading.

## Corrupted Image Detection

We checked whether the dataset contained unreadable or corrupted image files.

**Observed result:**

- Total images checked: 5,599
- Valid images: 5,599
- Corrupted images: 0

**Why did we perform this check?**

A corrupted image may cause the image-loading pipeline to fail during training.

Removing or identifying invalid files before training helps prevent unexpected runtime errors.

# Class Distribution Analysis

Class distribution analysis helps us understand how many images belong to each category.

## Class Distribution Results

| Class | Images | Percentage |
|---|---:|---:|
| Plastic | 1,597 | 28.52% |
| Paper | 1,336 | 23.86% |
| Metal | 930 | 16.61% |
| Glass | 1,736 | 31.01% |

Glass was the majority class, while Metal was the minority class.

The ratio between the largest and smallest classes was approximately 1.87:1.

## What Is Class Imbalance?

Class imbalance occurs when some categories contain significantly more training examples than others.

For example:

If a dataset contains:

- 1,700 Glass images
- 900 Metal images

The model receives more examples of Glass than Metal.

This may influence how well the model learns each category.

## Why Did We Retain All Images?

We retained all 5,599 images without initially applying oversampling or undersampling.

**Reason:**

The class imbalance was not extremely severe, and removing valid images would reduce the amount of information available for training.

We decided to monitor class-wise Precision, Recall, and F1-score before applying balancing techniques.

# Dataset Splitting

After exploring the dataset, we divided it into three separate subsets.

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 3,919 | 70% |
| Validation | 840 | 15% |
| Testing | 840 | 15% |
| **Total** | **5,599** | **100%** |

## Training Dataset

The training dataset is used to teach the model.

The model processes training images, calculates predictions, compares predictions with actual labels, and updates its internal parameters.

**Example:**

If a plastic bottle is incorrectly predicted as Glass, the model calculates its loss and adjusts its parameters to improve future predictions.

## Validation Dataset

The validation dataset is used to monitor model performance during training.

It helps us understand whether the model is learning patterns that generalize beyond the training images.

Validation data is not used to directly update model weights.

## Testing Dataset

The test dataset is reserved for final performance evaluation.

It contains images that were not used for training or validation.

This provides a more independent estimate of how well the model performs on unseen data.

## Why Did We Use Stratified Splitting?

We used `train_test_split` with the `stratify` parameter.

Stratified splitting maintains approximately the same class proportions in all three subsets.

For example, if Glass represents around 31% of the complete dataset, it should represent approximately the same proportion in training, validation, and testing.

We also used `random_state=42` to make the split reproducible.

# Image Preprocessing

Image preprocessing converts raw images into a format suitable for deep learning.

## Image Resizing

The images were configured to use:

`IMAGE_SIZE = (384, 384)`

**Why?**

CNN models require consistent input dimensions.

Resizing ensures that all images have the expected dimensions before entering the network.

## Image Normalization

Pixel values in ordinary RGB images generally range from 0 to 255.

We normalized pixel values by dividing them by 255.

**Formula:**

Normalized Pixel = Original Pixel / 255

Example:

If a pixel value is 128:

128 / 255 = 0.502 approximately.

The resulting pixel range becomes:

0 to 1.

**Why normalize images?**

Normalization provides a consistent numerical input scale. It can help the optimization process during neural network training.

## Image Data Type

Images were converted into `float32`.

This is commonly used for neural network calculations and allows the model to process normalized floating-point pixel values.

# Label Encoding

Machine learning models operate on numerical values rather than ordinary text labels.

Therefore, we converted the four category names into integer values using `LabelEncoder`.

## Label Mapping

| Original Label | Encoded Label |
|---|---:|
| Glass | 0 |
| Metal | 1 |
| Paper | 2 |
| Plastic | 3 |

## Why Did We Use Label Encoding?

Consider the following labels:

`Glass, Metal, Paper, Plastic`

The model cannot directly use these text values as numerical training targets.

Label encoding converts them into integers.

For example:

`Plastic → 3`

The model then learns to predict the correct encoded class.

**Important:** These numerical values are category identifiers, not rankings. Plastic is not greater than Glass simply because its encoded value is 3.

# TensorFlow Data Pipeline

We created a data pipeline using TensorFlow's `tf.data` API.

The pipeline performs:

1. Reading image files.
2. Decoding JPEG images.
3. Resizing images.
4. Converting images to floating-point values.
5. Normalizing pixel values.
6. Combining images into batches.
7. Prefetching batches.

## Why Use a Data Pipeline?

Loading all images manually into memory can be inefficient.

A TensorFlow data pipeline allows images to be processed and supplied to the model in batches.

## Batch Processing

We selected:

`BATCH_SIZE = 32`

This means the model processes 32 images in one batch.

For 3,919 training images:

3,919 / 32 = approximately 123 batches.

The last batch contains fewer than 32 images.

## Shuffling

We shuffled the training dataset before batching.

Shuffling changes the order in which training examples are presented.

**Why?**

If images are always presented in the same order, the model may learn from an undesirable sequence of examples.

Shuffling improves the randomness of training batches.

## Prefetching

We used `tf.data.AUTOTUNE` for parallel processing and prefetching.

Prefetching allows data preparation to overlap with model execution, which can improve input pipeline efficiency.

# Data Augmentation

Data augmentation generates modified versions of training images using transformations.

We defined the following augmentation operations:

| Operation | Configuration | Purpose |
|---|---|---|
| Random Flip | Horizontal | Changes object orientation |
| Random Rotation | 0.08 | Introduces rotational variation |
| Random Zoom | 0.10 | Introduces scale variation |
| Random Contrast | 0.10 | Changes contrast slightly |

## Why Is Data Augmentation Used?

A model can overfit if it learns specific visual details from the training images instead of learning general patterns.

Data augmentation introduces controlled variations in training images.

For example:

The same plastic bottle may appear slightly rotated or at a different scale.

The model is encouraged to recognize the bottle despite these variations.

## Important Experimental Detail

The augmentation pipeline was initially defined separately.

It was subsequently integrated into the second CNN experiment, called the Improved CNN.

The original CNN used for the first training experiment did not have this augmentation pipeline integrated into its architecture.

This distinction is important when comparing the two models.

# Deep Learning Model Development

## What Is Deep Learning?

Deep Learning is a branch of Machine Learning that uses neural networks containing multiple layers.

These layers learn patterns from data.

For image classification, a neural network can learn:

- Edges
- Shapes
- Textures
- Object parts
- More complex visual patterns

## Why Did We Select CNN?

CNN stands for Convolutional Neural Network.

CNNs are particularly useful for image-related tasks because they learn spatial features directly from image pixels.

Instead of manually defining every feature, the model learns useful representations during training.

For example:

A CNN may learn that a bottle has a particular outline, while a metal can has a different shape and texture.

## Original CNN Architecture

We developed a custom Sequential CNN model.

Its architecture consists of four convolutional blocks followed by a classification head.

### Block 1

- Conv2D: 32 filters
- Kernel size: 3 × 3
- Batch Normalization
- Max Pooling: 2 × 2

**Purpose:**

The first convolutional block learns basic visual features such as edges, boundaries, and simple textures.

### Block 2

- Conv2D: 64 filters
- Kernel size: 3 × 3
- Batch Normalization
- Max Pooling: 2 × 2

**Purpose:**

This block learns more detailed patterns by combining basic visual features.

### Block 3

- Conv2D: 128 filters
- Kernel size: 3 × 3
- Batch Normalization
- Max Pooling: 2 × 2

**Purpose:**

The network learns increasingly complex patterns and object structures.

### Block 4

- Conv2D: 256 filters
- Kernel size: 3 × 3
- Batch Normalization
- Max Pooling: 2 × 2

**Purpose:**

The deeper block learns higher-level visual representations that help distinguish between waste categories.

## Batch Normalization

Batch Normalization normalizes intermediate activations within the network.

**Why did we use it?**

It can improve training stability and help neural networks optimize more effectively.

## Max Pooling

Max Pooling reduces the spatial dimensions of feature maps.

For example, a 2 × 2 pooling operation reduces the height and width of a feature map.

**Why?**

It reduces computation and helps the model retain strong local features.

## Global Average Pooling

Global Average Pooling converts each feature map into a single average value.

Instead of flattening every feature-map element into a large vector, it summarizes each feature map.

**Why?**

It reduces the number of parameters in the classification head and can help reduce overfitting.

## Dropout

We used:

- Dropout 0.40
- Dropout 0.30

Dropout randomly disables a proportion of units during training.

**Why?**

It helps prevent the network from becoming overly dependent on particular neurons.

## Dense Layer

We added a Dense layer with 128 neurons and ReLU activation.

This layer combines the extracted image features before final classification.

## Output Layer

The final layer contains four neurons with Softmax activation.

Each neuron represents one waste category.

For example, a prediction might produce:

- Glass: 0.10
- Metal: 0.05
- Paper: 0.15
- Plastic: 0.70

The highest probability is Plastic, so the predicted category is Plastic.

Softmax converts the model's output scores into a probability distribution that sums to approximately 1.

# Model Compilation

After building the CNN, we compiled it using:

- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: Sparse Categorical Crossentropy
- Evaluation Metric: Accuracy

## Adam Optimizer

Adam is an optimization algorithm that updates the model's weights during training.

It uses adaptive learning rates for different parameters.

**Why did we use it?**

Adam is widely used for neural network training and provides a practical starting point for optimization.

## Learning Rate

The learning rate controls how much the model's parameters are adjusted during optimization.

Our initial learning rate was 0.001.

A learning rate that is too high may cause unstable learning, while a very low learning rate may make training slow.

## Sparse Categorical Crossentropy

We used Sparse Categorical Crossentropy because our target labels were integer encoded.

For example:

Glass = 0  
Metal = 1  
Paper = 2  
Plastic = 3

This loss function compares the predicted class probabilities with the actual integer class label.

## Accuracy

Accuracy measures the proportion of correctly classified images.

Formula:

Accuracy = Correct Predictions / Total Predictions

# Training Callbacks

We configured three callbacks.

## EarlyStopping

Configuration:

- Monitor: `val_loss`
- Patience: 5
- Restore best weights: True

EarlyStopping monitors validation loss.

If validation loss does not improve for five consecutive epochs, training can stop.

Restoring the best weights ensures that the model returns to the best observed validation state.

## ReduceLROnPlateau

Configuration:

- Monitor: `val_loss`
- Factor: 0.5
- Patience: 2
- Minimum learning rate: 0.0000001

If validation loss stops improving, the learning rate is reduced.

For example:

0.001 × 0.5 = 0.0005

A lower learning rate can help the model make smaller updates during later training.

## ModelCheckpoint

We used ModelCheckpoint to save the model whenever validation loss improved.

The best model was saved at:

`/content/waste_classification_models/best_waste_cnn.keras`

**Why?**

If later epochs perform worse, the best-performing checkpoint remains available.

# Original CNN Training Results

We trained the original CNN using:

- Training images: 3,919
- Validation images: 840
- Epochs: 30
- Batch size: 32

Observed results:

| Metric | Result |
|---|---:|
| Epochs Completed | 30 |
| Best Validation Accuracy | 83.21% |
| Best Validation Loss | 0.5074 |
| Best Accuracy Epoch | 29 |
| Best Loss Epoch | 29 |

## Training Accuracy Graph

The training accuracy increased throughout the training process.

Validation accuracy showed fluctuations during early epochs but became more stable later.

**Interpretation:**

The model learned useful image features over successive epochs.

## Training Loss Graph

Training loss and validation loss decreased overall.

Validation loss experienced a large temporary spike around an early epoch, followed by improvement.

**Interpretation:**

The model's prediction errors generally reduced as training progressed.

The difference between training and validation accuracy suggests that mild overfitting may be present.

# Model Evaluation

After training, we evaluated the original CNN using the reserved test dataset.

The test dataset contained 840 images.

## Test Accuracy

Observed test accuracy:

**81.43%**

This means that the model correctly classified approximately 81.43% of the test images.

Approximately:

840 × 0.8143 = 684 correctly classified images.

The exact correct prediction count should be taken from the confusion matrix.

## Precision

Precision measures how many predictions made for a particular category were actually correct.

Formula:

Precision = TP / (TP + FP)

Example:

Suppose the model predicts 100 images as Plastic, and 80 of them are actually Plastic.

Precision = 80 / 100 = 80%

High precision means fewer false positive predictions for that category.

## Recall

Recall measures how many actual images of a category the model successfully identifies.

Formula:

Recall = TP / (TP + FN)

Example:

Suppose the test dataset contains 100 actual Metal images and the model correctly identifies 70.

Recall = 70 / 100 = 70%

High recall means fewer actual examples are missed.

## F1-Score

F1-score combines Precision and Recall using their harmonic mean.

Formula:

F1 = 2 × (Precision × Recall) / (Precision + Recall)

It is useful when both false positives and false negatives matter.

## Classification Report

The original CNN produced the following results:

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Glass | 79.56% | 83.52% | 81.50% | 261 |
| Metal | 84.35% | 69.78% | 76.38% | 139 |
| Paper | 79.40% | 92.04% | 85.25% | 201 |
| Plastic | 84.40% | 76.99% | 80.53% | 239 |

Overall:

- Accuracy: 81.43%
- Macro F1-score: 80.91%
- Weighted F1-score: 81.27%

## Understanding the Results

### Glass

Glass achieved 83.52% recall.

The model successfully identified most of the actual Glass images.

### Metal

Metal achieved 84.35% precision but only 69.78% recall.

This indicates that predictions made as Metal were often correct, but the model missed a noticeable proportion of actual Metal images.

Metal is therefore an important category for future improvement.

### Paper

Paper achieved the highest F1-score of 85.25% and recall of 92.04%.

The model identified a large proportion of actual Paper images.

### Plastic

Plastic achieved 84.40% precision and 76.99% recall.

The model performed reasonably well but still missed some actual Plastic images.

# Model Improvement Experiment

After evaluating the original CNN, we performed a second experiment.

The purpose was to investigate whether data augmentation and class weighting could improve classification performance.

## Class Weight Calculation

We calculated class weights using Scikit-learn's `compute_class_weight` function.

Class weights give more importance to categories with fewer training examples.

The balanced class weight formula is:

Weight = Total Samples / (Number of Classes × Samples in Class)

For this project, Metal had fewer training examples than Glass.

Therefore, balanced weighting assigned greater importance to Metal during training.

## Augmentation Integration

We integrated the previously created augmentation pipeline into the second CNN architecture.

This included:

- Random horizontal flipping
- Random rotation
- Random zoom
- Random contrast

## Improved CNN Architecture

The second model used the same general CNN structure as the original model but included integrated augmentation.

We also used the calculated class weights during training.

## Improved CNN Results

| Metric | Original CNN | Improved CNN |
|---|---:|---:|
| Best Validation Accuracy | 83.21% | 71.90% |
| Best Validation Loss | 0.5074 | 0.7390 |

The improved CNN achieved lower validation accuracy and higher validation loss.

Therefore, the experiment did not produce an improvement.

## Why Did We Select the Original CNN?

We selected the original CNN because it demonstrated better validation performance.

This is an important part of machine learning experimentation: a more complex training strategy does not automatically produce a better model.

Possible reasons for the lower performance include:

- The augmentation transformations may have been too strong or unsuitable for some images.
- Class weighting may have changed the balance of optimization.
- The combination of both changes may have made training more difficult.

These are possible explanations, not confirmed causes.

A future experiment could isolate augmentation and class weighting separately to determine which change affected performance.

**Important:** The improved CNN was not evaluated on the test dataset. Its test performance should not be assumed or compared with the original model's test accuracy.

# Final Model Selection and Saving

Based on validation results, we selected the original CNN.

The final model was saved as:

`final_waste_classifier.keras`

Location:

`/content/waste_classification_models/final_waste_classifier.keras`

The saved model can be loaded again without retraining the network.

This is useful for deployment and future prediction tasks.

# Image Prediction System

We prepared a prediction function that accepts a new image and generates a waste category prediction.

The prediction process follows these steps:

1. Accept an image path.
2. Open the uploaded image.
3. Convert it to RGB.
4. Resize it to 384 × 384.
5. Convert pixel values into a NumPy array.
6. Normalize pixel values by dividing by 255.
7. Add a batch dimension.
8. Pass the image to the saved CNN model.
9. Obtain the four output probabilities.
10. Select the class with the highest probability.

## Example

Suppose a user uploads a plastic bottle image.

The model produces:

| Category | Predicted Probability |
|---|---:|
| Glass | 10% |
| Metal | 5% |
| Paper | 15% |
| Plastic | 70% |

The highest probability is Plastic.

Therefore:

**Predicted Category: Plastic**

**Prediction Score: 70%**

The displayed score represents the model's predicted probability, not a guarantee that the prediction is correct.

The prediction interface code was prepared in Google Colab. Its successful execution and testing with new images should be recorded after verification.

# Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Colab | Development and experimentation environment |
| TensorFlow | Deep learning framework |
| Keras | CNN architecture and training |
| NumPy | Numerical operations |
| Pandas | Dataset organisation |
| Matplotlib | Graphs and image visualization |
| Scikit-learn | Dataset splitting, label encoding and evaluation |
| PIL | Image loading and conversion |
| Kaggle | Dataset source |

# Project Results Summary

The project successfully developed and trained a custom CNN for four-category waste image classification.

Final selected model results:

| Evaluation Metric | Result |
|---|---:|
| Total Dataset Images | 5,599 |
| Training Images | 3,919 |
| Validation Images | 840 |
| Testing Images | 840 |
| Best Validation Accuracy | 83.21% |
| Test Accuracy | 81.43% |
| Macro F1-Score | 80.91% |
| Weighted F1-Score | 81.27% |
The original CNN outperformed the second experimental model on validation data.

The strongest class-wise F1-score was obtained for Paper, while Metal showed the lowest recall.

# Limitations

Although the model achieved promising results, certain limitations remain:

1. The system currently supports only four waste categories.
2. The model was trained using a specific image dataset.
3. Real-world images may contain different lighting conditions, backgrounds, object orientations, and occlusions.
4. Some images may contain ambiguous labels or visually similar materials.
5. The model may not perform equally well on waste categories that were not included during training.
6. The second model experiment did not improve validation performance.
7. The current evaluation does not establish real-world performance in an operational waste segregation environment.

# Future Scope

The project can be extended in several ways:

- Add more waste categories.
- Experiment with transfer learning architectures such as MobileNetV2, EfficientNet, and ResNet.
- Improve Metal classification through targeted error analysis.
- Experiment with different augmentation strategies.
- Collect additional real-world waste images.
- Build a Streamlit web application for image uploads and predictions.
- Deploy the model through a web service.
- Explore real-time camera-based waste classification.
- Integrate classification with an automated waste segregation mechanism.

These are proposed future improvements and should not be described as completed features.

# Conclusion

This project demonstrates the application of Deep Learning to image-based waste classification.

A custom Convolutional Neural Network was developed and trained using 5,599 images belonging to four waste categories: Plastic, Paper, Metal, and Glass.

The dataset underwent exploratory analysis, image verification, normalization, label encoding, and stratified splitting.

The original CNN achieved a validation accuracy of 83.21% and a test accuracy of 81.43%.

A second experiment using integrated data augmentation and class weighting was also conducted. However, it achieved lower validation performance, so the original CNN was selected as the final model.

The project demonstrates how CNNs can learn visual features from waste images and use them for automatic classification.

It also highlights the importance of proper preprocessing, independent testing, class-wise evaluation, and systematic experimentation when developing a Deep Learning solution.