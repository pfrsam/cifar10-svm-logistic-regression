# CIFAR-10 Classification: Soft-Margin SVM & Multinomial Logistic Regression

This project explores fundamental machine learning algorithms by implementing Soft-Margin Support Vector Machines (SVM) and Multinomial Logistic Regression from scratch using PyTorch. The models are trained and evaluated on the CIFAR-10 image dataset, demonstrating how core classification algorithms handle both binary and multiclass visual data.

## 🚀 Project Overview

The project is divided into two primary classification tasks:
1.  **Binary Classification:** Training a Soft-Margin SVM to distinguish between two specific classes from the CIFAR-10 dataset.
2.  **Multiclass Classification:** Implementing Multinomial Logistic Regression to classify images across all 10 CIFAR-10 categories.

By building these models using PyTorch tensors rather than relying on high-level APIs like `scikit-learn`, this notebook provides a deep dive into the mathematical mechanics and loss functions (like Hinge Loss and Cross-Entropy Loss) that drive these algorithms.

## 🛠️ Technology Stack
- **Python 3**
- **PyTorch** (for tensor operations, neural network modules, and auto-differentiation)
- **Torchvision** (for downloading, loading, and transforming the CIFAR-10 dataset)
- **NumPy** (for array operations and random seeding)
- **Matplotlib** (for visualizing the image dataset)

## 📂 File Structure
- `Multiclass_and_Binary_Classification_via_soft_margin_SVM-_and_Multiclass_classification_via_multinominal_logistic_regression_on_CIFAR10.ipynb`: The core Google Colab Jupyter Notebook containing data loading, visualization, model architectures, and training loops.

## 🧠 Model Architectures & Methodologies

### 1. Data Preparation
- Uses `torchvision.datasets` to download the CIFAR-10 dataset.
- Converts images to PyTorch tensors (`transforms.ToTensor()`).
- Utilizes `DataLoader`, `Subset`, and `random_split` to handle batching and splitting the data for the binary and multiclass tasks.

### 2. Soft-Margin SVM (Binary Classification)
- Implemented as a linear model to separate two distinct classes.
- Utilizes a custom implementation of **Hinge Loss** combined with L2 regularization to create the "soft margin," allowing for some misclassifications to achieve better generalization.

### 3. Multinomial Logistic Regression (Multiclass Classification)
- Extends standard logistic regression to handle 10 output classes.
- Built using PyTorch's `nn.Linear` layer without hidden layers.
- Uses **Cross-Entropy Loss** alongside a Softmax activation function to predict the probability distribution across all 10 CIFAR-10 categories.

## ⚙️ How to Run
1. Open Google Colab.
2. Select **File > Upload notebook** and upload the `.ipynb` file.
3. Run the cells sequentially. The `torchvision` library will automatically download the CIFAR-10 dataset to a local `./data` folder in the Colab environment.
4. Ensure your environment is set to use a GPU (Runtime > Change runtime type > GPU) to significantly speed up the training loops.
