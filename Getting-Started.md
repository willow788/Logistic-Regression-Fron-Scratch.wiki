<div align="center">

# 🚀 Getting Started

### Quick Setup Guide for Logistic Regression From Scratch

![Setup](https://img.shields.io/badge/Setup-Easy-success?style=for-the-badge)
![Time](https://img.shields.io/badge/Time-5_Minutes-blue?style=for-the-badge)

</div>

---

## 📋 Prerequisites

Before you begin, ensure you have the following installed: 

<table>
<tr>
<td align="center" width="33%">
<h3>🐍 Python 3.8+</h3>
<img src="https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python&logoColor=white"/>
<p>Core programming language</p>
</td>
<td align="center" width="33%">
<h3>📦 Package Manager</h3>
<img src="https://img.shields.io/badge/pip-Latest-green?style=flat-square&logo=pypi&logoColor=white"/>
<p>For installing dependencies</p>
</td>
<td align="center" width="33%">
<h3>💻 Code Editor</h3>
<img src="https://img.shields.io/badge/Jupyter-Recommended-orange?style=flat-square&logo=jupyter&logoColor=white"/>
<p>VS Code, PyCharm, or Jupyter</p>
</td>
</tr>
</table>

---

## 🔧 Installation

### Step 1: Clone the Repository

```bash
# Using HTTPS
git clone https://github.com/willow788/Logistic-Regression-Fron-Scratch.git

# Or using SSH
git clone git@github.com:willow788/Logistic-Regression-Fron-Scratch.git

# Navigate to the directory
cd Logistic-Regression-Fron-Scratch
```

### Step 2: Set Up Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
# Install all required packages
pip install numpy pandas matplotlib seaborn jupyter scikit-learn

# Or install from requirements file (if available)
pip install -r requirements.txt
```

---

## 📦 Required Packages

| Package | Version | Purpose |
|:--------|:--------|:--------|
| **NumPy** | 1.21+ | Numerical computations |
| **Pandas** | 1.3+ | Data manipulation |
| **Matplotlib** | 3.4+ | Basic plotting |
| **Seaborn** | 0.11+ | Advanced visualizations |
| **Jupyter** | Latest | Interactive notebooks |
| **scikit-learn** | 0.24+ | Dataset & metrics (optional) |

---

## 🎯 Running Your First Model

### Option 1:  Jupyter Notebook (Recommended)

```bash
# Launch Jupyter Notebook
jupyter notebook

# Or Jupyter Lab
jupyter lab
```

Then: 
1. Navigate to `Main jupyter notebook/` folder
2. Open the main notebook
3. Run cells sequentially (Shift + Enter)

### Option 2: Python Script

```python
# main.py
import numpy as np
from logistic_regression import LogisticRegression

# Load data
X_train, y_train = load_data()

# Initialize model
model = LogisticRegression(learning_rate=0.01, iterations=1000)

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)
```

---

## 🗂️ Project Structure

```
📦 Logistic-Regression-Fron-Scratch/
│
├── 📂 Main jupyter notebook/
│   └── 📓 logistic_regression.ipynb    ← Start here! 
│
├── 📂 Improved Model/
│   └── 📓 improved_model.ipynb         ← Advanced version
│
├── 📜 .gitignore
└── 📖 README.md
```

---

## ✅ Verify Installation

Run this quick test to ensure everything is working:

```python
# test_installation.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("✅ NumPy version:", np.__version__)
print("✅ Pandas version:", pd.__version__)
print("✅ Matplotlib version:", plt. matplotlib.__version__)
print("✅ Seaborn version:", sns.__version__)
print("\n🎉 All packages installed successfully!")
```

Expected output:
```
✅ NumPy version: 1.21.0
✅ Pandas version: 1.3.0
✅ Matplotlib version: 3.4.0
✅ Seaborn version: 0.11.0

🎉 All packages installed successfully!
```

---

## 🎬 Quick Start Tutorial

### 1️⃣ Import Libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
```

### 2️⃣ Load Dataset

```python
# Using sklearn's breast cancer dataset as example
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
X = data.data
y = data.target
```

### 3️⃣ Split Data

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### 4️⃣ Train Model

```python
# Your custom logistic regression model
model = LogisticRegression(learning_rate=0.01, n_iterations=1000)
model.fit(X_train, y_train)
```

### 5️⃣ Evaluate

```python
accuracy = model.score(X_test, y_test)
print(f"Accuracy: {accuracy:.2%}")
```

---

## 🎯 Next Steps

<table>
<tr>
<td width="50%">

### 📚 Learn the Theory
- Read [Mathematical Foundation](./Mathematical-Foundation)
- Understand sigmoid function
- Learn about cost functions

</td>
<td width="50%">

### 💻 Dive into Code
- Explore [Implementation Guide](./Implementation-Guide)
- Study the notebook cells
- Experiment with parameters

</td>
</tr>
</table>

---

## 🐛 Troubleshooting

### Common Issues

<details>
<summary><b>❌ ModuleNotFoundError:  No module named 'numpy'</b></summary>

**Solution:**
```bash
pip install numpy
```
</details>

<details>
<summary><b>❌ Jupyter notebook not opening</b></summary>

**Solution:**
```bash
# Reinstall Jupyter
pip uninstall jupyter
pip install jupyter

# Try alternative
pip install jupyterlab
jupyter lab
```
</details>

<details>
<summary><b>❌ Import errors in notebook</b></summary>

**Solution:**
- Ensure virtual environment is activated
- Restart Jupyter kernel:  `Kernel → Restart`
- Reinstall packages in the correct environment
</details>

---

## 💡 Tips for Success

> 💡 **Pro Tip #1:** Always use a virtual environment to avoid package conflicts!

> 💡 **Pro Tip #2:** Run cells in order - don't skip cells in Jupyter notebooks!

> 💡 **Pro Tip #3:** Check the [FAQ](./FAQ) if you get stuck!

---

## 📞 Need Help?

- 📖 Check the [Troubleshooting Guide](./Troubleshooting)
- ❓ Read the [FAQ](./FAQ)
- 🐛 Open an [Issue](https://github.com/willow788/Logistic-Regression-Fron-Scratch/issues)

---

<div align="center">

### ✨ Ready to Learn?  Let's Go! 🚀

[← Back to Home](./Home) | [Mathematical Foundation →](./Mathematical-Foundation)

</div>