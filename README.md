# Machine Learning for Mechanical and Aerospace Engineers: course materials

This repository holds the notebooks and files for the course labs. It is **public and read-only for students**: you never need a GitHub account, and you never edit anything here. Your own work lives in your Google Drive, in the folder `MyDrive/mae-ml-course-work/`.

## How to open a notebook

1. Use the link on Canvas, or click an **Open in Colab** badge below. The notebook opens in Google Colab, straight from this repository.
2. In Colab, choose **File → Save a copy in Drive** and work only in that copy. **Changes to the version opened from GitHub are not saved.**
3. Next time, open your copy from Google Drive → My Drive → Colab Notebooks.

Working locally in Jupyter instead? Download the `.ipynb` file from GitHub, or clone the whole repository:

```
git clone https://github.com/gabyfw/mae-ml-course.git
```

## What is in this repository

| Folder | Contents |
|---|---|
| `notebooks/` | Student notebooks, one folder per session (`bootcamp/`, `week01/`, ...) |
| `data/` | Course datasets, loaded in notebooks by their raw URL (`DATA_URL` in the setup cell) |
| `utils/` | `mae_ml_utils.py`: helper code that every setup cell downloads, for self-checks. Do not edit it. |
| `modules/` | `mae_ml_models.py`: the starting skeleton of **your** module file. Notebook cell 4.1 of Week 1 S2 copies it into your Drive folder once; after that you edit your own copy. |

## Notebooks

| Session | Notebook | Open |
|---|---|---|
| Python Bootcamp (Week 1) | `notebooks/bootcamp/PythonBootcamp_Student.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gabyfw/mae-ml-course/blob/main/notebooks/bootcamp/PythonBootcamp_Student.ipynb) |
| Week 1 S2 Lab: NumPy, pandas and Matplotlib | `notebooks/week01/Week01_S2_Lab_Student.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gabyfw/mae-ml-course/blob/main/notebooks/week01/Week01_S2_Lab_Student.ipynb) |
| Week 2 S2 Lab: linear regression and gradient descent, in your own module file | `notebooks/week02/Week02_S2_Lab_Student.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gabyfw/mae-ml-course/blob/main/notebooks/week02/Week02_S2_Lab_Student.ipynb) |

## Reading a repository like this one

Most research code and Python packages you will use (for example PySINDy and PyDMD in Week 15) are public GitHub repositories laid out like this: a README that explains what the code does and how to run it, folders of code and examples, and often notebooks you can open in Colab. Start with the README.
