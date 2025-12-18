
# Exploring Vision Transformer and Its Effectiveness in Astronomical Images

`This project is designed to analyze galaxy images using CNN, DEiT and PiT.`


## Python Virtual Environment setup

```
python -m venv env
source venv/bin/activate
```

## Installing requirements
```
pip install -r requirements.txt
```

## Running the project
1. Local development
```
# Example: Run Question 7 Multiclass
python3 main.py 7M
```

✅ Available Options to Run Questions:

| Option | Description                            | Script Executed                                    |
| ------ | -------------------------------------- | -------------------------------------------------- |
| `1`    | Question 1             | `Question1/project_astroresearch.py`               |
| `5`    | Question 5                             | `Question5/question5.py`                           |
| `7B`   | Question 7 - Binary Classification     | `Question7/Binary_classification/main.py`      |
| `7P`   | Question 7 - Multiclass Classification | `Question7/Multiclass_classification/preprocessing.py.py` |
| `7M`   | Question 7 - Multiclass Classification | `Question7/Multiclass_classification/q7_main.py` |
| `7A`   | Question 7 - Multiclass Classification | `Question7/Multiclass_classification/augmentation_method.py` |
| `8`    | Question 8           | `Question8/question8_all_threshold.ipynb`          |
| `9`    | Question 9                             | `Question9/question9.py`                           |
| `10`   | Question 10          | `Question10/question10_all_threshold.ipynb`        |
| `11`   | Question 11                            | `Question11/question11.py`                         |

2. Running on HPC via SLURM

```
#for question 1
sbatch --export=QOPTION=1 project.slurm
#or
#for question 7 Binary
sbatch --export=QOPTION=7B project.slurm

squeue -U (user_id)
```

*The SLURM output and error will be saved in `main_output.txt` and `main_error.txt`.*



