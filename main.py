import os
import sys
import subprocess


def run_program(file_path):
    try:
        subprocess.run([sys.executable, file_path], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running Question: {e}")
    except FileNotFoundError:
        print(f"Error: {file_path} not found")


def main_menu():
    choice = os.getenv("QOPTION") or (sys.argv[1] if len(sys.argv) > 1 else None)
    if not choice:
        print("Missing options, Use CLI: `python main.py 7M` or `export QOPTION=7M`")
        return
    choice = choice.upper()

    options = {
        "1": "Question1/project_astroresearch.py",
        "5": "Question5/question5.py",
        "7B": "Question7/Binary_classification/main.py",
        "7P": "Question7/Multiclass_classification/preprocessing.py",
        "7M": "Question7/Multiclass_classification/q7_main.py",
        "7A": "Question7/Multiclass_classification/augmentation_method.py",
        "8": "Question8/question8_all_threshold.ipynb",
        "9": "Question9/question9.py",
        "10": "Question10/question10_all_threshold.ipynb",
        "11": "Question11/question11.py"
    }
    if choice in options:
        run_program(options[choice])
    else:
        print(f"Invalid Option: {choice}")

if __name__ == "__main__":
    try:
        main_menu()
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")