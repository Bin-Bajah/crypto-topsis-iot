---
title: "Installation Guide (Windows)"
---

Repository: <https://github.com/Bin-Bajah/crypto-topsis-iot>

Run each command as a single line in **PowerShell**.

## 1. Get access
The repository is private. Send your GitHub username to the project owner, then accept the invitation that GitHub emails to you.

## 2. Install Python 3.13 and Git

    winget install -e --id Python.Python.3.13

    winget install -e --id Git.Git

Close PowerShell and open it again.

## 3. Download the project

    git clone https://github.com/Bin-Bajah/crypto-topsis-iot.git "$env:USERPROFILE\Desktop\crypto-topsis-iot"

    cd "$env:USERPROFILE\Desktop\crypto-topsis-iot"

Sign in to GitHub if a window opens.

## 4. Install the libraries

    py -3.13 -m venv .venv

    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

## 5. Add the authors' data
The data are not in the repository. Create the folder:

    mkdir "$env:USERPROFILE\Desktop\crypto_project\authors_release\esm3_output"

Download release v1.0.0 from <https://doi.org/10.5281/zenodo.17964920>, extract it, and copy the 24 `summary_best_config_*.csv` files (ESM3 output) into that folder.

## 6. Add the saved results

    Copy-Item .\results\* "$env:USERPROFILE\Desktop\crypto_project" -Recurse -Force

## 7. Start the application

    .\.venv\Scripts\python.exe -m streamlit run app.py

The application opens in your browser (usually <http://localhost:8501>). Press Ctrl+C in PowerShell to stop it.

## Optional: run the experiments again

    .\.venv\Scripts\python.exe run_test2.py

    .\.venv\Scripts\python.exe run_test3.py

    .\.venv\Scripts\python.exe charts.py

Test 3 skips folds that are already saved. To train them all again, first rename the folder `Desktop\crypto_project\test3`. A full run takes about half an hour or more.

## Problems
- **`git` or `py` is not recognised:** close and reopen PowerShell.
- **The app reports a missing file:** check steps 5 and 6.
- **Library installation fails:** send the full error message to the project owner.
