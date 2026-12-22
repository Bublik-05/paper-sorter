@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv || goto :fail
.venv\Scripts\python.exe -c "import flask, sklearn, simplemma, sentence_transformers" 2>nul || .venv\Scripts\python.exe -m pip install --timeout 120 --retries 10 -r requirements.txt || goto :fail
if not exist models\site_model.joblib (
    echo First start: training the models. This can take 10-20 minutes.
    .venv\Scripts\python.exe experiment.py || goto :fail
)
start "" http://127.0.0.1:5000
.venv\Scripts\python.exe app.py
goto :eof
:fail
echo Something went wrong. Check the message above, Python and the internet connection.
pause
