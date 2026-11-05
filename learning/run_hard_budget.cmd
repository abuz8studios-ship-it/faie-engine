@echo off
cd /d E:\ABU\FAIE2\learning
"C:\Program Files\Python311\python.exe" -u hard_eval.py run --cases heldout\aime25_truncated.json --label budget48k --max-tokens 48000 >> runs\hard_budget48k.log 2>&1
echo exit=%errorlevel%>> runs\hard_budget48k.log