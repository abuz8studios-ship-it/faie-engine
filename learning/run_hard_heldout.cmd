@echo off
cd /d E:\ABU\FAIE2\learning
"C:\Program Files\Python311\python.exe" -u hard_eval.py run --cases heldout\aime26.json --label heldout48k --max-tokens 48000 >> runs\hard_heldout48k.log 2>&1
echo exit=%errorlevel%>> runs\hard_heldout48k.log