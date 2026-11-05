@echo off
cd /d E:\ABU\FAIE2\learning
"C:\Program Files\Python311\python.exe" -u hard_eval.py run --cases heldout\aime25.json --label champion >> runs\hard_champion_aime25.log 2>&1
echo exit=%errorlevel%>> runs\hard_champion_aime25.log