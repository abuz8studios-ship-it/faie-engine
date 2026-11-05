@echo off
rem Flash-Next abliterated IQ3_XXS, both shards (47.34 GB + 28.80 GB = 76.14 GB). Ahmad approved 2026-10-26.
set LOG=E:\ABU\FAIE2\flashnext\download.log
echo start %date% %time% >> %LOG%
"C:\Users\wirec\AppData\Roaming\Python\Python311\Scripts\hf.exe" download SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF --include "IQ3_XXS/*" --local-dir E:\ABU\MODELS\llm\qwen3.8-flash-next-abliterated >> %LOG% 2>&1
echo exit=%errorlevel% %date% %time% >> %LOG%
