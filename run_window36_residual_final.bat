@echo off
cd /d "%~dp0"
python train_weather_lstm.py --window-sizes 36 --hidden-sizes 64,128 --num-layers 1,2 --final-epochs 50 --patience 8 --add-time-features --add-wind-direction-features --output-dir weather_window36_residual_results
pause
