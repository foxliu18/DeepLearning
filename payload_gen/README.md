```shell
pyinstaller --add-data 'res/add.svg:res/img/'   -wF --hidden-import PyQt6.sip --name FrameGenTool  main.py
pyinstaller  -wF --hidden-import PyQt6.sip --paths='.' --collect-all PyQt6 --name FrameGenTool  main.py
python -m nuitka --standalone  --onefile --output-filename=generator.exe --enable-plugin=pyqt6 --include-package=chardet --windows-console-mode=force --output-dir=nuitka main.py
```