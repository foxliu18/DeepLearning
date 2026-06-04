```shell
pyinstaller --add-data 'res/add.svg:res/img/'   -wF --hidden-import PyQt6.sip --name FrameGenTool  main.py
pyinstaller  -wF --hidden-import PyQt6.sip --collect-all PyQt6 --name FrameGenTool  main.py
```