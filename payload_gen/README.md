```angular2html
pyinstaller --add-data 'res/add.svg:res/img/'   -wF --hidden-import PyQt5.sip --name FrameGenTool  main.py
pyinstaller  -wF --hidden-import PyQt5.sip --collect-all PyQt5 --name FrameGenTool  main.py
```