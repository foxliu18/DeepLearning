```shell
pyinstaller --add-data 'res/add.svg:res/img/'   -wF --hidden-import PyQt6.sip --name FrameGenTool  main.py
pyinstaller  -wF --hidden-import PySide6.sip --paths='.' --collect-all PySide6 --name FrameGenTool  main.py

python -m nuitka --standalone --zig --onefile --output-filename=generator.exe --enable-plugin=pyside6 --include-package=chardet --windows-console-mode=disable --nofollow-import-to=python-dateutil --show-anti-bloat-changes --output-dir=nuitka main.py


nuitka --standalone --onefile --zig --plugin-enable=pyside6 --include-package=chardet --windows-console-mode=disable  --output-dir=nuitka --nofollow-import-to=python-dateutil --show-anti-bloat-changes  --output-filename=generator.exe main.py
```

```
python3 -m nuitka --standalone --macos-create-app --output-dir=nuitka --enable-plugin=pyside6 --include-package=chardet main.py

python3 -m nuitka --standalone --onefile --output-filename=generator --output-dir=nuitka --enable-plugin=pyside6 --include-package=chardet main.py
```


```shell
nuitka --standalone --onefile --nofollow-import-to=pytest   --nofollow-import-to=unittest   --nofollow-import-to=IPython   --nofollow-import-to=tkinter   --nofollow-import-to=matplotlib   --nofollow-import-to=setuptools   main.py

--nofollow-import-to 排除不需要的模块
```

```shell
nuitka --standalone --onefile \
  --noinclude-pytest-mode=nofollow \
  --noinclude-unittest-mode=nofollow \
  --noinclude-IPython-mode=nofollow \
  --noinclude-setuptools-mode=nofollow \
  --show-anti-bloat-changes \
  main.py
--noinclude-xxx-mode=nofollow：若发现间接导入了测试/调试组件，强制不打包。
--show-anti-bloat-changes：会在控制台打印出被自动拦截和剔除的依赖项，方便调试。
```

