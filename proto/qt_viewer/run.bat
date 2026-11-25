@echo off
rem Qt / VTK prototype (v14 Phase G). Needs the venv rso-qt-venv: rso + pyside6-essentials, pyvista, pyvistaqt
rem   %USERPROFILE%\miniforge3\envs\rso\python.exe -m venv --system-site-packages %USERPROFILE%\miniforge3\envs\rso-qt-venv
rem   %USERPROFILE%\miniforge3\envs\rso-qt-venv\Scripts\python.exe -m pip install pyside6-essentials pyvista pyvistaqt
cd /d "%~dp0..\.."
"%USERPROFILE%\miniforge3\envs\rso-qt-venv\Scripts\python.exe" -m proto.qt_viewer.app %*
