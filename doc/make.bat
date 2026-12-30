@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not defined SPHINXBUILD set "SPHINXBUILD=sphinx-build"
if not defined SPHINXOPTS set "SPHINXOPTS=-E -W"
if not defined BUILDDIR set "BUILDDIR=..\build\doc"
set "target=%~1"
if not defined target set "target=help"
%SPHINXBUILD% -M %target% . "%BUILDDIR%" %SPHINXOPTS% %O%
set "result=%errorlevel%"
popd
exit /b %result%
