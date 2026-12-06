Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
appDir = fso.GetParentFolderName(WScript.ScriptFullName)
serverScript = appDir & "\ui\server.py"
WshShell.Run "pythonw """ & serverScript & """", 0, False
