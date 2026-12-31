Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = dir

' Check if TrendForge AI server is already listening on port 8501
rc = shell.Run("cmd /c netstat -ano | findstr "":8501 "" | findstr ""LISTENING"" >nul 2>&1", 0, True)
If rc = 0 Then
    shell.Run "http://localhost:8501", 1, False
Else
    cmd = "cmd /c """"" & dir & "\.venv\Scripts\streamlit.exe"" run """ & dir & "\app.py"" --server.port 8501 --server.headless false > """ & dir & "\trendforge.log"" 2>&1"""
    shell.Run cmd, 0, False
End If
