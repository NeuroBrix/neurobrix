# The README demo: `neurobrix serve` loads TinyLlama, `neurobrix chat` answers one question. Render: vhs neurobrix-demo.tape (vhs v0.9.0).
# Prerequisite (once, outside the tape): neurobrix import TinyLlama/TinyLlama-1.1B-Chat-v1.0 --accept-license
Output neurobrix-demo.gif
Require neurobrix
Set Shell "bash"
Set FontFamily "JetBrains Mono"
Set FontSize 22
Set Width 1200
Set Height 420
Set Padding 28
Set Framerate 20
Set TypingSpeed 40ms
Set CursorBlink false
Set WindowBar Colorful
Set WindowBarSize 36
Set BorderRadius 10
Set Margin 0
Set WaitTimeout 600s
Set Theme { "name": "NeuroBrix hub dark", "background": "#121417", "foreground": "#ECEDEE", "cursor": "#3CC6E8", "selection": "#1D2024", "black": "#16181B", "red": "#F2777A", "green": "#7CFC9A", "yellow": "#F5C542", "blue": "#3CC6E8", "magenta": "#C792EA", "cyan": "#3CC6E8", "white": "#ECEDEE", "brightBlack": "#5B6168", "brightRed": "#F2777A", "brightGreen": "#7CFC9A", "brightYellow": "#F5C542", "brightBlue": "#3CC6E8", "brightMagenta": "#C792EA", "brightCyan": "#7FDBF0", "brightWhite": "#FFFFFF" }
Env PS1 "user@neurobrix:~$ "
Env HISTFILE "/dev/null"

Hide
Type "neurobrix stop >/dev/null 2>&1; cd ~ && clear"
Enter
Sleep 1s
Show

Type "neurobrix serve --model TinyLlama/TinyLlama-1.1B-Chat-v1.0"
Sleep 300ms
Enter
# idle time cut: the model loads off screen
Hide
Wait /\$$/
Type "clear"
Enter
Show
Type "neurobrix chat"
Sleep 200ms
Enter
Hide
# chat prompt string: adjust the regex to the real one if needed
Wait /^You:$/
Show
Type "In one sentence, what does a GPU do?"
Sleep 200ms
Enter
Wait /^You:$/
Sleep 2500ms
Type "/quit"
Sleep 300ms
Enter
Sleep 1500ms
Hide
Type "neurobrix stop >/dev/null 2>&1"
Enter
