# mouse_viewer.py
#
# 画面全体のマウス座標をリアルタイム表示するだけの簡単GUI
# 使い方:
#   1. python mouse_viewer.py
#   2. 見たい場所にマウスカーソルを合わせる
#   3. ウィンドウ内に X, Y が表示されるので、座標をメモする
#
# ※ mac の場合は「画面収録」の権限が必要なことがあります

import tkinter as tk
import pyautogui


def update_mouse_position():
    x, y = pyautogui.position()  # 画面全体でのマウス座標
    label_pos.config(text=f"X: {x}   Y: {y}")
    root.after(30, update_mouse_position)  # 30msごとに更新


root = tk.Tk()
root.title("Mouse Position Viewer")

info = tk.Label(
    root,
    text=(
        "マウスの画面座標を表示します。\n"
        "ピアノ動画のキー部分にカーソルを置いて\n"
        "X,Y をメモってください。"
    ),
    justify="left"
)
info.pack(padx=10, pady=(10, 0))

label_pos = tk.Label(root, text="X: ----   Y: ----", font=("Consolas", 20))
label_pos.pack(padx=10, pady=10)

update_mouse_position()
root.mainloop()
