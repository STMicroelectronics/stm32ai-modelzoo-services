from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any


def resolve_initial_directory(current_path: str) -> Path:
    candidate = Path(current_path).expanduser() if current_path else Path.home()
    if candidate.is_file():
        return candidate.parent.resolve()
    if candidate.is_dir():
        return candidate.resolve()
    if candidate.parent.is_dir():
        return candidate.parent.resolve()
    return Path.home().resolve()


def choose_any_path(root: Any, initial_directory: Path) -> str:
    import tkinter as tk
    from tkinter import messagebox, ttk

    selected_value = {"path": ""}
    current_directory = initial_directory
    entry_paths: dict[str, Path] = {}

    dialog = root
    dialog.title("Choose a file or folder")
    dialog.geometry("760x520")
    dialog.minsize(560, 360)
    dialog.attributes("-topmost", True)
    dialog.deiconify()

    path_value = tk.StringVar(value=str(current_directory))
    path_frame = ttk.Frame(dialog, padding=(10, 10, 10, 6))
    path_frame.pack(fill="x")
    path_entry = ttk.Entry(path_frame, textvariable=path_value)
    path_entry.pack(side="left", fill="x", expand=True)

    browser_frame = ttk.Frame(dialog, padding=(10, 0, 10, 6))
    browser_frame.pack(fill="both", expand=True)
    browser = ttk.Treeview(
        browser_frame,
        columns=("name", "kind"),
        selectmode="browse",
        show="headings",
    )
    browser.heading("name", text="Name")
    browser.heading("kind", text="Type")
    browser.column("name", minwidth=260, stretch=True)
    browser.column("kind", anchor="center", width=100)
    scrollbar = ttk.Scrollbar(
        browser_frame,
        command=browser.yview,
        orient="vertical",
    )
    browser.configure(yscrollcommand=scrollbar.set)
    browser.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    def show_directory(directory: Path) -> None:
        nonlocal current_directory
        try:
            resolved_directory = directory.expanduser().resolve()
            entries = sorted(
                resolved_directory.iterdir(),
                key=lambda entry: (
                    not entry.is_dir(),
                    entry.name.lower(),
                ),
            )
        except OSError as exc:
            messagebox.showerror(
                "Unable to open location",
                str(exc),
                parent=dialog,
            )
            return

        current_directory = resolved_directory
        path_value.set(str(current_directory))
        browser.delete(*browser.get_children())
        entry_paths.clear()
        if current_directory.parent != current_directory:
            parent_id = browser.insert(
                "",
                "end",
                values=("..", "Folder"),
            )
            entry_paths[parent_id] = current_directory.parent
        for entry in entries:
            item_id = browser.insert(
                "",
                "end",
                values=(
                    entry.name,
                    "Folder" if entry.is_dir() else "File",
                ),
            )
            entry_paths[item_id] = entry

    def selected_entry() -> Path | None:
        selection = browser.selection()
        return entry_paths.get(selection[0]) if selection else None

    def choose_entry(path: Path) -> None:
        selected_value["path"] = str(path.resolve())
        dialog.quit()

    def open_entry(*_args: Any) -> None:
        entry = selected_entry()
        if entry is None:
            return
        if entry.is_dir():
            show_directory(entry)
        else:
            choose_entry(entry)

    def browse_typed_path(*_args: Any) -> None:
        typed_path = Path(path_value.get()).expanduser()
        if typed_path.is_dir():
            show_directory(typed_path)
        elif typed_path.exists():
            choose_entry(typed_path)
        else:
            messagebox.showerror(
                "Path not found",
                f"'{typed_path}' does not exist.",
                parent=dialog,
            )

    ttk.Button(
        path_frame,
        command=browse_typed_path,
        text="Go",
    ).pack(side="left", padx=(6, 0))
    action_frame = ttk.Frame(dialog, padding=(10, 0, 10, 10))
    action_frame.pack(fill="x")
    ttk.Button(
        action_frame,
        command=lambda: choose_entry(current_directory),
        text="Select current folder",
    ).pack(side="left")
    ttk.Button(
        action_frame,
        command=dialog.quit,
        text="Cancel",
    ).pack(side="right")
    ttk.Button(
        action_frame,
        command=lambda: (
            choose_entry(entry)
            if (entry := selected_entry()) is not None
            else None
        ),
        text="Select",
    ).pack(side="right", padx=(0, 6))

    browser.bind("<Double-1>", open_entry)
    browser.bind("<Return>", open_entry)
    path_entry.bind("<Return>", browse_typed_path)
    dialog.protocol("WM_DELETE_WINDOW", dialog.quit)
    show_directory(current_directory)
    dialog.lift()
    path_entry.focus_set()
    dialog.after(100, dialog.lift)
    dialog.mainloop()
    return selected_value["path"]


def select_path(kind: str, current_path: str) -> str:
    import tkinter as tk
    from tkinter import filedialog

    initial_directory = resolve_initial_directory(current_path)
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    root.update()
    try:
        if kind == "directory":
            return filedialog.askdirectory(
                initialdir=str(initial_directory),
                parent=root,
            )
        if kind == "file":
            return filedialog.askopenfilename(
                initialdir=str(initial_directory),
                parent=root,
            )
        return choose_any_path(root, initial_directory)
    finally:
        root.destroy()


def main() -> int:
    kind = str(sys.argv[1] if len(sys.argv) > 1 else "any").lower()
    current_path = sys.argv[2] if len(sys.argv) > 2 else ""
    if kind not in {"any", "directory", "file"}:
        print(json.dumps({"error": "Unsupported path picker kind."}))
        return 2
    try:
        selected_path = select_path(kind, current_path)
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    print(
        json.dumps(
            {"canceled": not bool(selected_path), "path": selected_path}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())