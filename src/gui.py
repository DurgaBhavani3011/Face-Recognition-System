
import tkinter as tk
from tkinter import messagebox
import subprocess
import sys

from src.registration import register_person
from src.face_recognition import recognize_faces
from src.database import initialize_database, get_registered_people
from src.database import initialize_database, get_registration_details

def start_registration():
    root.withdraw()
    try:
        register_person()
    finally:
        root.deiconify()


def start_recognition():
    root.withdraw()
    try:
        recognize_faces()
    finally:
        root.deiconify()


def show_registered_people():
    people = get_registration_details()

    if people:
        details = "\n".join(
            f"{name} - {count} samples"
            for name, count in people
        )

        messagebox.showinfo(
            "Registered People",
            f"Total People: {len(people)}\n\n{details}"
        )
    else:
        messagebox.showinfo(
            "Registered People",
            "No people registered yet."
        )

def exit_application():
    root.destroy()


initialize_database()

root = tk.Tk()
root.title("Face Recognition System")
root.geometry("500x450")
root.resizable(False, False)
root.configure(bg="#172554")

title = tk.Label(
    root,
    text="FACE RECOGNITION SYSTEM",
    font=("Arial", 20, "bold"),
    bg="#172554",
    fg="white"
)
title.pack(pady=35)

subtitle = tk.Label(
    root,
    text="Real-Time Face Detection and Recognition",
    font=("Arial", 11),
    bg="#172554",
    fg="#bfdbfe"
)
subtitle.pack(pady=5)


def create_button(text, command):
    return tk.Button(
        root,
        text=text,
        command=command,
        font=("Arial", 12, "bold"),
        bg="#2563eb",
        fg="white",
        activebackground="#1d4ed8",
        activeforeground="white",
        width=28,
        height=2,
        cursor="hand2",
        relief="flat"
    )


create_button(
    "Register New Person",
    start_registration
).pack(pady=12)

create_button(
    "Start Face Recognition",
    start_recognition
).pack(pady=12)

create_button(
    "View Registered People",
    show_registered_people
).pack(pady=12)

tk.Button(
    root,
    text="Exit",
    command=exit_application,
    font=("Arial", 11),
    bg="#dc2626",
    fg="white",
    width=15,
    relief="flat"
).pack(pady=15)

root.mainloop()
