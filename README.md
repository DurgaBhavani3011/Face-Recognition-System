# Real-Time Face Recognition System

A Python-based face recognition application that detects and recognizes multiple people in real time using a webcam. The system uses FaceNet512 for facial feature extraction, OpenCV for face detection, SQLite for storing face embeddings, and Tkinter for the graphical user interface.

## Features

- Real-time face detection using OpenCV.
- Register new people using 5 face samples.
- Facial feature extraction using DeepFace and FaceNet512.
- Store face embeddings in an SQLite database.
- Recognize multiple registered people.
- Identify unregistered faces as Unknown.
- Graphical user interface built using Tkinter.
- View registered people and their stored face samples.

## Technologies Used

- Python 3.14
- OpenCV
- DeepFace
- FaceNet512
- NumPy
- Scikit-learn
- SQLite
- Tkinter

## Project Structure

```text
Face_Recognition_System/
│
├── database/
│   └── face_database.db
│
├── dataset/
│
├── src/
│   ├── database.py
│   ├── face_detection.py
│   ├── face_recognition.py
│   ├── registration.py
│   └── gui.py
│
├── main.py
├── requirements.txt
└── README.md
```

## Installation and Setup

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate to the project folder:

```bash
cd Face_Recognition_System
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python -m src.gui
```

## How It Works

1. Register a person by entering their name.
2. Capture five face samples using the webcam.
3. Generate facial embeddings using FaceNet512.
4. Store the embeddings in SQLite.
5. Capture live webcam frames.
6. Compare detected face embeddings