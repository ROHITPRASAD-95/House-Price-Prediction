import os


def create_directories():
    folders = [
        'data',
        'models',
        'outputs',
        'images',
        'notebooks'
    ]

    for folder in folders:
        os.makedirs(folder, exist_ok=True)