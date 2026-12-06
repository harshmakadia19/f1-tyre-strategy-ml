"""Download 2022-2026 race laps.  Usage:  python -m scripts.download_data"""
from src import data_loader

if __name__ == "__main__":
    data_loader.download_all()
