"""Пути к файлам и обозначения семи признаков Rice.

Параметры PCA и Varimax находятся в начале factor_analysis.py.
Здесь собраны общие настройки анализа, графиков и сборщика отчёта.
"""

from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
RESULTS = BASE / "results"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik"

# Порядок столбцов одинаков во всех матрицах. Метки Class сюда не входят.
FEATURES = [
    "Area",
    "Perimeter",
    "Major_Axis_Length",
    "Minor_Axis_Length",
    "Eccentricity",
    "Convex_Area",
    "Extent",
]

NAMES = {
    "Area": "Площадь",
    "Perimeter": "Периметр",
    "Major_Axis_Length": "Большая ось",
    "Minor_Axis_Length": "Малая ось",
    "Eccentricity": "Эксцентриситет",
    "Convex_Area": "Площадь оболочки",
    "Extent": "Заполненность",
}

SHORT = {
    "Area": "Area",
    "Perimeter": "Perimeter",
    "Major_Axis_Length": "Major axis",
    "Minor_Axis_Length": "Minor axis",
    "Eccentricity": "Eccentricity",
    "Convex_Area": "Convex area",
    "Extent": "Extent",
}
