"""Shared definitions and loaders. All inputs are in ../data."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

# topic key -> label used in Data S1, in the order of the codebook
TOPICS = {
    "quantified_recommendations": "Quantified recommendations",
    "specific_limits": "Specific limits",
    "substitution_advice": "Substitution advice",
    "dietary_patterns": "Dietary patterns",
    "food_safety": "Food safety",
    "legumes_plant_protein": "Legumes (plant protein)",
    "animal_protein": "Animal protein",
    "fish_seafood": "Fish and seafood",
    "dairy": "Dairy",
    "red_meat": "Red meat",
    "processed_meat": "Processed meat",
    "fat_quality": "Fat quality",
    "processed_foods": "Processed and ultra-processed foods",
    "sustainability": "Sustainability",
    "climate_environment": "Climate or environment",
    "biodiversity": "Biodiversity",
    "food_waste": "Food waste",
    "resilience_adaptation": "Resilience or adaptation",
    "affordability": "Affordability",
    "accessibility": "Accessibility",
    "cultural_acceptability": "Cultural acceptability",
    "local_food": "Local food",
    "low_income_vulnerable": "Equity (low-income or vulnerable)",
    "policy_use": "Policy use",
    "cross_sector_links": "Cross-sector links",
    "monitoring_evaluation": "Monitoring and evaluation",
}
KEY = {v: k for k, v in TOPICS.items()}
LABELS = list(TOPICS.values())
BINARY = LABELS[:3]
DIMS = {
    "Health - foundational": LABELS[0:5],
    "Health - foods": LABELS[5:13],
    "Environmental": LABELS[13:18],
    "Sociocultural": LABELS[18:23],
    "Stated use": LABELS[23:26],
}
DIM_OF = {t: d for d, ts in DIMS.items() for t in ts}
HEALTH = LABELS[:13]
ENV, SOC, USE = DIMS["Environmental"], DIMS["Sociocultural"], DIMS["Stated use"]
GRADED = [t for t in LABELS if t not in BINARY]

S1 = DATA / "Data_S1_documents_and_codes.xlsx"


def documents():
    return pd.read_excel(S1, sheet_name="Documents")


def document_codes():
    return pd.read_excel(S1, sheet_name="Document codes")


def country_table():
    """Country characteristics and final scores as published in Data S1."""
    return pd.read_excel(S1, sheet_name="Country scores", header=1).set_index("Country")


def country_scores(codes, column):
    """Highest score per country and topic across its documents."""
    return codes.pivot_table(index="Country", columns="Topic", values=column, aggfunc="max")[LABELS]
