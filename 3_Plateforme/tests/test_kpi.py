"""Le dictionnaire des KPI contient toutes les colonnes obligatoires, sans case vide."""
import sys
from pathlib import Path

import openpyxl
import pytest

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
from kpi import COLONNES, KPIS, executer  # noqa: E402


def test_dictionary_has_every_required_field():
    if not (RACINE / "results" / "impact.parquet").exists():
        pytest.skip("results/ absent")
    executer(RACINE / "results")
    f = openpyxl.load_workbook(RACINE / "results" / "kpi_dictionary.xlsx")["KPI dictionary"]
    lignes = list(f.iter_rows(values_only=True))
    assert list(lignes[0]) == COLONNES and len(lignes) == len(KPIS) + 1 == 14
    assert all(c not in (None, "", "nan") and "nan" not in str(c).split() for ligne in lignes for c in ligne)
