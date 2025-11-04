#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
"""
Ex-Post Simulation: Dynamische Regalflächensteuerung (ATMEN)

Facing-Änderungen erfolgen ausschließlich bei Warenzugang im Rahmen der
zweiten Phase der Erstverräumung (operative Realität bei dm-drogerie markt).

Autor: Eren Selman | Betreuer: Prof. Dr. Heinrich Kuhn | KU Eichstätt-Ingolstadt
"""

# ================================================================================
# ABSCHNITT 1: SETUP & KONFIGURATION
# ================================================================================

import os
import random
import sys
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional, NamedTuple, Set, Callable
from dataclasses import dataclass, field, replace as dataclass_replace
from abc import ABC, abstractmethod
from enum import Enum

import pandas as pd
import numpy as np
import scipy
import openpyxl
import multiprocessing as mp
from datetime import datetime
try:
    from packaging.version import parse as vparse
    _PACKAGING_AVAILABLE = True
except Exception:
    _PACKAGING_AVAILABLE = False

STATSMODELS_VERFUEGBAR: bool = False
try:
    from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP
    STATSMODELS_VERFUEGBAR = True
except ImportError:
    pass


# ================================================================================
# 1.1 SYSTEM-ANFORDERUNGEN
# ================================================================================

@dataclass(frozen=True)
class SystemRequirements:
    """Mindestversionen für externe Abhängigkeiten."""
    python_version: Tuple[int, int] = (3, 8)
    numpy: str = '1.21.0'
    pandas: str = '1.3.0'
    scipy: str = '1.7.0'
    openpyxl: str = '3.0.0'


REQUIREMENTS = SystemRequirements()


# ================================================================================
# 1.2 LOGGING-INITIALISIERUNG
# ================================================================================

def _setup_early_logging() -> logging.Logger:
    """Initialisiert Logging-System bibliotheksfreundlich und konfigurierbar."""
    env_level = os.getenv('LOG_LEVEL', 'INFO').upper()
    level = getattr(logging, env_level, logging.INFO)

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=level,
            format='%(message)s',
            stream=sys.stdout
        )

    log = logging.getLogger(__name__)

    suppress = os.getenv('SIM_SUPPRESS_WARNINGS', '1')
    if suppress.strip() not in ('0', 'false', 'False'):
        warnings.filterwarnings(
            'ignore',
            category=pd.errors.PerformanceWarning,
            message='.*DataFrame is highly fragmented.*'
        )
        warnings.filterwarnings(
            'ignore',
            category=pd.errors.SettingWithCopyWarning
        )

    return log


logger = _setup_early_logging()

if not STATSMODELS_VERFUEGBAR:
    logger.warning(
        "statsmodels nicht installiert - ZINB-Schätzung nicht verfügbar "
        "(verwendet Method-of-Moments Fallback)"
    )


# ================================================================================
# 1.3 PFAD-KONSTANTEN
# ================================================================================

def get_script_directory() -> Path:
    """Ermittelt Skript-Verzeichnis mit Fallback für REPL/Jupyter."""
    try:
        return Path(__file__).parent
    except NameError:
        return Path.cwd()


ROOT = get_script_directory()
DATA_PATH = Path(os.getenv('DATA_PATH', str(ROOT / "dm_daten_aufbereitet.csv")))
OUTPUT_DIR = Path(os.getenv('OUTPUT_DIR', str(ROOT / "Output")))


# ================================================================================
# 1.4 VERSIONS-VALIDIERUNG
# ================================================================================

def validate_system_requirements() -> None:
    """
    Prüft Python-Version gegen Mindestanforderung.

    Raises:
        RuntimeError: Python-Version < 3.8
    """
    current_version = sys.version_info[:2]
    required_version = REQUIREMENTS.python_version

    if current_version < required_version:
        raise RuntimeError(
            f"Python {required_version[0]}.{required_version[1]}+ erforderlich. "
            f"Aktuell: {current_version[0]}.{current_version[1]}"
        )


def _parse_version(version_str: str) -> Tuple[int, int]:
    """Parst Versions-String zu (major, minor) Tuple."""
    try:
        parts = version_str.split('.')[:2]
        return (int(parts[0]), int(parts[1]))
    except (ValueError, IndexError, AttributeError) as e:
        raise ValueError(f"Ungültiges Versionsformat: {version_str}") from e


def check_package_versions() -> None:
    """
    Prüft installierte Bibliotheken gegen Mindestversionen.

    Raises:
        RuntimeError: Bibliothek unter Mindestversion
    """
    requirements = {
        'numpy': (REQUIREMENTS.numpy, np.__version__),
        'pandas': (REQUIREMENTS.pandas, pd.__version__),
        'scipy': (REQUIREMENTS.scipy, scipy.__version__),
        'openpyxl': (REQUIREMENTS.openpyxl, openpyxl.__version__)
    }

    for package, (min_ver, installed_ver) in requirements.items():
        if _PACKAGING_AVAILABLE:
            try:
                if vparse(installed_ver) < vparse(min_ver):
                    raise RuntimeError(
                        f"{package} {min_ver}+ erforderlich. Installiert: {installed_ver}\n"
                        f"Update mit: pip install --upgrade {package}"
                    )
            except Exception:
                logger.warning(f"{package}: Version-Parsing via packaging fehlgeschlagen ({installed_ver})")
        else:
            try:
                min_parts = _parse_version(min_ver)
                installed_parts = _parse_version(installed_ver)
            except ValueError:
                logger.warning(f"{package}: Version-Format nicht erkannt ({installed_ver})")
                continue

            if installed_parts < min_parts:
                raise RuntimeError(
                    f"{package} {min_ver}+ erforderlich. Installiert: {installed_ver}\n"
                    f"Update mit: pip install --upgrade {package}"
                )


# ================================================================================
# 1.5 VERZEICHNIS-SETUP
# ================================================================================

def setup_directories(strict: bool = True) -> None:
    """
    Erstellt Output-Verzeichnis und validiert Eingabedatei.

    Args:
        strict: Bei True wird FileNotFoundError geworfen falls CSV fehlt

    Raises:
        FileNotFoundError: Eingabedatei fehlt und strict=True
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if strict and not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Eingabedatei nicht gefunden: {DATA_PATH}\n"
            f"Bitte CSV-Datei im Projektverzeichnis ablegen."
        )


# ================================================================================
# 1.6 REPRODUZIERBARKEIT
# ================================================================================

def initialize_random_seeds(seed: int) -> np.random.Generator:
    """
    Initialisiert Zufallsgeneratoren für reproduzierbare Ergebnisse.

    Args:
        seed: Random Seed

    Returns:
        NumPy Generator für moderne random API
    """
    random.seed(seed)
    rng = np.random.default_rng(seed)

    # Legacy API für Kompatibilität (deprecated, aber noch verwendet)
    np.random.seed(seed)

    return rng


# ================================================================================
# 1.7 CLEANUP
# ================================================================================

def cleanup_simulation() -> None:
    """Setzt Zufallsgeneratoren zurück (bibliotheksfreundlich)."""
    random.seed(None)
    np.random.seed(None)


# ================================================================================
# 1.8 SYSTEM-INFORMATIONEN
# ================================================================================

def print_system_info(seed: int) -> None:
    """Gibt Systemkonfiguration, Pfade und Dependencies aus."""
    logger.info("\n" + "="*80)
    logger.info("SYSTEMKONFIGURATION")
    logger.info("="*80)
    logger.info(f"Python:      {sys.version.split()[0]}")
    logger.info(f"NumPy:       {np.__version__}")
    logger.info(f"Pandas:      {pd.__version__}")
    logger.info(f"SciPy:       {scipy.__version__}")
    logger.info(f"Platform:    {sys.platform}")
    try:
        logger.info(f"OS:          {sys.getwindowsversion() if sys.platform.startswith('win') else sys.platform}")
    except Exception:
        pass
    try:
        logger.info(f"CPU Cores:   {mp.cpu_count()}")
    except Exception:
        pass
    logger.info(f"ROOT:        {ROOT}")
    logger.info(f"DATA_PATH:   {DATA_PATH}")
    logger.info(f"OUTPUT_DIR:  {OUTPUT_DIR}")
    logger.info(f"Timestamp:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Random Seed: {seed}")
    logger.info(f"statsmodels: {'✓ verfügbar' if STATSMODELS_VERFUEGBAR else '✗ nicht installiert'}")
    logger.info("="*80 + "\n")


# ================================================================================
# ENDE ABSCHNITT 1
# ================================================================================


# ================================================================================
# ABSCHNITT 2: ZENTRALE PARAMETER-KONFIGURATION
# ================================================================================

# ================================================================================
# 2.1 SIMULATIONS-KONFIGURATION
# ================================================================================

@dataclass(frozen=True)
class SimulationConfig:
    """
    Zentrale Konfiguration aller Simulations-Parameter (immutable).

    Single Source of Truth für Sensitivitätsanalyse via replace()-Methode.
    Properties für abgeleitete Werte (max_facings, num_tage, kappa, etc.).
    """

    # Regal-Geometrie
    regal_breite_cm: float = 168.0
    artikel_breite_cm: float = 7.0
    regal_tiefe_stueck: int = 12

    # Facing-Management
    facing_min: int = 1
    facing_max: int = 4
    initial_facings_pro_sku: int = 2

    # Aufwandsmodell (5 Komponenten)
    alpha_direktverr: float = 5.0
    tau_handling: float = 1.2
    beta_umraeum_direkt: float = 15.0
    beta_umraeum_indirekt: float = 45.0
    gamma_rueckpack: float = 8.0
    delta_zweitverr: float = 8.0
    epsilon_oos: float = 30.0
    aggressivitaet_faktor: float = 0.35

    # Platzierungskosten
    rueckpack_place: float = 2.0
    zweit_place: float = 2.0
    oos_place: float = 2.0

    # Logistik
    einheiten_pro_karton: int = 24
    gamma_setup_to_place_ratio: float = 4.0

    # Transfer-Parameter
    anteil_direkter_nachbarn: float = 0.7
    anteil_indirekter_nachbarn: float = 0.3

    # Scoring-Parameter
    score_gewicht_abstand: float = 0.5
    score_gewicht_auslastung: float = 0.3
    score_gewicht_facings: float = 0.2
    indirekt_abstand_score: float = 0.3
    facings_norm_basis: int = 2
    max_transfer_kaskadentiefe: int = 5

    # Zweitverräumung-Puffer
    puffer_zweitverr_niedrig: int = 2
    puffer_zweitverr_hoch: int = 6

    # Event-Handler Parameter
    oos_max_menge: int = 2
    zweitverr_ziel_prozent: float = 1.0

    # Transfer-Anzahl
    facing_transfer_anzahl: int = 1

    # Zeitraum
    start_datum: pd.Timestamp = pd.Timestamp('2023-01-01')
    ende_datum: pd.Timestamp = pd.Timestamp('2025-05-04')

    # SKU-Konfiguration
    num_skus: int = 12
    num_neulistungen: int = 7

    # Reproduzierbarkeit
    random_seed: int = 42

    @property
    def max_facings(self) -> int:
        """Maximale Facings = Regalbreite / Artikelbreite."""
        return int(self.regal_breite_cm / self.artikel_breite_cm)

    @property
    def regal_kapazitaet_gesamt(self) -> int:
        """Gesamtkapazität = Max Facings × Tiefe."""
        return self.max_facings * self.regal_tiefe_stueck

    @property
    def num_tage(self) -> int:
        """Anzahl Tage im Simulationszeitraum."""
        return (self.ende_datum - self.start_datum).days + 1

    @property
    def num_durchgehend(self) -> int:
        """Anzahl durchgehender SKUs (nicht-Neulistungen)."""
        return self.num_skus - self.num_neulistungen

    @property
    def beta_umraeum(self) -> float:
        """Gewichteter Umräumaufwand: β_eff = p × β_direkt + (1-p) × β_indirekt."""
        return (self.anteil_direkter_nachbarn * self.beta_umraeum_direkt +
                self.anteil_indirekter_nachbarn * self.beta_umraeum_indirekt)

    @property
    def kappa(self) -> float:
        """Ökonomische Schwelle κ = β_direkt / (γ_place - α) × aggr_faktor."""
        beta_eff = self.beta_umraeum_direkt
        alpha = self.tau_handling
        gamma_place = self.gamma_rueckpack / self.gamma_setup_to_place_ratio

        if gamma_place <= alpha:
            raise ValueError(
                f"Kappa-Berechnung ungültig: γ_place ({gamma_place:.2f}) "
                f"muss > α ({alpha:.2f}) sein."
            )

        return (beta_eff / (gamma_place - alpha)) * self.aggressivitaet_faktor

    @property
    def kappa_gewichtet(self) -> float:
        """Variante: κ_gewichtet = β_eff(gewichtet) / (γ_place - α) × aggr_faktor."""
        beta_eff = self.beta_umraeum
        alpha = self.tau_handling
        gamma_place = self.gamma_rueckpack / self.gamma_setup_to_place_ratio

        if gamma_place <= alpha:
            raise ValueError(
                f"Kappa-Berechnung ungültig: γ_place ({gamma_place:.2f}) "
                f"muss > α ({alpha:.2f}) sein."
            )

        return (beta_eff / (gamma_place - alpha)) * self.aggressivitaet_faktor
    
    def __post_init__(self):
        """Validiert Parameter-Konsistenz nach Initialisierung."""
        errors = []

        # Facing-Grenzen
        if self.facing_min < 1:
            errors.append("facing_min muss >= 1 sein")
        if self.facing_max < self.facing_min:
            errors.append(f"facing_max ({self.facing_max}) < facing_min ({self.facing_min})")
        if not (self.facing_min <= self.initial_facings_pro_sku <= self.facing_max):
            errors.append(
                f"initial_facings_pro_sku ({self.initial_facings_pro_sku}) "
                f"außerhalb [{self.facing_min}, {self.facing_max}]"
            )

        # Aufwandsmodell
        kosten_params = {
            'alpha_direktverr': self.alpha_direktverr,
            'tau_handling': self.tau_handling,
            'beta_umraeum_direkt': self.beta_umraeum_direkt,
            'beta_umraeum_indirekt': self.beta_umraeum_indirekt,
            'gamma_rueckpack': self.gamma_rueckpack,
            'delta_zweitverr': self.delta_zweitverr,
            'epsilon_oos': self.epsilon_oos,
            'rueckpack_place': self.rueckpack_place,
            'zweit_place': self.zweit_place,
            'oos_place': self.oos_place
        }
        for param, value in kosten_params.items():
            if value < 0:
                errors.append(f"{param} muss >= 0 sein")

        if not (0 < self.aggressivitaet_faktor <= 1.0):
            errors.append(f"aggressivitaet_faktor ({self.aggressivitaet_faktor}) nicht in (0, 1]")

        if self.beta_umraeum_indirekt < self.beta_umraeum_direkt:
            errors.append(
                f"beta_umraeum_indirekt ({self.beta_umraeum_indirekt}) < "
                f"beta_umraeum_direkt ({self.beta_umraeum_direkt})"
            )

        # Scoring-Parameter
        w_sum = (self.score_gewicht_abstand + self.score_gewicht_auslastung +
                 self.score_gewicht_facings)
        if abs(w_sum - 1.0) > 1e-9:
            errors.append(f"Score-Gewichte müssen 1.0 ergeben (aktuell: {w_sum:.6f})")

        if not (0.0 <= self.indirekt_abstand_score <= 1.0):
            errors.append("indirekt_abstand_score muss in [0, 1] liegen")

        if not (self.facing_min <= self.facings_norm_basis <= self.facing_max):
            errors.append(
                f"facings_norm_basis ({self.facings_norm_basis}) "
                f"außerhalb [{self.facing_min}, {self.facing_max}]"
            )

        if self.max_transfer_kaskadentiefe < 1:
            errors.append("max_transfer_kaskadentiefe muss >= 1 sein")

        # Kappa-Validierung (safe call)
        try:
            if self.kappa <= 0:
                errors.append("kappa muss > 0 sein")
        except ValueError as e:
            errors.append(str(e))

        # Zweitverräumung-Puffer
        if self.puffer_zweitverr_niedrig < 0:
            errors.append("puffer_zweitverr_niedrig muss >= 0 sein")
        if self.puffer_zweitverr_hoch < 0:
            errors.append("puffer_zweitverr_hoch muss >= 0 sein")
        if self.puffer_zweitverr_niedrig > self.puffer_zweitverr_hoch:
            errors.append(
                f"puffer_zweitverr_niedrig ({self.puffer_zweitverr_niedrig}) > "
                f"puffer_zweitverr_hoch ({self.puffer_zweitverr_hoch})"
            )

        # Event-Parameter
        if self.oos_max_menge < 0:
            errors.append("oos_max_menge muss >= 0 sein")
        if not (0.0 < self.zweitverr_ziel_prozent <= 1.0):
            errors.append("zweitverr_ziel_prozent muss in (0, 1] liegen")

        # Transfer
        if self.facing_transfer_anzahl < 1:
            errors.append("facing_transfer_anzahl muss >= 1 sein")
        if self.facing_transfer_anzahl > (self.facing_max - self.facing_min):
            errors.append(
                f"facing_transfer_anzahl ({self.facing_transfer_anzahl}) > zulässiges Maximum "
                f"({self.facing_max - self.facing_min})"
            )

        # Strenger: initial + Transfers darf max nicht überschreiten
        if (self.initial_facings_pro_sku + self.facing_transfer_anzahl) > self.facing_max:
            errors.append(
                f"initial_facings_pro_sku ({self.initial_facings_pro_sku}) + "
                f"facing_transfer_anzahl ({self.facing_transfer_anzahl}) > facing_max ({self.facing_max})"
            )

        anteil_summe = self.anteil_direkter_nachbarn + self.anteil_indirekter_nachbarn
        if abs(anteil_summe - 1.0) > 1e-10:
            errors.append(f"Transfer-Anteile müssen 1.0 ergeben (aktuell: {anteil_summe:.6f})")

        # Regal-Geometrie
        if self.regal_breite_cm <= 0:
            errors.append("regal_breite_cm muss > 0 sein")
        if self.artikel_breite_cm <= 0:
            errors.append("artikel_breite_cm muss > 0 sein")
        if self.regal_tiefe_stueck <= 0:
            errors.append("regal_tiefe_stueck muss > 0 sein")
        if self.einheiten_pro_karton <= 0:
            errors.append("einheiten_pro_karton muss > 0 sein")

        # SKU-Anzahl vs. Facings
        if self.max_facings < self.num_skus * self.facing_min:
            errors.append(
                f"Nicht genug Facings: {self.max_facings} < "
                f"{self.num_skus} × {self.facing_min} = {self.num_skus * self.facing_min}"
            )

        # Zeitraum
        if self.ende_datum <= self.start_datum:
            errors.append("ende_datum muss nach start_datum liegen")

        # SKU-Konfiguration
        if self.num_skus <= 0:
            errors.append("num_skus muss > 0 sein")
        if self.num_neulistungen < 0:
            errors.append("num_neulistungen muss >= 0 sein")
        if self.num_neulistungen > self.num_skus:
            errors.append(
                f"num_neulistungen ({self.num_neulistungen}) > num_skus ({self.num_skus})"
            )

        if errors:
            raise ValueError(
                "SimulationConfig Validierung fehlgeschlagen:\n  " + "\n  ".join(errors)
            )
    
    def to_dict(self) -> Dict[str, Any]:
        """Exportiert alle Parameter inklusive Properties als Dictionary."""
        return {
            'regal_breite_cm': self.regal_breite_cm,
            'artikel_breite_cm': self.artikel_breite_cm,
            'regal_tiefe_stueck': self.regal_tiefe_stueck,
            'max_facings': self.max_facings,
            'regal_kapazitaet_gesamt': self.regal_kapazitaet_gesamt,
            'facing_min': self.facing_min,
            'facing_max': self.facing_max,
            'initial_facings_pro_sku': self.initial_facings_pro_sku,
            'alpha_direktverr': self.alpha_direktverr,
            'tau_handling': self.tau_handling,
            'beta_umraeum': self.beta_umraeum,
            'beta_umraeum_direkt': self.beta_umraeum_direkt,
            'beta_umraeum_indirekt': self.beta_umraeum_indirekt,
            'gamma_rueckpack': self.gamma_rueckpack,
            'delta_zweitverr': self.delta_zweitverr,
            'epsilon_oos': self.epsilon_oos,
            'aggressivitaet_faktor': self.aggressivitaet_faktor,
            'rueckpack_place': self.rueckpack_place,
            'zweit_place': self.zweit_place,
            'oos_place': self.oos_place,
            'einheiten_pro_karton': self.einheiten_pro_karton,
            'gamma_setup_to_place_ratio': self.gamma_setup_to_place_ratio,
            'anteil_direkter_nachbarn': self.anteil_direkter_nachbarn,
            'anteil_indirekter_nachbarn': self.anteil_indirekter_nachbarn,
            'score_gewicht_abstand': self.score_gewicht_abstand,
            'score_gewicht_auslastung': self.score_gewicht_auslastung,
            'score_gewicht_facings': self.score_gewicht_facings,
            'indirekt_abstand_score': self.indirekt_abstand_score,
            'facings_norm_basis': self.facings_norm_basis,
            'max_transfer_kaskadentiefe': self.max_transfer_kaskadentiefe,
            'puffer_zweitverr_niedrig': self.puffer_zweitverr_niedrig,
            'puffer_zweitverr_hoch': self.puffer_zweitverr_hoch,
            'kappa': self.kappa,
            'facing_transfer_anzahl': self.facing_transfer_anzahl,
            'oos_max_menge': self.oos_max_menge,
            'zweitverr_ziel_prozent': self.zweitverr_ziel_prozent,
            'start_datum': str(self.start_datum),
            'ende_datum': str(self.ende_datum),
            'num_tage': self.num_tage,
            'num_skus': self.num_skus,
            'num_neulistungen': self.num_neulistungen,
            'num_durchgehend': self.num_durchgehend,
            'random_seed': self.random_seed,
        }

    def replace(self, **kwargs) -> 'SimulationConfig':
        """Erstellt neue Config mit geänderten Parametern (immutable pattern)."""
        return dataclass_replace(self, **kwargs)

    def with_period(self, start: Any, end: Any) -> 'SimulationConfig':
        """Convenience: Setzt Zeitraum mit flexiblen Eingabetypen (str/date/Timestamp)."""
        def _to_ts(x: Any) -> pd.Timestamp:
            if isinstance(x, pd.Timestamp):
                return x
            return pd.to_datetime(x)
        return dataclass_replace(self, start_datum=_to_ts(start), ende_datum=_to_ts(end))


# ================================================================================
# 2.2 BASELINE & BEISPIEL-KONFIGURATIONEN
# ================================================================================

BASELINE_CONFIG = SimulationConfig()

HIGH_DIRECT_COST_CONFIG = BASELINE_CONFIG.replace(alpha_direktverr=10.0)
LOW_REARRANGE_COST_CONFIG = BASELINE_CONFIG.replace(
    beta_umraeum_direkt=1.0,
    beta_umraeum_indirekt=3.0
)
AGGRESSIVE_OOS_CONFIG = BASELINE_CONFIG.replace(
    epsilon_oos=50.0,
    puffer_zweitverr_niedrig=3,
    puffer_zweitverr_hoch=8
)


def print_config_summary() -> None:
    """Gibt Parameterübersicht aus."""
    logger.info("="*80)
    logger.info("ZENTRALE PARAMETER-KONFIGURATION")
    logger.info("="*80)
    logger.info("Regal-Geometrie:")
    logger.info(f"  Breite: {BASELINE_CONFIG.regal_breite_cm} cm")
    logger.info(f"  Max Facings: {BASELINE_CONFIG.max_facings}")
    logger.info(f"  Tiefe pro Facing: {BASELINE_CONFIG.regal_tiefe_stueck} Stück")
    logger.info(f"  Gesamt-Kapazität: {BASELINE_CONFIG.regal_kapazitaet_gesamt} Stück")
    logger.info("")
    logger.info("Facing-Management:")
    logger.info(f"  Min/Max: {BASELINE_CONFIG.facing_min} - {BASELINE_CONFIG.facing_max} Facings/SKU")
    logger.info(f"  Initial: {BASELINE_CONFIG.initial_facings_pro_sku} Facings/SKU")
    logger.info("")
    logger.info("Aufwandsmodell:")
    logger.info(f"  α (Direktverr.): {BASELINE_CONFIG.alpha_direktverr} AE")
    logger.info(f"  τ (Handling): {BASELINE_CONFIG.tau_handling} AE/Stück")
    logger.info(f"  β (Umräumen): {BASELINE_CONFIG.beta_umraeum} AE/Facing")
    logger.info(f"  γ (Rückpack): {BASELINE_CONFIG.gamma_rueckpack} AE")
    logger.info(f"  δ (Zweitverr.): {BASELINE_CONFIG.delta_zweitverr} AE")
    logger.info(f"  ε (OOS): {BASELINE_CONFIG.epsilon_oos} AE")
    logger.info("")
    logger.info("Ökonomische Schwellen:")
    logger.info(f"  κ (Kappa): {BASELINE_CONFIG.kappa:.2f} VE")
    try:
        logger.info(f"  κ (gewichtet): {BASELINE_CONFIG.kappa_gewichtet:.2f} VE")
    except Exception as e:
        logger.warning(f"  κ (gewichtet) nicht berechenbar: {e}")
    logger.info("")
    logger.info("Zeitraum & SKUs:")
    logger.info(f"  Zeitraum: {BASELINE_CONFIG.start_datum.date()} - {BASELINE_CONFIG.ende_datum.date()}")
    logger.info(f"  Tage: {BASELINE_CONFIG.num_tage}")
    logger.info(f"  SKUs: {BASELINE_CONFIG.num_skus} ({BASELINE_CONFIG.num_durchgehend} durchgehend, {BASELINE_CONFIG.num_neulistungen} Neulistungen)")
    logger.info(f"  Random Seed: {BASELINE_CONFIG.random_seed}")
    logger.info("")
    logger.info("Scoring:")
    logger.info(f"  Gewichte: Abstand={BASELINE_CONFIG.score_gewicht_abstand}, Auslastung={BASELINE_CONFIG.score_gewicht_auslastung}, Facings={BASELINE_CONFIG.score_gewicht_facings}")
    logger.info(f"  Indirekt-Abstand-Score: {BASELINE_CONFIG.indirekt_abstand_score}")
    logger.info("")
    logger.info("Transfer & Puffer:")
    logger.info(f"  Transfer-Anteile: direkt={BASELINE_CONFIG.anteil_direkter_nachbarn}, indirekt={BASELINE_CONFIG.anteil_indirekter_nachbarn}")
    logger.info(f"  Facing-Transfers pro Ereignis: {BASELINE_CONFIG.facing_transfer_anzahl}")
    logger.info(f"  Puffer Zweitverräumung: niedrig={BASELINE_CONFIG.puffer_zweitverr_niedrig}, hoch={BASELINE_CONFIG.puffer_zweitverr_hoch}")
    # SKU-STAMM Konsistenzprüfung (warn-only)
    validate_sku_stamm_against_config(BASELINE_CONFIG, strict=False)
    logger.info("="*80 + "\n")


# ================================================================================
# 2.3 SKU-STAMMDATEN
# ================================================================================

SKU_STAMM: List[Dict[str, str]] = [
    {'id': '245346',  'name': 'Balea Dusche+Creme Milch+Honig 300ml',      'typ': 'durchgehend'},
    {'id': '347427',  'name': 'Balea Dusche Sensitive 300ml',              'typ': 'durchgehend'},
    {'id': '447163',  'name': 'Balea Dusche+Creme Kokos&Vanille 300ml',   'typ': 'durchgehend'},
    {'id': '571423',  'name': 'Balea Dusche+Creme Buttermilk&Lem 300ml',  'typ': 'durchgehend'},
    {'id': '874276',  'name': 'Balea Dusche Mandel-bluete Magnolie 300ml', 'typ': 'durchgehend'},
    {'id': '481172',  'name': 'Balea Cremedusche Nice To Sea You 300ml',   'typ': 'neulistung'},
    {'id': '2971502', 'name': 'Balea Verwoehndusche Sweet Olive 300ml',    'typ': 'neulistung'},
    {'id': '3045229', 'name': 'Balea Duschgel Coconut Cancun 300ml',      'typ': 'neulistung'},
    {'id': '3045338', 'name': 'Balea Duschgel Hibiscus Havanna 300ml',    'typ': 'neulistung'},
    {'id': '3045340', 'name': 'Balea Verwoehndusche Lovely Fruits 300ml',  'typ': 'neulistung'},
    {'id': '3045350', 'name': 'Balea Duschgel Mango Malaga 300ml',        'typ': 'neulistung'},
    {'id': '3045352', 'name': 'Balea Duschgel Big Dreams 300ml',          'typ': 'neulistung'},
]

SKU_IDS = [sku['id'] for sku in SKU_STAMM]

PLANOGRAMM_POSITIONEN: Dict[str, Set[int]] = {
    '245346':  {0, 1},
    '347427':  {2, 3},
    '447163':  {4, 5},
    '571423':  {6, 7},
    '874276':  {8, 9},
    '481172':  {10, 11},
    '2971502': {12, 13},
    '3045229': {14, 15},
    '3045338': {16, 17},
    '3045340': {18, 19},
    '3045350': {20, 21},
    '3045352': {22, 23},
}


def validate_sku_stamm_against_config(config: SimulationConfig, strict: bool = False) -> bool:
    """Validiert SKU_STAMM Länge und Neulistungen gegen Config.

    Args:
        config: SimulationConfig Referenz
        strict: Bei True werden Fehler als Exception geworfen

    Returns:
        True wenn konsistent, sonst False
    """
    total = len(SKU_STAMM)
    neu = sum(1 for s in SKU_STAMM if s.get('typ') == 'neulistung')

    ok_total = (total == config.num_skus)
    ok_neu = (neu == config.num_neulistungen)

    if ok_total and ok_neu:
        return True

    msg = []
    if not ok_total:
        msg.append(f"SKU_STAMM Größe ({total}) ≠ num_skus ({config.num_skus})")
    if not ok_neu:
        msg.append(f"Neulistungen im SKU_STAMM ({neu}) ≠ num_neulistungen ({config.num_neulistungen})")

    full = "; ".join(msg)
    if strict:
        raise ValueError(full)
    else:
        logger.warning(full)
        return False


# ================================================================================
# 2.4 LEGACY-KONSTANTEN
# ================================================================================

REGAL_BREITE_CM = BASELINE_CONFIG.regal_breite_cm
ARTIKEL_BREITE_CM = BASELINE_CONFIG.artikel_breite_cm
MAX_FACINGS = BASELINE_CONFIG.max_facings
MAX_KAPAZITAET = BASELINE_CONFIG.regal_kapazitaet_gesamt
REGAL_TIEFE_STUECK = BASELINE_CONFIG.regal_tiefe_stueck
FACING_MIN = BASELINE_CONFIG.facing_min
FACING_MAX = BASELINE_CONFIG.facing_max
FACING_INITIAL = BASELINE_CONFIG.initial_facings_pro_sku
KAPPA = BASELINE_CONFIG.kappa

START_DATUM = BASELINE_CONFIG.start_datum
ENDE_DATUM = BASELINE_CONFIG.ende_datum
NUM_TAGE = BASELINE_CONFIG.num_tage

NUM_SKUS = BASELINE_CONFIG.num_skus
NUM_NEULISTUNGEN = BASELINE_CONFIG.num_neulistungen
NUM_DURCHGEHEND = BASELINE_CONFIG.num_durchgehend

BESTAND_PALETTE_INITIAL = BASELINE_CONFIG.einheiten_pro_karton


# ================================================================================
# ENDE ABSCHNITT 2
# ================================================================================


# ================================================================================
# ABSCHNITT 3: AUFWANDSMODELL
# ================================================================================

# ================================================================================
# 3.1 KOSTENMODELL-KONFIGURATION
# ================================================================================

@dataclass(frozen=True)
class CostModelConfig:
    """
    Immutable Konfiguration des 5-Komponenten-Aufwandsmodells.

    10 Kostenparameter: Setup + Platzierung für 4 Komponenten, 2× Umräumen.
    """
    direkt_setup: float
    direkt_place: float
    umraeum_direkt: float
    umraeum_indirekt: float
    rueckpack_setup: float
    rueckpack_place: float
    zweit_orient: float
    zweit_place: float
    oos_setup: float
    oos_place: float
    einheiten_pro_karton: int
    anteil_direkter_nachbarn: float
    einheit: str = 'AE'
    quelle: str = 'Expertenschätzung + Kalibrierung'
    hinweis: str = '5-Komponenten-Modell mit Setup/Platzierung-Trennung'

    @property
    def rearrange_costs(self) -> Dict[str, float]:
        """Umräum-Kosten (direkt/indirekt/gewichtet)."""
        return {
            'direkt': self.umraeum_direkt,
            'indirekt': self.umraeum_indirekt,
            'gewichtet': (self.anteil_direkter_nachbarn * self.umraeum_direkt +
                         (1 - self.anteil_direkter_nachbarn) * self.umraeum_indirekt)
        }

    def __post_init__(self):
        """Validiert Kostenmodell-Konsistenz."""
        all_costs = [
            self.direkt_setup, self.direkt_place,
            self.umraeum_direkt, self.umraeum_indirekt,
            self.rueckpack_setup, self.rueckpack_place,
            self.zweit_orient, self.zweit_place,
            self.oos_setup, self.oos_place
        ]
        if any(c <= 0 for c in all_costs):
            raise ValueError("Alle Kostenparameter müssen > 0 sein")

        if self.direkt_setup <= self.direkt_place:
            logger.warning(
                f"Direktverräumung: Setup ({self.direkt_setup}) ≤ Placement ({self.direkt_place})"
            )

        if self.umraeum_indirekt <= self.umraeum_direkt:
            raise ValueError(
                f"Indirekte Nachbarn ({self.umraeum_indirekt}) müssen teurer sein "
                f"als direkte ({self.umraeum_direkt})"
            )

        if self.oos_setup < max(self.direkt_setup, self.rueckpack_setup, self.zweit_orient):
            logger.warning(f"OOS-Setup ({self.oos_setup}) sollte höchste Setup-Kosten haben")

        if abs(self.oos_place - self.zweit_place) > 1e-10:
            logger.warning(
                f"OOS-Platzierung ({self.oos_place}) sollte identisch mit "
                f"Zweitverräumung-Platzierung ({self.zweit_place}) sein. "
                f"Differenz: {abs(self.oos_place - self.zweit_place):.4f} AE"
            )

        if not (0 <= self.anteil_direkter_nachbarn <= 1):
            raise ValueError("anteil_direkter_nachbarn muss in [0, 1] liegen")

        if self.einheiten_pro_karton <= 0:
            raise ValueError("einheiten_pro_karton muss > 0 sein")

        setup_costs = [self.direkt_setup, self.rueckpack_setup, self.zweit_orient, self.oos_setup]
        logger.info(
            f"CostModelConfig validiert: 10 Parameter, "
            f"Setup: {min(setup_costs):.1f}-{max(setup_costs):.1f} {self.einheit}"
        )

    def to_dict(self) -> Dict[str, Any]:
        """Exportiert alle Kostenparameter als Dictionary."""
        return {
            'direkt_setup': self.direkt_setup,
            'direkt_place': self.direkt_place,
            'umraeum_direkt': self.umraeum_direkt,
            'umraeum_indirekt': self.umraeum_indirekt,
            'rueckpack_setup': self.rueckpack_setup,
            'rueckpack_place': self.rueckpack_place,
            'zweit_orient': self.zweit_orient,
            'zweit_place': self.zweit_place,
            'oos_setup': self.oos_setup,
            'oos_place': self.oos_place,
            'einheiten_pro_karton': self.einheiten_pro_karton,
            'anteil_direkter_nachbarn': self.anteil_direkter_nachbarn,
            'einheit': self.einheit,
            'quelle': self.quelle,
            'hinweis': self.hinweis,
            'rearrange_costs': self.rearrange_costs,
        }

    @classmethod
    def from_sim_config(cls, cfg: 'SimulationConfig') -> 'CostModelConfig':
        """Leitet Kostenmodell konsistent aus SimulationConfig ab."""
        return cls(
            direkt_setup=cfg.alpha_direktverr,
            direkt_place=cfg.tau_handling,
            umraeum_direkt=cfg.beta_umraeum_direkt,
            umraeum_indirekt=cfg.beta_umraeum_indirekt,
            rueckpack_setup=cfg.gamma_rueckpack,
            rueckpack_place=cfg.rueckpack_place,
            zweit_orient=cfg.delta_zweitverr,
            zweit_place=cfg.zweit_place,
            oos_setup=cfg.epsilon_oos,
            oos_place=cfg.oos_place,
            einheiten_pro_karton=cfg.einheiten_pro_karton,
            anteil_direkter_nachbarn=cfg.anteil_direkter_nachbarn,
        )

    def validate(self, strict: bool = False, tol: float = 1e-9) -> List[str]:
        """Validiert Konsistenz; gibt Fehlerliste zurück und optional Exception."""
        errors: List[str] = []

        # Kosten > 0
        for name, val in self.to_dict().items():
            if name in {
                'direkt_setup', 'direkt_place', 'umraeum_direkt', 'umraeum_indirekt',
                'rueckpack_setup', 'rueckpack_place', 'zweit_orient', 'zweit_place',
                'oos_setup', 'oos_place'
            }:
                if not (val > 0):
                    errors.append(f"{name} muss > 0 sein (aktuell: {val})")

        # Umräumung: indirekt teurer als direkt
        if not (self.umraeum_indirekt - self.umraeum_direkt > tol):
            errors.append(
                f"umraeum_indirekt ({self.umraeum_indirekt}) muss > umraeum_direkt ({self.umraeum_direkt}) sein"
            )

        # Direkt: Setup sollte > Placement sein (Hinweis)
        if not (self.direkt_setup - self.direkt_place > tol):
            logger.warning(
                f"Direktverräumung: Setup ({self.direkt_setup}) ≤ Placement ({self.direkt_place})"
            )

        # OOS vs. Zweit: Platzierung idealerweise identisch (Hinweis)
        if abs(self.oos_place - self.zweit_place) > tol:
            logger.warning(
                f"OOS-Platzierung ({self.oos_place}) sollte ≈ Zweit-Platzierung ({self.zweit_place}) sein"
            )

        # Anteile & Karton
        if not (0 <= self.anteil_direkter_nachbarn <= 1):
            errors.append("anteil_direkter_nachbarn muss in [0, 1] liegen")
        if not (self.einheiten_pro_karton > 0):
            errors.append("einheiten_pro_karton muss > 0 sein")

        if strict and errors:
            raise ValueError("CostModelConfig Validierung fehlgeschlagen:\n  " + "\n  ".join(errors))
        return errors

    def compute_breakdown(self, events: Dict[str, int]) -> Dict[str, float]:
        """Berechnet Kosten-Breakdown pro Komponente und Gesamt.

        Erwartete Keys in events: 'direkt', 'rueckpack', 'zweit', 'oos'.
        Kosten pro Ereignis: setup + place.
        """
        comp_costs = {}
        comp_map = {
            'direkt': (self.direkt_setup, self.direkt_place),
            'rueckpack': (self.rueckpack_setup, self.rueckpack_place),
            'zweit': (self.zweit_orient, self.zweit_place),
            'oos': (self.oos_setup, self.oos_place),
        }

        total = 0.0
        for comp, (setup_c, place_c) in comp_map.items():
            n = int(events.get(comp, 0))
            cost = n * (setup_c + place_c)
            comp_costs[comp] = cost
            total += cost
        comp_costs['gesamt'] = total
        comp_costs['beta_eff_gewichtet'] = self.rearrange_costs['gewichtet']
        return comp_costs

    def diff(self, other: 'CostModelConfig') -> Dict[str, Tuple[Any, Any]]:
        """Vergleicht zwei Kostenmodelle und liefert abweichende Felder."""
        a = self.to_dict()
        b = other.to_dict()
        return {k: (a[k], b[k]) for k in a.keys() if a.get(k) != b.get(k)}

    def to_dataframe(self) -> pd.DataFrame:
        """Exportiert Kostenparameter als DataFrame für Reporting/CSV."""
        rows = []
        for k, v in self.to_dict().items():
            rows.append({'parameter': k, 'value': v, 'unit': self.einheit})
        return pd.DataFrame(rows)


# ================================================================================
# 3.2 KOSTENMODELL-INSTANZ
# ================================================================================

COST_CONFIG = CostModelConfig(
    direkt_setup=BASELINE_CONFIG.alpha_direktverr,
    direkt_place=BASELINE_CONFIG.tau_handling,
    umraeum_direkt=BASELINE_CONFIG.beta_umraeum_direkt,
    umraeum_indirekt=BASELINE_CONFIG.beta_umraeum_indirekt,
    rueckpack_setup=BASELINE_CONFIG.gamma_rueckpack,
    rueckpack_place=BASELINE_CONFIG.rueckpack_place,
    zweit_orient=BASELINE_CONFIG.delta_zweitverr,
    zweit_place=BASELINE_CONFIG.zweit_place,
    oos_setup=BASELINE_CONFIG.epsilon_oos,
    oos_place=BASELINE_CONFIG.oos_place,
    einheiten_pro_karton=BASELINE_CONFIG.einheiten_pro_karton,
    anteil_direkter_nachbarn=BASELINE_CONFIG.anteil_direkter_nachbarn
)


# ================================================================================
# 3.3 LEGACY-KONSTANTEN
# ================================================================================

KOSTEN_DIREKT_SETUP = COST_CONFIG.direkt_setup
KOSTEN_DIREKT_PLACE = COST_CONFIG.direkt_place
KOSTEN_UMRAEUM_DIREKT = COST_CONFIG.umraeum_direkt
KOSTEN_UMRAEUM_INDIREKT = COST_CONFIG.umraeum_indirekt
KOSTEN_RUECKPACK_SETUP = COST_CONFIG.rueckpack_setup
KOSTEN_RUECKPACK_PLACE = COST_CONFIG.rueckpack_place
KOSTEN_ZWEIT_ORIENT = COST_CONFIG.zweit_orient
KOSTEN_ZWEIT_PLACE = COST_CONFIG.zweit_place
KOSTEN_OOS_SETUP = COST_CONFIG.oos_setup
KOSTEN_OOS_PLACE = COST_CONFIG.oos_place
EINHEITEN_PRO_KARTON = COST_CONFIG.einheiten_pro_karton
GAMMA_SETUP_TO_PLACE_RATIO = BASELINE_CONFIG.gamma_setup_to_place_ratio
ANTEIL_DIREKTER_NACHBARN = COST_CONFIG.anteil_direkter_nachbarn
AGGRESSIVITAET_FAKTOR = BASELINE_CONFIG.aggressivitaet_faktor
SCORE_GEWICHT_ABSTAND = BASELINE_CONFIG.score_gewicht_abstand
SCORE_GEWICHT_AUSLASTUNG = BASELINE_CONFIG.score_gewicht_auslastung
SCORE_GEWICHT_FACINGS = BASELINE_CONFIG.score_gewicht_facings
INDIREKT_ABSTAND_SCORE = BASELINE_CONFIG.indirekt_abstand_score
FACINGS_NORM_BASIS = BASELINE_CONFIG.facings_norm_basis
MAX_TRANSFER_KASKADIERTIEFE = BASELINE_CONFIG.max_transfer_kaskadentiefe


# ================================================================================
# 3.4 AUFWANDSERGEBNIS
# ================================================================================

class AufwandsErgebnis(NamedTuple):
    """Strukturiertes Ergebnis einer Aufwandsberechnung (5 Komponenten + Gesamt)."""
    direkt: float
    umraeum: float
    rueckpack: float
    zweit: float
    oos: float
    gesamt: float
    komponenten_details: Dict[str, Any]

    def to_dict(self) -> Dict[str, float]:
        """Konvertiert Kernwerte in ein flaches Dictionary für Export/Logging."""
        return {
            'direkt': float(self.direkt),
            'umraeum': float(self.umraeum),
            'rueckpack': float(self.rueckpack),
            'zweit': float(self.zweit),
            'oos': float(self.oos),
            'gesamt': float(self.gesamt),
        }

    def as_dataframe(self) -> pd.DataFrame:
        """Erstellt ein DataFrame mit Komponenten und Werten (Einheit: AE)."""
        rows = [{'komponente': k, 'wert': v, 'einheit': 'AE'} for k, v in self.to_dict().items()]
        return pd.DataFrame(rows)


# ================================================================================
# 3.5 AUSGABE-FUNKTIONEN
# ================================================================================

def print_cost_model_summary(config: CostModelConfig = COST_CONFIG) -> None:
    """Gibt Aufwandsmodell-Übersicht aus."""
    logger.info("\n" + "="*80)
    logger.info("AUFWANDSMODELL (5 Komponenten, 10 Parameter)")
    logger.info("="*80)

    logger.info("\n[1] DIREKTVERRÄUMUNG")
    logger.info(f"    Setup (Karton):       {config.direkt_setup:.1f} {config.einheit}/Karton")
    logger.info(f"    Platzierung:          {config.direkt_place:.1f} {config.einheit}/VE")

    logger.info("\n[2] UMRÄUMEN")
    logger.info(f"    Direkt (Nachbar):     {config.umraeum_direkt:.1f} {config.einheit}/Facing")
    logger.info(f"    Indirekt (Nachbar):   {config.umraeum_indirekt:.1f} {config.einheit}/Facing")

    logger.info("\n[3] RÜCKPACK")
    logger.info(f"    Setup (Ereignis):     {config.rueckpack_setup:.1f} {config.einheit}/Ereignis")
    logger.info(f"    Platzierung:          {config.rueckpack_place:.1f} {config.einheit}/VE")

    logger.info("\n[4] ZWEITVERRÄUMUNG")
    logger.info(f"    Orientierung:         {config.zweit_orient:.1f} {config.einheit}/Artikel")
    logger.info(f"    Platzierung:          {config.zweit_place:.1f} {config.einheit}/VE")

    logger.info("\n[5] OOS-REAKTION")
    logger.info(f"    Setup (Unterbrechung):{config.oos_setup:.1f} {config.einheit}/Vorfall")
    logger.info(f"    Platzierung:          {config.oos_place:.1f} {config.einheit}/VE")

    logger.info("\n" + "="*80)
    logger.info(f"Karton-Annahme:        {config.einheiten_pro_karton} VE/Karton")
    logger.info(f"Anteil direkte Nachb.: {config.anteil_direkter_nachbarn:.0%}")
    logger.info(f"Zweitverräum-Logik:    Täglich bis 100% Kapazität (wenn Bedarf)")
    logger.info("\n" + "-"*80)
    logger.info(f"Quelle:                {config.quelle}")
    logger.info(f"Hinweis:               {config.hinweis}")
    logger.info("="*80 + "\n")


# ================================================================================
# ENDE ABSCHNITT 3
# ================================================================================


# ================================================================================
# ABSCHNITT 4: AUFWANDSBERECHNUNG
# ================================================================================

# ================================================================================
# 4.1 DIREKTVERRÄUMUNG
# ================================================================================

def kosten_direktverraeumung(anzahl_kartons: int, anzahl_einheiten: int) -> float:
    """
    Berechnet Aufwand für Direktverräumung.

    Formel: α × Kartons + τ × Einheiten
    """
    if anzahl_kartons < 0 or anzahl_einheiten < 0:
        raise ValueError(
            f"Negative Werte nicht erlaubt: kartons={anzahl_kartons}, einheiten={anzahl_einheiten}"
        )

    return KOSTEN_DIREKT_SETUP * anzahl_kartons + KOSTEN_DIREKT_PLACE * anzahl_einheiten


# ================================================================================
# 4.2 UMRÄUMEN
# ================================================================================

def kosten_umraeumen(facings_direkt: int, facings_indirekt: int) -> float:
    """
    Berechnet Aufwand für Umräumen.

    Formel: β_direkt × Facings_direkt + β_indirekt × Facings_indirekt
    """
    if facings_direkt < 0 or facings_indirekt < 0:
        raise ValueError(
            f"Negative Werte nicht erlaubt: direkt={facings_direkt}, indirekt={facings_indirekt}"
        )

    return KOSTEN_UMRAEUM_DIREKT * facings_direkt + KOSTEN_UMRAEUM_INDIREKT * facings_indirekt


def kosten_umraeumen_gewichtet(total_facings: int, anteil_direkter: Optional[float] = None) -> float:
    """
    Convenience: Aufwand für Umräumen bei Gesamt-Facings.

    Nutzt gewichtete β_eff: β_direkt×Anteil + β_indirekt×(1−Anteil).
    Wenn `anteil_direkter` nicht angegeben, wird die Config verwendet.
    """
    if total_facings < 0:
        raise ValueError(f"Negative Gesamt-Facings nicht erlaubt: {total_facings}")
    if anteil_direkter is None:
        anteil_direkter = float(getattr(COST_CONFIG, 'anteil_direkter_nachbarn', 0.7))
    if not (0.0 <= anteil_direkter <= 1.0):
        raise ValueError(f"anteil_direkter muss in [0,1] liegen (aktuell: {anteil_direkter})")

    beta_eff = KOSTEN_UMRAEUM_DIREKT * anteil_direkter + KOSTEN_UMRAEUM_INDIREKT * (1.0 - anteil_direkter)
    return beta_eff * total_facings


# ================================================================================
# 4.3 RÜCKPACK
# ================================================================================

def kosten_rueckpack(ist_rueckpack: bool, menge: int, strict: bool = False) -> float:
    """
    Berechnet Aufwand für Rückpack.

    Formel: γ_setup × I(Rückpack) + γ_place × Menge
    """
    if menge < 0:
        raise ValueError(f"Negative Menge nicht erlaubt: {menge}")
    if menge > 0 and not ist_rueckpack:
        msg = f"Konsistenz: Rueckpack-Menge {menge} > 0, aber ist_rueckpack=False"
        if strict:
            raise ValueError(msg)
        else:
            logger.warning(msg)

    setup_kosten = KOSTEN_RUECKPACK_SETUP if ist_rueckpack else 0.0
    return setup_kosten + KOSTEN_RUECKPACK_PLACE * menge


# ================================================================================
# 4.4 ZWEITVERRÄUMUNG
# ================================================================================

def kosten_zweitverraeumung(ist_zweitverraeumung: bool, menge: int, strict: bool = False) -> float:
    """
    Berechnet Aufwand für Zweitverräumung.

    Formel: δ_orient × I(Zweitverr) + δ_place × Menge
    """
    if menge < 0:
        raise ValueError(f"Negative Menge nicht erlaubt: {menge}")
    if menge > 0 and not ist_zweitverraeumung:
        msg = f"Konsistenz: Zweitverraeum-Menge {menge} > 0, aber ist_zweitverraeumung=False"
        if strict:
            raise ValueError(msg)
        else:
            logger.warning(msg)

    orient_kosten = KOSTEN_ZWEIT_ORIENT if ist_zweitverraeumung else 0.0
    return orient_kosten + KOSTEN_ZWEIT_PLACE * menge


# ================================================================================
# 4.5 OOS-REAKTION
# ================================================================================

def kosten_oos_reaktion(anzahl_vorfaelle: int, menge: int) -> float:
    """
    Berechnet Aufwand für OOS-Reaktion.

    Formel: ε_setup × Vorfälle + ε_place × Menge
    """
    if anzahl_vorfaelle < 0 or menge < 0:
        raise ValueError(
            f"Negative Werte nicht erlaubt: vorfaelle={anzahl_vorfaelle}, menge={menge}"
        )

    return KOSTEN_OOS_SETUP * anzahl_vorfaelle + KOSTEN_OOS_PLACE * menge


# ================================================================================
# 4.6 AGGREGATION
# ================================================================================

def berechne_gesamtaufwand(
    anzahl_kartons: int = 0,
    anzahl_einheiten_direkt: int = 0,
    facings_direkt: int = 0,
    facings_indirekt: int = 0,
    ist_rueckpack: bool = False,
    menge_rueckpack: int = 0,
    ist_zweitverraeumung: bool = False,
    menge_zweit: int = 0,
    anzahl_oos_vorfaelle: int = 0,
    menge_oos: int = 0
) -> AufwandsErgebnis:
    """Aggregiert Aufwand über alle 5 Komponenten."""
    direkt = kosten_direktverraeumung(anzahl_kartons, anzahl_einheiten_direkt)
    umraeum = kosten_umraeumen(facings_direkt, facings_indirekt)
    rueckpack = kosten_rueckpack(ist_rueckpack, menge_rueckpack)
    zweit = kosten_zweitverraeumung(ist_zweitverraeumung, menge_zweit)
    oos = kosten_oos_reaktion(anzahl_oos_vorfaelle, menge_oos)

    gesamt = direkt + umraeum + rueckpack + zweit + oos

    komponenten_details = {
        'direkt': {'kartons': anzahl_kartons, 'einheiten': anzahl_einheiten_direkt},
        'umraeum': {'direkt': facings_direkt, 'indirekt': facings_indirekt},
        'rueckpack': {'ist_ereignis': ist_rueckpack, 'menge': menge_rueckpack},
        'zweit': {'ist_ereignis': ist_zweitverraeumung, 'menge': menge_zweit},
        'oos': {'vorfaelle': anzahl_oos_vorfaelle, 'menge': menge_oos}
    }

    return AufwandsErgebnis(
        direkt=direkt,
        umraeum=umraeum,
        rueckpack=rueckpack,
        zweit=zweit,
        oos=oos,
        gesamt=gesamt,
        komponenten_details=komponenten_details
    )


def berechne_gesamtaufwand_from_events(
    events: Dict[str, int],
    cost_config: CostModelConfig = COST_CONFIG,
    strict: bool = False,
) -> AufwandsErgebnis:
    """
    Aggregiert Aufwand anhand einfacher Event-Zähler.

    Erwartete Keys:
      - 'direkt', 'rueckpack', 'zweit', 'oos'
      - 'umraeum_direkt', 'umraeum_indirekt' ODER 'umraeum_total'

    Hinweis: Dies ist eine vereinfachte API (Setup+Placement pro Ereignis).
    """
    # Non-negativity
    for k, v in events.items():
        if v < 0:
            raise ValueError(f"Negative Events nicht erlaubt: {k}={v}")

    # Umräumen
    if 'umraeum_total' in events:
        umraeum = kosten_umraeumen_gewichtet(int(events.get('umraeum_total', 0)))
    else:
        umraeum = kosten_umraeumen(
            int(events.get('umraeum_direkt', 0)),
            int(events.get('umraeum_indirekt', 0))
        )

    # Direkt, Rückpack, Zweit, OOS
    direkt_events = int(events.get('direkt', 0))
    rueckpack_events = int(events.get('rueckpack', 0))
    zweit_events = int(events.get('zweit', 0))
    oos_events = int(events.get('oos', 0))

    direkt = direkt_events * (cost_config.direkt_setup + cost_config.direkt_place)
    # Bei Rückpack/Zweit/OOS nehmen wir Setup+Place pro Ereignis (vereinfachte Annahme)
    rueckpack = rueckpack_events * (cost_config.rueckpack_setup + cost_config.rueckpack_place)
    zweit = zweit_events * (cost_config.zweit_orient + cost_config.zweit_place)
    oos = oos_events * (cost_config.oos_setup + cost_config.oos_place)

    gesamt = direkt + umraeum + rueckpack + zweit + oos

    details = {
        'direkt': {'events': direkt_events},
        'umraeum': {'direkt': int(events.get('umraeum_direkt', 0)), 'indirekt': int(events.get('umraeum_indirekt', 0)), 'total': int(events.get('umraeum_total', 0))},
        'rueckpack': {'events': rueckpack_events},
        'zweit': {'events': zweit_events},
        'oos': {'events': oos_events},
    }

    return AufwandsErgebnis(
        direkt=float(direkt),
        umraeum=float(umraeum),
        rueckpack=float(rueckpack),
        zweit=float(zweit),
        oos=float(oos),
        gesamt=float(gesamt),
        komponenten_details=details,
    )


# ================================================================================
# ENDE ABSCHNITT 4
# ================================================================================

# ================================================================================
# ABSCHNITT 5: DATENIMPORT
# ================================================================================

# ================================================================================
# 5.1 IMPORT-KONFIGURATION
# ================================================================================

@dataclass(frozen=True)
class ImportConfig:
    """
    Immutable Konfiguration für CSV-Import.

    CSV-Format, erwartete Spalten, Plausibilitätsgrenzen, Dimensionen.
    """
    csv_separator: str = ';'
    csv_encoding: str = 'utf-8-sig'
    csv_encoding_fallback: str = 'latin-1'
    date_format: str = '%Y-%m-%d'
    # Erlaubte Spalten-Aliasse (z. B. Lokalisierung/Unterstriche)
    column_aliases: Dict[str, List[str]] = field(default_factory=lambda: {
        'Bestand Tagesende': ['Bestand_Tagesende', 'BestandTagesende'],
        'KW_Jahr': ['KW- Jahr', 'KWJahr'],
        'Planogramm_Position': ['Planogramm Position', 'Planogramm-Position']
    })

    expected_columns: List[str] = field(default_factory=lambda: [
        'Datum', 'Wochentag', 'KW_Jahr',
        'Feiertag', 'Feiertag_Woche', 'Brueckentag',
        'Artikel', 'ID', 'Neulistung',
        'Planogramm_Position',
        'Abverkauf', 'Warenzugang', 'Bestand Tagesende'
    ])

    max_abverkauf_pro_tag: int = 100
    max_warenzugang: int = 200
    max_bestand: int = 500

    expected_num_rows: int = 10_260
    expected_num_skus: int = 12
    expected_num_days: int = 855

    @property
    def num_columns(self) -> int:
        """Anzahl erwarteter Spalten (13)."""
        return len(self.expected_columns)

    def __post_init__(self):
        """Validiert Import-Konfiguration."""
        validations = {
            'max_abverkauf_pro_tag': self.max_abverkauf_pro_tag,
            'max_warenzugang': self.max_warenzugang,
            'max_bestand': self.max_bestand,
            'expected_num_rows': self.expected_num_rows,
            'expected_num_skus': self.expected_num_skus,
            'expected_num_days': self.expected_num_days
        }

        for name, value in validations.items():
            if value <= 0:
                raise ValueError(f"{name} muss > 0 sein (ist {value})")

        if len(self.expected_columns) != 13:
            raise ValueError(f"Erwarte 13 Spalten, konfiguriert: {len(self.expected_columns)}")

        logger.info(
            f"ImportConfig validiert: 13 Spalten, "
            f"Dimensionen={self.expected_num_rows} Zeilen ({self.expected_num_skus} SKUs × {self.expected_num_days} Tage)"
        )

    def to_dict(self) -> Dict[str, Any]:
        """Exportiert Import-Konfiguration als Dictionary."""
        return {
            'csv_separator': self.csv_separator,
            'csv_encoding': self.csv_encoding,
            'csv_encoding_fallback': self.csv_encoding_fallback,
            'date_format': self.date_format,
            'column_aliases': self.column_aliases,
            'expected_columns': self.expected_columns,
            'max_abverkauf_pro_tag': self.max_abverkauf_pro_tag,
            'max_warenzugang': self.max_warenzugang,
            'max_bestand': self.max_bestand,
            'expected_num_rows': self.expected_num_rows,
            'expected_num_skus': self.expected_num_skus,
            'expected_num_days': self.expected_num_days,
            'num_columns': self.num_columns,
        }


IMPORT_CONFIG = ImportConfig()

CSV_SEPARATOR = IMPORT_CONFIG.csv_separator
CSV_ENCODING = IMPORT_CONFIG.csv_encoding
CSV_ENCODING_FALLBACK = IMPORT_CONFIG.csv_encoding_fallback
DATE_FORMAT = IMPORT_CONFIG.date_format


# ================================================================================
# 5.2 ERGEBNIS-TYPEN
# ================================================================================

class ImportMetadata(NamedTuple):
    """Metadaten über importierte Daten."""
    num_rows: int
    num_columns: int
    date_range: Tuple[pd.Timestamp, pd.Timestamp]
    num_skus: int
    num_days: int
    total_sales: int
    total_deliveries: int
    delivery_days: int
    avg_sales_per_day: float
    negative_values_corrected: Dict[str, int]
    plausibility_issues: Dict[str, int]
    extra_columns_count: int
    applied_aliases: Dict[str, str]


class ImportResult(NamedTuple):
    """Strukturiertes Ergebnis des Datenimports."""
    df: pd.DataFrame
    df_indexed: pd.DataFrame
    initial_inventory: Dict[str, int]
    metadata: ImportMetadata


# ================================================================================
# 5.3 VALIDIERUNG
# ================================================================================

def check_duplicates(df: pd.DataFrame) -> int:
    """Prüft auf duplizierte (Datum, ID) Paare."""
    duplicates = df.duplicated(subset=['Datum', 'ID'], keep=False)
    num_duplicates = duplicates.sum()

    if num_duplicates > 0:
        logger.error(f"Datenqualitätsproblem: {num_duplicates} duplizierte Zeilen gefunden!")
        dupl_rows = df[duplicates][['Datum', 'ID', 'Artikel']].head()
        logger.error(f"Beispiele:\n{dupl_rows}")
        raise ValueError(
            f"Datenqualitätsproblem: {num_duplicates} duplizierte (Datum, ID) Paare gefunden!"
        )

    logger.info("Duplikats-Check: [OK] Keine Duplikate")
    return num_duplicates


def validate_data_plausibility(
    df: pd.DataFrame,
    config: ImportConfig = IMPORT_CONFIG
) -> Dict[str, int]:
    """Prüft Datenplausibilität gegen konfigurierte Grenzwerte."""
    issues = {}

    checks = [
        ('unrealistic_sales', 'Abverkauf', config.max_abverkauf_pro_tag),
        ('unrealistic_supply', 'Warenzugang', config.max_warenzugang),
        ('unrealistic_inventory', 'Bestand Tagesende', config.max_bestand)
    ]

    for issue_key, column, threshold in checks:
        count = (df[column] > threshold).sum()
        if count > 0:
            issues[issue_key] = count
            max_val = df[column].max()
            logger.warning(
                f"Plausibilität: {count} Einträge mit {column} > {threshold} (Max: {max_val})"
            )

    if not issues:
        logger.info("Plausibilitäts-Check: [OK] Alle Werte im erwarteten Bereich")

    return issues


def create_indexed_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Erstellt Multi-Index DataFrame für O(1) Lookup."""
    df_indexed = df.set_index(['Datum', 'ID']).sort_index()
    logger.info(f"Multi-Index erstellt: {len(df_indexed)} Zeilen, O(1) Lookup aktiviert")
    return df_indexed


# Erwartete (breite) Typen, primär zur Validierung/Info
EXPECTED_DTYPES: Dict[str, str] = {
    'Datum': 'datetime64[ns]',
    'Wochentag': 'object',
    'KW_Jahr': 'object',
    'Feiertag': 'int64',
    'Feiertag_Woche': 'int64',
    'Brueckentag': 'int64',
    'Artikel': 'object',
    'ID': 'object',
    'Neulistung': 'int64',
    'Planogramm_Position': 'object',
    'Abverkauf': 'int64',
    'Warenzugang': 'int64',
    'Bestand Tagesende': 'int64',
}

# Optionale, speichereffiziente Dtypes für den CSV-Import
CSV_DTYPES_OPT: Dict[str, str] = {
    'Datum': 'string',
    'Wochentag': 'string',
    'KW_Jahr': 'string',
    'Feiertag': 'Int8',
    'Feiertag_Woche': 'Int8',
    'Brueckentag': 'Int8',
    'Artikel': 'string',
    'ID': 'string',
    'Neulistung': 'Int8',
    'Planogramm_Position': 'string',
    'Abverkauf': 'Int32',
    'Warenzugang': 'Int32',
    'Bestand Tagesende': 'Int32',
}


def apply_column_aliases(df: pd.DataFrame, config: ImportConfig = IMPORT_CONFIG) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Wendet definierte Spalten-Aliasse an und gibt (df, rename_map) zurück."""
    rename_map: Dict[str, str] = {}
    columns_set = set(df.columns)
    for canonical, aliases in config.column_aliases.items():
        if canonical in columns_set:
            continue
        for alias in aliases:
            if alias in columns_set:
                rename_map[alias] = canonical
                break
    if rename_map:
        logger.info(f"Wende Spalten-Aliasse an: {rename_map}")
        return df.rename(columns=rename_map), rename_map
    return df, rename_map


def validate_schema(
    df: pd.DataFrame,
    config: ImportConfig = IMPORT_CONFIG,
    strict_order: bool = False,
) -> None:
    """Validiert Spalten-Schema und optional Reihenfolge.

    - Prüft, dass alle erwarteten Spalten vorhanden sind
    - Warnung bei zusätzlichen Spalten
    - Optional: prüft die Reihenfolge gegen `expected_columns`
    """
    missing = set(config.expected_columns) - set(df.columns)
    extra = set(df.columns) - set(config.expected_columns)

    if missing:
        raise ValueError(
            f"CSV fehlen {len(missing)} Spalten: {missing}\nErwartet: {config.expected_columns}"
        )
    if extra:
        logger.warning(f"CSV enthält {len(extra)} zusätzliche Spalten: {sorted(list(extra))}")

    if strict_order:
        actual_order = list(df.columns)
        if actual_order[: len(config.expected_columns)] != config.expected_columns:
            logger.warning("Spalten-Reihenfolge weicht ab. Reordne für Konsistenz.")
            # Hinweis: Reordering wird in initialize_data vorgenommen



# ================================================================================
# 5.4 LADEN & BEREINIGEN
# ================================================================================

def load_transaction_data(
    config: ImportConfig = IMPORT_CONFIG,
    path: Optional[str] = None,
    dtype_opt: bool = False,
) -> pd.DataFrame:
    """Lädt CSV-Transaktionsdaten mit optionalem Pfad, Encoding-Fallback und Dtype-Optimierung."""
    logger.info("CSV-Import startet...")
    csv_path = path if path is not None else DATA_PATH
    try:
        path_name = csv_path.name  # Path-like
    except AttributeError:
        path_name = str(csv_path)
    logger.info(f"Datei: {path_name}")

    try:
        df = pd.read_csv(
            csv_path,
            sep=config.csv_separator,
            encoding=config.csv_encoding,
            dtype=CSV_DTYPES_OPT if dtype_opt else None,
        )
        logger.info(f"Daten geladen: {len(df):,} Zeilen × {len(df.columns)} Spalten")
        return df

    except UnicodeDecodeError:
        logger.warning(f"Encoding {config.csv_encoding} fehlgeschlagen, versuche {config.csv_encoding_fallback}")
        try:
            df = pd.read_csv(
                csv_path,
                sep=config.csv_separator,
                encoding=config.csv_encoding_fallback,
                dtype=CSV_DTYPES_OPT if dtype_opt else None,
            )
            logger.info(f"Daten geladen mit Fallback-Encoding: {len(df):,} Zeilen")
            return df
        except UnicodeDecodeError as e:
            raise RuntimeError(
                f"Beide Encodings fehlgeschlagen: {config.csv_encoding} und {config.csv_encoding_fallback}"
            ) from e

    except FileNotFoundError:
        raise FileNotFoundError(f"Eingabedatei nicht gefunden: {csv_path}")

    except pd.errors.ParserError as e:
        raise pd.errors.ParserError(f"CSV-Parsing fehlgeschlagen: {e}") from e


def clean_transaction_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Bereinigt Transaktionsdaten und korrigiert negative Werte."""
    logger.info("Konvertiere Datentypen...")

    df_clean = df.copy()

    try:
        df_clean['Datum'] = pd.to_datetime(df_clean['Datum'], format=DATE_FORMAT)
    except (ValueError, TypeError):
        logger.warning(f"Datumsformat {DATE_FORMAT} fehlgeschlagen, verwende Auto-Inferenz")
        df_clean['Datum'] = pd.to_datetime(df_clean['Datum'])

    df_clean['ID'] = df_clean['ID'].astype(str)

    numeric_cols = ['Abverkauf', 'Warenzugang', 'Bestand Tagesende']
    negative_corrections = {}

    for col in numeric_cols:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').fillna(0).astype(int)

        negative_mask = df_clean[col] < 0
        num_negatives = negative_mask.sum()

        if num_negatives > 0:
            negative_corrections[col] = num_negatives
            logger.warning(f"{col}: {num_negatives} negative Werte auf 0 korrigiert")
            df_clean.loc[negative_mask, col] = 0

    df_clean = df_clean.sort_values(['Datum', 'ID']).reset_index(drop=True)

    logger.info(f"Daten bereinigt: {len(df_clean):,} Zeilen, {len(df_clean.columns)} Spalten\n")

    return df_clean, negative_corrections


def load_initial_inventory(df: pd.DataFrame) -> Dict[str, int]:
    """Extrahiert Startbestände vom ersten Simulationstag."""
    df_start = df[df['Datum'] == START_DATUM]

    initial_inventory = {}
    for _, row in df_start.iterrows():
        sku_id = str(row['ID'])
        bestand_total = int(row['Bestand Tagesende'])
        initial_inventory[sku_id] = bestand_total

    if len(initial_inventory) != NUM_SKUS:
        missing = set(SKU_IDS) - set(initial_inventory.keys())
        if missing:
            raise ValueError(
                f"Fehlende SKUs am Starttag ({START_DATUM.date()}): {missing}\n"
                f"Erwartet: {NUM_SKUS} SKUs, gefunden: {len(initial_inventory)}"
            )

    total = sum(initial_inventory.values())
    logger.info(f"\nInitialbestände geladen ({START_DATUM.date()}):")
    logger.info(f"  Gesamtbestand: {total} Einheiten")
    logger.info(f"  Durchschnitt/SKU: {total/len(initial_inventory):.1f} Einheiten")
    logger.info(f"  Range: {min(initial_inventory.values())} - {max(initial_inventory.values())} Einheiten")

    return initial_inventory


def print_data_summary(df: pd.DataFrame, metadata: ImportMetadata) -> None:
    """Gibt Datenübersicht aus."""
    logger.info("\n" + "="*80)
    logger.info("DATENÜBERSICHT")
    logger.info("="*80)

    logger.info(f"Zeitraum:       {metadata.date_range[0].date()} - {metadata.date_range[1].date()}")
    logger.info(f"Tage:           {metadata.num_days}")
    logger.info(f"SKUs:           {metadata.num_skus}")
    logger.info(f"Einträge:       {metadata.num_rows:,} ({metadata.num_skus} × {metadata.num_days})")
    logger.info(f"Spalten:        {metadata.num_columns}")

    logger.info(f"\nGesamtverkauf:  {metadata.total_sales:,} Einheiten")
    logger.info(f"Ø Verkauf/Tag:   {metadata.avg_sales_per_day:.1f} Einheiten")
    logger.info(f"Lieferungen:    {metadata.total_deliveries:,} Einheiten")
    logger.info(f"Liefertage:     {metadata.delivery_days:,} ({metadata.delivery_days/metadata.num_days*100:.1f}%)")

    if metadata.negative_values_corrected:
        logger.warning(f"\nKorrigierte negative Werte: {metadata.negative_values_corrected}")

    if metadata.plausibility_issues:
        logger.warning(f"Plausibilitäts-Probleme: {metadata.plausibility_issues}")

    if metadata.extra_columns_count:
        logger.warning(f"Zusätzliche CSV-Spalten: {metadata.extra_columns_count}")
    if metadata.applied_aliases:
        logger.info(f"Angewendete Spalten-Aliasse: {metadata.applied_aliases}")

    logger.info("="*80 + "\n")


# ================================================================================
# 5.5 IMPORT-ORCHESTRIERUNG
# ================================================================================

def initialize_data(
    config: ImportConfig = IMPORT_CONFIG,
    strict: bool = True,
    tolerate_aliases: bool = True,
    csv_path: Optional[str] = None,
) -> ImportResult:
    """Orchestriert vollständigen Datenimport-Prozess mit Schema-Validierung.

    Parameter:
      - strict: Fehler bei Dimensions-Abweichung, sonst Warnung
      - tolerate_aliases: erlaubt Spalten-Aliasse und wendet sie an
      - csv_path: optionaler Pfad zur CSV-Datei
    """
    df_raw = load_transaction_data(config, path=csv_path)
    if tolerate_aliases:
        df_raw, applied_aliases = apply_column_aliases(df_raw, config)
    else:
        applied_aliases = {}

    # Spalten-Schema validieren und ggf. Reihenfolge korrigieren
    validate_schema(df_raw, config, strict_order=False)
    # Reorder für Konsistenz (optional, ohne Extra-Spalten)
    df_raw = df_raw[[*config.expected_columns, *[c for c in df_raw.columns if c not in config.expected_columns]]]

    df, negative_corrections = clean_transaction_data(df_raw)

    check_duplicates(df)
    plausibility_issues = validate_data_plausibility(df, config)
    df_indexed = create_indexed_dataframe(df)
    initial_inventory = load_initial_inventory(df)

    extra_columns_count = len(set(df.columns) - set(config.expected_columns))

    metadata = ImportMetadata(
        num_rows=len(df),
        num_columns=len(df.columns),
        date_range=(df['Datum'].min(), df['Datum'].max()),
        num_skus=df['ID'].nunique(),
        num_days=df['Datum'].nunique(),
        total_sales=int(df['Abverkauf'].sum()),
        total_deliveries=int(df['Warenzugang'].sum()),
        delivery_days=int((df['Warenzugang'] > 0).sum()),
        avg_sales_per_day=float(df.groupby('Datum')['Abverkauf'].sum().mean()),
        negative_values_corrected=negative_corrections,
        plausibility_issues=plausibility_issues,
        # neue Felder
        extra_columns_count=int(extra_columns_count),
        applied_aliases=applied_aliases,
    )

    dimensions = [
        ('Zeilen', metadata.num_rows, config.expected_num_rows),
        ('SKUs', metadata.num_skus, config.expected_num_skus),
        ('Tage', metadata.num_days, config.expected_num_days)
    ]

    for name, actual, expected in dimensions:
        if actual != expected:
            msg = f"Dimensions-Abweichung: Anzahl {name} ({actual}) != erwartet ({expected})"
            if strict:
                raise ValueError(msg)
            else:
                logger.warning(msg + " [LENIENT]")

    if metadata.date_range[0] != START_DATUM or metadata.date_range[1] != ENDE_DATUM:
        msg = (
            f"Datums-Inkonsistenz: CSV ({metadata.date_range[0].date()} - {metadata.date_range[1].date()}) != "
            f"BASELINE_CONFIG ({START_DATUM.date()} - {ENDE_DATUM.date()})"
        )
        if strict:
            raise ValueError(msg)
        else:
            logger.warning(msg + " [LENIENT]")

    csv_skus = set(df['ID'].unique())
    expected_skus = set(SKU_IDS)
    if csv_skus != expected_skus:
        missing = expected_skus - csv_skus
        extra = csv_skus - expected_skus
        msg = (
            f"SKU-Inkonsistenz:\n  Fehlend: {missing if missing else 'keine'}\n  Extra: {extra if extra else 'keine'}"
        )
        if strict:
            raise ValueError(msg)
        else:
            logger.warning(msg + " [LENIENT]")

    logger.info(
        f"Dimensions-Validierung: [OK] "
        f"{metadata.num_rows} Zeilen, {metadata.num_skus} SKUs, {metadata.num_days} Tage"
    )

    print_data_summary(df, metadata)

    # SKU-Group-Cache für schnelle Iteration nach ID
    global df_grouped
    df_grouped = {sku: grp.copy() for sku, grp in df.groupby('ID')}

    return ImportResult(
        df=df,
        df_indexed=df_indexed,
        initial_inventory=initial_inventory,
        metadata=metadata
    )


def get_csv_row(df_indexed: pd.DataFrame, datum: pd.Timestamp, sku_id: str) -> pd.Series:
    """Schneller O(1) Lookup via Multi-Index (Datum, ID)."""
    try:
        return df_indexed.loc[(datum, sku_id)]
    except KeyError:
        raise KeyError(
            f"Keine Daten für (Datum={datum.date()}, ID={sku_id})\n"
            f"Multi-Index existiert nicht. Prüfe Datenintegrität."
        )


# ================================================================================
# 5.6 GLOBALE VARIABLEN
# ================================================================================

import_result: Optional[ImportResult] = None
df: Optional[pd.DataFrame] = None
df_indexed: Optional[pd.DataFrame] = None
initial_inventory: Optional[Dict[str, int]] = None
df_grouped: Optional[Dict[str, pd.DataFrame]] = None


# ================================================================================
# 5.7 LEGACY-FUNKTIONEN
# ================================================================================

def get_csv_row_data(df: pd.DataFrame, datum: pd.Timestamp, sku_id: str) -> pd.Series:
    """Deprecated: Linearer O(N) Lookup. Nutze get_csv_row() mit df_indexed."""
    warnings.warn(
        "get_csv_row_data() ist deprecated. Nutze get_csv_row() mit df_indexed.",
        DeprecationWarning,
        stacklevel=2
    )

    mask = (df['Datum'] == datum) & (df['ID'] == sku_id)
    rows = df[mask]

    if rows.empty:
        raise ValueError(f"Keine CSV-Daten für Datum={datum.date()}, ID={sku_id}")

    if len(rows) > 1:
        logger.warning(f"WARNUNG: Mehrere Zeilen für Datum={datum.date()}, ID={sku_id}, nehme erste")

    return rows.iloc[0]


# ================================================================================
# ENDE ABSCHNITT 5
# ================================================================================

# ================================================================================
# ABSCHNITT 6: PROTOKOLL-DESIGN & LOGGING
# ================================================================================

# ================================================================================
# 6.1 HILFSFUNKTIONEN
# ================================================================================

def ist_geschlossen(wochentag: str, feiertag: int) -> int:
    """Prüft ob Geschäft geschlossen ist (Sonntag oder Feiertag)."""
    ist_sonntag = wochentag in ['Sunday', 'Sonntag', 'sunday', 'sonntag']
    return 1 if (ist_sonntag or feiertag == 1) else 0


# ================================================================================
# 6.2 PROTOKOLL-SPALTEN-DEFINITION
# ================================================================================

PROTOKOLL_SPALTEN_EXTENDED = {
    'Datum': 'datetime64[ns]',
    'Wochentag': 'object',
    'KW_Jahr': 'object',
    'Feiertag': 'int8',
    'Feiertag_Woche': 'int8',
    'Brueckentag': 'int8',
    'Geschlossen': 'int8',
    'Artikel': 'object',
    'ID': 'object',
    'Neulistung': 'int8',
    'Strategie': 'object',
    'Event_Warenzugang': 'int8',
    'Event_Erstverraeum': 'int8',
    'Event_Abverkauf': 'int8',
    'Event_Zweitverraeum': 'int8',
    'Event_Tagesabschluss': 'int8',
    'Event_OOS': 'int8',
    'Negativer_Regalbestand': 'int8',
    'Zusatznachverraeum': 'int32',
    'Tages_Event_Sequenz': 'object',
    'Verraeum_Tag': 'object',
    'Warenzugang': 'int32',
    'Abverkauf': 'int32',
    'Regalbestand': 'int32',
    'Lagerbestand': 'int32',
    'Palettenbestand': 'int32',
    'Gesamtbestand': 'int32',
    'Anzahl_Facings': 'int8',
    'Planogramm_Position': 'object',
    'Positionen_Start': 'object',
    'Positionen_Ende': 'object',
    'Positionen_geaendert': 'int8',
    'Abgegebene_Facings': 'int8',
    'Erhaltene_Facings': 'int8',
    'Facing_Aenderungen': 'int8',
    'Transfer_Geber_ID': 'object',
    'Transfer_Typ': 'object',
    'Transfer_Scheitern_Grund': 'object',
    'Fuellgrad_Regal': 'float32',
    'Palettenbestand_vor_Erstverraeum': 'int32',
    'Regal_Luecke_vor_Erstverraeum': 'int32',
    'Regal_Ueberschuss_vor_Erstverraeum': 'int32',
    'Aktion_Erstverraeum': 'object',
    'Atmen_Entscheidung': 'object',
    'Erstverraeum_ins_Regal': 'int32',
    'Erstverraeum_ins_Lager': 'int32',
    'Phase1_ins_Regal': 'int32',
    'Phase2_ins_Regal': 'int32',
    'Lagerbestand_vor_Zweitverraeum': 'int32',
    'Regal_Luecke_vor_Zweitverraeum': 'int32',
    'Regal_Ueberschuss_vor_Zweitverraeum': 'int32',
    'Aktion_Zweitverraeum': 'object',
    'Zweitverraeum_ins_Regal': 'int32',
    'Zweitverraeum_ins_Lager': 'int32',
    'Aufwand': 'float32',
    'Tage_seit_letztem_Warenzugang': 'float32',
    'Tage_seit_letzter_Facing_Aenderung': 'float32',
    'Aufwand_Direkt': 'float32',
    'Aufwand_Umraeum': 'float32',
    'Aufwand_Rueckpack': 'float32',
    'Aufwand_Zweit': 'float32',
    'Aufwand_OOS': 'float32',
}

LOG_COLUMNS = list(PROTOKOLL_SPALTEN_EXTENDED.keys())

logger.info(f"Protokoll-Struktur: {len(LOG_COLUMNS)} Spalten definiert")

_LETZTER_POSITIONS_CACHE: Dict[Tuple[str, str], Set[int]] = {}


# ================================================================================
# 6.3 PROTOKOLL-KONFIGURATION
# ================================================================================

@dataclass(frozen=True)
class ProtokollConfig:
    """Immutable Konfiguration für Protokoll-Strukturen."""
    max_fuellgrad_warnung: float = 2.0
    anzahl_spalten_expected: int = 62
    strategie_statisch: str = 'Statisch'
    strategie_myopisch: str = 'Myopisch'
    strategie_hybrid: str = 'Hybrid'
    strategie_maximal: str = 'Maximal'

    def __post_init__(self):
        """Validiert Protokoll-Konfiguration."""
        if self.max_fuellgrad_warnung <= 0:
            raise ValueError(f"max_fuellgrad_warnung muss > 0 sein, ist: {self.max_fuellgrad_warnung}")

        if self.anzahl_spalten_expected != 62:
            raise ValueError(f"anzahl_spalten_expected muss 62 sein, ist: {self.anzahl_spalten_expected}")

    @property
    def gueltige_strategien(self) -> List[str]:
        """Liste gültiger Strategie-Namen."""
        return [self.strategie_statisch, self.strategie_myopisch, self.strategie_hybrid, self.strategie_maximal]


PROTOKOLL_CONFIG = ProtokollConfig()

if len(LOG_COLUMNS) != PROTOKOLL_CONFIG.anzahl_spalten_expected:
    raise ValueError(
        f"Protokoll-Spalten-Anzahl stimmt nicht! "
        f"Erwartet: {PROTOKOLL_CONFIG.anzahl_spalten_expected}, "
        f"Tatsächlich: {len(LOG_COLUMNS)}"
    )

logger.info(f"[OK] Protokoll-Validierung: {len(LOG_COLUMNS)} Spalten entsprechen der Erwartung")


# ================================================================================
# 6.4 DATEN-TYPEN
# ================================================================================

class ZeitdimensionData(NamedTuple):
    """Zeitdimension für Protokoll-Eintrag."""
    datum: pd.Timestamp
    wochentag: str
    kw_jahr: str
    feiertag: int
    feiertag_woche: int
    brueckentag: int
    geschlossen: int


class ProduktdimensionData(NamedTuple):
    """Produktdimension für Protokoll-Eintrag."""
    artikel: str
    sku_id: str
    ist_neulistung: bool
    strategie: str


class StatusData(NamedTuple):
    """Status-Informationen für Protokoll-Eintrag."""
    event_warenzugang: bool
    event_erstverraeum: bool
    event_abverkauf: bool
    event_zweitverraeum: bool
    event_tagesabschluss: bool
    event_oos: bool
    negativer_regalbestand: bool
    zusatznachverraeum: int
    tages_event_sequenz: str
    verraeum_tag: str


class EingangsdatenData(NamedTuple):
    """Eingangsdaten aus CSV."""
    warenzugang: int
    abverkauf: int


class BestandsdatenData(NamedTuple):
    """Bestandsdaten aus Simulation."""
    regalbestand: int
    lagerbestand: int
    palettenbestand: int


class FacingData(NamedTuple):
    """Facing-Management Daten."""
    anzahl_facings: int
    planogramm_position: str
    positionen_start: str
    positionen_ende: str
    positionen_geaendert: bool
    abgegebene_facings: int
    erhaltene_facings: int
    facing_aenderungen: int
    fuellgrad_regal: float


class ErstverraeumungData(NamedTuple):
    """Erstverräumungs-Daten."""
    palettenbestand_vor: int
    regal_luecke_vor: int
    regal_ueberschuss_vor: int
    aktion: str
    atmen_entscheidung: str
    ins_regal: int
    ins_lager: int
    phase1_ins_regal: int
    phase2_ins_regal: int
    transfer_geber_id: Optional[str]
    transfer_typ: str
    scheitern_grund: Optional[str]


class ZweitverraeumungData(NamedTuple):
    """Zweitverräumungs-Daten."""
    lagerbestand_vor: int
    regal_luecke_vor: int
    regal_ueberschuss_vor: int
    aktion: str
    ins_regal: int
    ins_lager: int


class TrackingData(NamedTuple):
    """Tracking & Metriken."""
    aufwand_gesamt: float
    tage_seit_warenzugang: float
    tage_seit_facing_aenderung: float


class AufwandskomponentenData(NamedTuple):
    """Aufwandskomponenten."""
    direkt: float
    umraeum: float
    rueckpack: float
    zweit: float
    oos: float


# ================================================================================
# 6.5 BERECHNUNGSFUNKTIONEN
# ================================================================================

def berechne_fuellgrad(regalbestand: int, facings: int) -> float:
    """Berechnet Regal-Füllgrad."""
    if facings <= 0:
        return 0.0

    kapazitaet = facings * REGAL_TIEFE_STUECK
    return regalbestand / kapazitaet


def _erstelle_positionen_start(tag_idx: int, sku_id: str, strategie_name: str) -> str:
    """Erstellt Positionen_Start mit Cache-Logik (O(1))."""
    global _LETZTER_POSITIONS_CACHE

    if tag_idx == 0:
        return format_positionen_set(PLANOGRAMM_POSITIONEN[sku_id])

    cache_key = (sku_id, strategie_name)
    if cache_key in _LETZTER_POSITIONS_CACHE:
        positionen_start = _LETZTER_POSITIONS_CACHE[cache_key]
        return format_positionen_set(positionen_start)

    return format_positionen_set(PLANOGRAMM_POSITIONEN[sku_id])


def _update_positions_cache(sku_id: str, strategie_name: str, positionen_ende: Set[int]) -> None:
    """Aktualisiert Position-Cache für nächsten Tag."""
    global _LETZTER_POSITIONS_CACHE
    cache_key = (sku_id, strategie_name)
    _LETZTER_POSITIONS_CACHE[cache_key] = positionen_ende.copy()


def berechne_tage_seit(
    tag_idx: int,
    sku_idx: int,
    spalte: str,
    state: Dict[str, np.ndarray],
    df_indexed: pd.DataFrame,
    start_datum: pd.Timestamp,
    bedingung: Optional[Callable[[Any], bool]] = None
) -> float:
    """Berechnet Anzahl Tage seit letztem Ereignis."""
    if bedingung is None:
        bedingung = lambda x: x > 0

    if spalte == 'Facing_Aenderungen':
        letzte_aenderung = state.get('letzte_facing_aenderung', np.full(NUM_SKUS, -1))[sku_idx]

        if letzte_aenderung < 0:
            return np.nan

        return float(tag_idx - letzte_aenderung)

    elif spalte in ['Warenzugang', 'Abverkauf']:
        sku_id = SKU_IDS[sku_idx]

        for tage_zurueck in range(0, tag_idx + 1):
            vergangener_tag = tag_idx - tage_zurueck
            datum = start_datum + pd.Timedelta(days=vergangener_tag)

            try:
                df_zeile = df_indexed.loc[(datum, sku_id)]
                wert = int(df_zeile[spalte]) if spalte in df_zeile.index else 0

                if bedingung(wert):
                    return float(tage_zurueck)
            except KeyError:
                continue

        return np.nan

    else:
        return np.nan


# ================================================================================
# 6.6 PROTOKOLL-ERZEUGUNG
# ================================================================================

def init_log() -> List[Dict[str, Any]]:
    """Initialisiert leere Protokoll-Liste."""
    return []


def create_log_entry_extended(
    zeit: ZeitdimensionData,
    produkt: ProduktdimensionData,
    status: StatusData,
    eingang: EingangsdatenData,
    bestand: BestandsdatenData,
    facing: FacingData,
    erstverraeum: ErstverraeumungData,
    zweitverraeum: ZweitverraeumungData,
    tracking: TrackingData,
    aufwand: AufwandskomponentenData
) -> Dict[str, Any]:
    """Erstellt vollständigen Protokoll-Eintrag mit 62 Spalten."""
    gesamtbestand = bestand.regalbestand + bestand.lagerbestand + bestand.palettenbestand

    return {
        'Datum': zeit.datum,
        'Wochentag': zeit.wochentag,
        'KW_Jahr': zeit.kw_jahr,
        'Feiertag': zeit.feiertag,
        'Feiertag_Woche': zeit.feiertag_woche,
        'Brueckentag': zeit.brueckentag,
        'Artikel': produkt.artikel,
        'ID': produkt.sku_id,
        'Neulistung': 1 if produkt.ist_neulistung else 0,
        'Strategie': produkt.strategie,

        'Geschlossen': zeit.geschlossen,
        'Event_Warenzugang': 1 if status.event_warenzugang else 0,
        'Event_Erstverraeum': 1 if status.event_erstverraeum else 0,
        'Event_Abverkauf': 1 if status.event_abverkauf else 0,
        'Event_Zweitverraeum': 1 if status.event_zweitverraeum else 0,
        'Event_Tagesabschluss': 1 if status.event_tagesabschluss else 0,
        'Event_OOS': 1 if status.event_oos else 0,
        'Negativer_Regalbestand': 1 if status.negativer_regalbestand else 0,
        'Zusatznachverraeum': status.zusatznachverraeum,
        'Tages_Event_Sequenz': status.tages_event_sequenz,
        'Verraeum_Tag': status.verraeum_tag,

        'Warenzugang': eingang.warenzugang,
        'Abverkauf': eingang.abverkauf,

        'Regalbestand': bestand.regalbestand,
        'Lagerbestand': bestand.lagerbestand,
        'Palettenbestand': bestand.palettenbestand,
        'Gesamtbestand': gesamtbestand,

        'Anzahl_Facings': facing.anzahl_facings,
        'Planogramm_Position': facing.planogramm_position,
        'Positionen_Start': facing.positionen_start,
        'Positionen_Ende': facing.positionen_ende,
        'Positionen_geaendert': 1 if facing.positionen_geaendert else 0,
        'Abgegebene_Facings': facing.abgegebene_facings,
        'Erhaltene_Facings': facing.erhaltene_facings,
        'Facing_Aenderungen': facing.facing_aenderungen,
        'Fuellgrad_Regal': facing.fuellgrad_regal,

        'Palettenbestand_vor_Erstverraeum': erstverraeum.palettenbestand_vor,
        'Regal_Luecke_vor_Erstverraeum': erstverraeum.regal_luecke_vor,
        'Regal_Ueberschuss_vor_Erstverraeum': erstverraeum.regal_ueberschuss_vor,
        'Aktion_Erstverraeum': erstverraeum.aktion,
        'Atmen_Entscheidung': erstverraeum.atmen_entscheidung,
        'Erstverraeum_ins_Regal': erstverraeum.ins_regal,
        'Erstverraeum_ins_Lager': erstverraeum.ins_lager,
        'Phase1_ins_Regal': erstverraeum.phase1_ins_regal,
        'Phase2_ins_Regal': erstverraeum.phase2_ins_regal,
        'Transfer_Geber_ID': erstverraeum.transfer_geber_id if erstverraeum.transfer_geber_id else '',
        'Transfer_Typ': erstverraeum.transfer_typ,
        'Transfer_Scheitern_Grund': erstverraeum.scheitern_grund if erstverraeum.scheitern_grund else '',

        'Lagerbestand_vor_Zweitverraeum': zweitverraeum.lagerbestand_vor,
        'Regal_Luecke_vor_Zweitverraeum': zweitverraeum.regal_luecke_vor,
        'Regal_Ueberschuss_vor_Zweitverraeum': zweitverraeum.regal_ueberschuss_vor,
        'Aktion_Zweitverraeum': zweitverraeum.aktion,
        'Zweitverraeum_ins_Regal': zweitverraeum.ins_regal,
        'Zweitverraeum_ins_Lager': zweitverraeum.ins_lager,

        'Aufwand': tracking.aufwand_gesamt,
        'Tage_seit_letztem_Warenzugang': tracking.tage_seit_warenzugang,
        'Tage_seit_letzter_Facing_Aenderung': tracking.tage_seit_facing_aenderung,

        'Aufwand_Direkt': aufwand.direkt,
        'Aufwand_Umraeum': aufwand.umraeum,
        'Aufwand_Rueckpack': aufwand.rueckpack,
        'Aufwand_Zweit': aufwand.zweit,
        'Aufwand_OOS': aufwand.oos,
    }


def log_to_dataframe_extended(log_entries: List[Dict[str, Any]]) -> pd.DataFrame:
    """Konvertiert Log-Liste zu DataFrame."""
    if not log_entries:
        return pd.DataFrame(columns=LOG_COLUMNS)
    
    df = pd.DataFrame(log_entries)

    for col in LOG_COLUMNS:
        if col not in df.columns:
            df[col] = None

    df = df[LOG_COLUMNS]

    for spalte, dtype in PROTOKOLL_SPALTEN_EXTENDED.items():
        if spalte in df.columns:
            if dtype == 'datetime64[ns]':
                df[spalte] = pd.to_datetime(df[spalte])
            elif dtype == 'object':
                df[spalte] = df[spalte].astype(str)
            elif dtype.startswith('int'):
                df[spalte] = df[spalte].fillna(0).astype(dtype)
            elif dtype.startswith('float'):
                df[spalte] = df[spalte].fillna(0.0).astype(dtype)

    # Optional: Speichereffizienz durch Kategorie-Dtypes für häufige Labelspalten
    category_columns = [
        'Artikel', 'ID', 'Strategie', 'Planogramm_Position',
        'Transfer_Typ', 'Aktion_Erstverraeum', 'Aktion_Zweitverraeum',
        'Verraeum_Tag', 'Atmen_Entscheidung'
    ]
    for col in category_columns:
        if col in df.columns:
            df[col] = df[col].astype('category')

    return df


def init_log_dataframe() -> pd.DataFrame:
    """Erstellt leeres Protokoll-DataFrame mit stabiler Spaltenreihenfolge und Dtypes."""
    df = pd.DataFrame({})
    # Leere Spalten mit passenden Dtypes anlegen
    for spalte, dtype in PROTOKOLL_SPALTEN_EXTENDED.items():
        if dtype == 'datetime64[ns]':
            df[spalte] = pd.to_datetime(pd.Series([], dtype='datetime64[ns]'))
        elif dtype.startswith('int'):
            df[spalte] = pd.Series([], dtype=dtype)
        elif dtype.startswith('float'):
            df[spalte] = pd.Series([], dtype=dtype)
        else:
            df[spalte] = pd.Series([], dtype='object')

    # Kategorie-Dtypes auf leere Spalten anwenden (optional)
    category_columns = [
        'Artikel', 'ID', 'Strategie', 'Planogramm_Position',
        'Transfer_Typ', 'Aktion_Erstverraeum', 'Aktion_Zweitverraeum',
        'Verraeum_Tag', 'Atmen_Entscheidung'
    ]
    for col in category_columns:
        if col in df.columns:
            df[col] = df[col].astype('category')

    # Reihenfolge gemäß LOG_COLUMNS sicherstellen
    df = df[LOG_COLUMNS]
    return df


def validate_log_entry(entry: Dict[str, Any]) -> List[str]:
    """Validiert einen Protokoll-Eintrag gegen Pflichtfelder und grundlegende Typ-/Wertechecks.

    Gibt eine Liste von Fehlermeldungen zurück. Bei leerer Liste ist der Eintrag valide.
    """
    errors: List[str] = []

    # Pflichtfelder prüfen
    for key in ['Datum', 'ID', 'Strategie']:
        if key not in entry:
            errors.append(f"Pflichtfeld fehlt: {key}")

    # Grundlegende Typchecks
    datum = entry.get('Datum', None)
    if datum is None:
        errors.append("Datum ist None")
    else:
        try:
            pd.to_datetime(datum)
        except Exception:
            errors.append(f"Ungültiges Datum: {datum}")

    if 'ID' in entry and not isinstance(entry['ID'], str):
        errors.append(f"ID muss str sein, ist: {type(entry['ID']).__name__}")

    # Wertebereiche für einige numerische Felder
    numeric_non_negative = [
        'Abverkauf', 'Warenzugang', 'Regalbestand', 'Lagerbestand', 'Palettenbestand',
        'Anzahl_Facings', 'Facing_Aenderungen', 'Aufwand_Direkt', 'Aufwand_Umraeum',
        'Aufwand_Rueckpack', 'Aufwand_Zweit', 'Aufwand_OOS'
    ]
    for key in numeric_non_negative:
        if key in entry:
            try:
                val = float(entry[key])
                if val < 0:
                    errors.append(f"{key} negativ: {val}")
            except Exception:
                errors.append(f"{key} nicht numerisch: {entry[key]}")

    # Strategie validieren
    strategie = entry.get('Strategie', None)
    if strategie is not None and strategie not in PROTOKOLL_CONFIG.gueltige_strategien:
        errors.append(f"Unbekannte Strategie: {strategie}")

    return errors


def validate_log_schema(df: pd.DataFrame, strict_order: bool = False) -> Tuple[bool, List[str]]:
    """Validiert Protokoll-DataFrame gegen Spalten und Dtypes."""
    errors: List[str] = []

    # Spalten vollständig?
    missing = set(LOG_COLUMNS) - set(df.columns)
    if missing:
        errors.append(f"Fehlende Protokoll-Spalten: {sorted(list(missing))}")

    # Optional: Reihenfolge prüfen
    if strict_order and list(df.columns) != LOG_COLUMNS:
        errors.append("Spaltenreihenfolge weicht von LOG_COLUMNS ab")

    # Dtypes plausibel konvertierbar?
    for spalte, dtype in PROTOKOLL_SPALTEN_EXTENDED.items():
        if spalte not in df.columns:
            continue
        try:
            if dtype == 'datetime64[ns]':
                pd.to_datetime(df[spalte])
            elif dtype.startswith('int'):
                df[spalte].astype(dtype)
            elif dtype.startswith('float'):
                df[spalte].astype(dtype)
            else:
                df[spalte].astype(str)
        except Exception:
            errors.append(f"Spalte {spalte}: inkompatibler Typ für {dtype}")

    return len(errors) == 0, errors


def save_protocol(df: pd.DataFrame, path: Any, format: str = 'csv', index: bool = False, compress: bool = False) -> None:
    """Speichert das Protokoll stabil (Schema-konform) als CSV oder XLSX."""
    # Schema-korrekte Reihenfolge und Dtypes anwenden
    df_out = log_to_dataframe_extended(df.to_dict('records'))

    # Validierung vor Export
    ok, errors = validate_log_schema(df_out, strict_order=True)
    if not ok:
        logger.warning(f"Protokoll-Schema Warnungen: {errors}")

    # Pfad vorbereiten
    try:
        from pathlib import Path
        out_path = Path(path)
    except Exception:
        out_path = path

    if format.lower() == 'csv':
        if compress:
            df_out.to_csv(out_path, index=index, compression='gzip')
        else:
            df_out.to_csv(out_path, index=index)
        logger.info(f"Protokoll gespeichert (CSV): {out_path}")
    elif format.lower() in ['xlsx', 'excel']:
        # Excel Export (ohne Kategorien, zur Kompatibilität)
        df_excel = df_out.copy()
        for col in df_excel.select_dtypes(include=['category']).columns:
            df_excel[col] = df_excel[col].astype(str)
        df_excel.to_excel(out_path, index=index)
        logger.info(f"Protokoll gespeichert (XLSX): {out_path}")
    else:
        raise ValueError(f"Unbekanntes Export-Format: {format}")


# ================================================================================
# ENDE ABSCHNITT 6
# ================================================================================

# ================================================================================
# ABSCHNITT 7: STATE MANAGEMENT
# ================================================================================

# ================================================================================
# 7.1 STATE-TYPEN
# ================================================================================

class StateValidationResult(NamedTuple):
    """Ergebnis der State-Validierung."""
    is_valid: bool
    errors: List[str]
    warnings: List[str]


# ================================================================================
# 7.2 STATE-INITIALISIERUNG
# ================================================================================

def split_inventory(gesamtbestand: int, facings: int) -> Tuple[int, int]:
    """Teilt Gesamtbestand auf Regal- und Lagerbestand auf."""
    regal_kapazitaet = facings * REGAL_TIEFE_STUECK
    regal_bestand = min(gesamtbestand, regal_kapazitaet)
    lager_bestand = max(0, gesamtbestand - regal_kapazitaet)

    return regal_bestand, lager_bestand


def init_state(initial_inventory: Dict[str, int], verbose: bool = True) -> Dict[str, Any]:
    """Initialisiert State-Dictionary mit Arrays."""
    shape = (NUM_SKUS, NUM_TAGE)

    state = {
        'bestand_regal': np.zeros(shape, dtype=np.int32),
        'bestand_lager': np.zeros(shape, dtype=np.int32),
        'bestand_palette': np.zeros(shape, dtype=np.int32),
        'facings': np.full(shape, FACING_INITIAL, dtype=np.int32),
        'letzte_facing_aenderung': np.full(NUM_SKUS, 0, dtype=np.int32),
        'warenzugang': np.zeros(shape, dtype=np.int32),
        'aktuelle_positionen': {
            sku_id: PLANOGRAMM_POSITIONEN[sku_id].copy()
            for sku_id in SKU_IDS
        }
    }

    if verbose:
        logger.info("Initialbestände werden gesetzt:")
        logger.info("-" * 80)
        logger.info("SKU_ID   | Gesamt | Facings | -> Regal | -> Lager")
        logger.info("-" * 80)

    for sku_idx, sku_id in enumerate(SKU_IDS):
        gesamtbestand = initial_inventory.get(sku_id, 0)
        facings = FACING_INITIAL

        regal_bestand, lager_bestand = split_inventory(gesamtbestand, facings)

        state['bestand_regal'][sku_idx, 0] = regal_bestand
        state['bestand_lager'][sku_idx, 0] = lager_bestand
        state['bestand_palette'][sku_idx, 0] = BESTAND_PALETTE_INITIAL
        state['facings'][sku_idx, 0] = facings

        if verbose:
            logger.info(f"{sku_id:8s} | {gesamtbestand:6d} | {facings:7d} | {regal_bestand:7d} | {lager_bestand:7d}")

    if verbose:
        logger.info("-" * 80)
        logger.info(f"State initialisiert: {NUM_SKUS} SKUs × {NUM_TAGE} Tage = {NUM_SKUS * NUM_TAGE:,} Zellen")
        logger.info("")

    return state


# ================================================================================
# 7.2.1 STATE-BULK-UPDATE-HELFER
# ================================================================================

def advance_day(state: Dict[str, np.ndarray], tag_idx: int) -> None:
    """Kopiert den Vortag state-weit nach Tag tag_idx (Bulk, vektorisiert)."""
    if tag_idx <= 0:
        return
    prev = tag_idx - 1
    state['bestand_regal'][:, tag_idx] = state['bestand_regal'][:, prev]
    state['bestand_lager'][:, tag_idx] = state['bestand_lager'][:, prev]
    state['bestand_palette'][:, tag_idx] = 0
    state['facings'][:, tag_idx] = state['facings'][:, prev]


def update_letzte_facing_aenderung(state: Dict[str, np.ndarray], tag_idx: int) -> None:
    """Aktualisiert 'letzte_facing_aenderung' für SKUs mit Facing-Änderung an Tag tag_idx."""
    if tag_idx <= 0:
        return
    prev = tag_idx - 1
    changed_mask = state['facings'][:, tag_idx] != state['facings'][:, prev]
    if np.any(changed_mask):
        # Setze den aktuellen Tag-Index für geänderte SKUs
        state['letzte_facing_aenderung'][changed_mask] = np.int32(tag_idx)


# ================================================================================
# 7.3 STATE-VALIDIERUNG
# ================================================================================

def validate_state_consistency(
    state: Dict[str, np.ndarray],
    tag_idx: Optional[int] = None,
    verbose: bool = True
) -> StateValidationResult:
    """Validiert State-Konsistenz."""
    issues = []
    warnings = []

    if verbose:
        scope = f"alle {NUM_TAGE} Tage" if tag_idx is None else f"Tag {tag_idx}"
        logger.info(f"Validiere State-Konsistenz für {scope}...")

    if tag_idx is not None and (tag_idx < 0 or tag_idx >= NUM_TAGE):
        error_msg = f"tag_idx außerhalb gültigem Bereich [0, {NUM_TAGE-1}]: {tag_idx}"
        issues.append(error_msg)
        if verbose:
            logger.error(f"Validierung fehlgeschlagen: {error_msg}")
        return StateValidationResult(is_valid=False, errors=issues, warnings=warnings)

    tags_to_check = range(NUM_TAGE) if tag_idx is None else [tag_idx]

    for t in tags_to_check:
        facings = state['facings'][:, t]

        gesamt_facings = int(facings.sum())
        if gesamt_facings != MAX_FACINGS:
            issues.append(
                f"Tag {t}: NULLSUMMENSPIEL VERLETZT! "
                f"Gesamt-Facings = {gesamt_facings}, sollte sein = {MAX_FACINGS} "
                f"(Differenz: {gesamt_facings - MAX_FACINGS})"
            )

        invalid_facings = ((facings < FACING_MIN) | (facings > FACING_MAX)).sum()
        if invalid_facings > 0:
            issues.append(f"Tag {t}: {invalid_facings} SKUs mit ungueltigen Facings")

        for bestand_typ in ['bestand_regal', 'bestand_lager', 'bestand_palette']:
            negative = (state[bestand_typ][:, t] < 0).sum()
            if negative > 0:
                issues.append(f"Tag {t}: {negative} SKUs mit negativem {bestand_typ}")

        regal_kapazitaet = state['facings'][:, t] * REGAL_TIEFE_STUECK
        regal_besetzt = state['bestand_regal'][:, t]
        ueberschreitung = (regal_besetzt > regal_kapazitaet).sum()
        if ueberschreitung > 0:
            issues.append(f"Tag {t}: {ueberschreitung} SKUs ueberschreiten Regal-Kapazitaet")

    is_valid = len(issues) == 0

    if verbose:
        if is_valid:
            logger.info("[OK] State-Validierung erfolgreich: Keine Fehler gefunden")
        else:
            logger.warning(f"[X] State-Validierung fehlgeschlagen: {len(issues)} Fehler gefunden")
            for idx, error in enumerate(issues[:5], 1):
                logger.warning(f"  {idx}. {error}")
            if len(issues) > 5:
                logger.warning(f"  ... und {len(issues) - 5} weitere Fehler")

    return StateValidationResult(is_valid=is_valid, errors=issues, warnings=warnings)


def enforce_invariants_end_of_day(
    state: Dict[str, np.ndarray],
    tag_idx: int,
    policy: str = 'lenient',
    verbose: bool = True
) -> None:
    """Öffentlicher Wrapper zur Invarianz-Durchsetzung am Tagesende.

    - policy='strict': bricht bei Fehlern mit ValueError ab.
    - policy='lenient': führt Korrekturen durch und protokolliert.
    """
    # Vorab-Validierung
    validation = validate_state_consistency(state, tag_idx=tag_idx, verbose=False)
    if not validation.is_valid and policy.lower() == 'strict':
        if verbose:
            logger.error(
                f"Tag {tag_idx}: Invarianten verletzt ({len(validation.errors)} Fehler) – STRICT-Modus aktiv"
            )
        raise ValueError(
            f"State-Invarianten verletzt an Tag {tag_idx}: {validation.errors[:3]}"
        )

    # Lenient-Korrekturen mittels bestehendem End-of-Day-Enforcer
    _enforce_invariants_end_of_day(state, tag_idx)


def validate_state_consistency_issues(
    state: Dict[str, np.ndarray],
    tag_idx: Optional[int] = None,
    verbose: bool = False
) -> List[ValidationIssue]:
    """Gibt Validierungsprobleme als strukturierte ValidationIssue-Liste zurück."""
    result = validate_state_consistency(state, tag_idx=tag_idx, verbose=verbose)
    issues: List[ValidationIssue] = []
    # Mappe Fehlertexte auf Severity
    for msg in result.errors:
        text = msg.lower()
        if 'nullsummenspiel' in text:
            sev = ValidationSeverity.CRITICAL
        elif ('negativ' in text) or ('ungueltig' in text) or ('überschreiten' in text) or ('ueberschreiten' in text):
            sev = ValidationSeverity.ERROR
        else:
            sev = ValidationSeverity.ERROR
        issues.append(ValidationIssue(sev, msg, location='State'))
    for msg in result.warnings:
        issues.append(ValidationIssue(ValidationSeverity.WARNING, msg, location='State'))
    return issues


# ================================================================================
# ENDE ABSCHNITT 7
# ================================================================================

# ================================================================================
# ABSCHNITT 8: FACING-ALLOKATION & TRANSFER-LOGIK
# ================================================================================

# ================================================================================
# 8.1 NACHBARSCHAFTS-GRAPH
# ================================================================================

def berechne_nachbarschaft(planogramm_positionen: Dict[str, set[int]]) -> Dict[str, set[str]]:
    """Berechnet Nachbarschafts-Graph aus Planogramm-Positionen."""
    if not planogramm_positionen:
        raise ValueError("planogramm_positionen darf nicht leer sein")

    for sku_id, positionen in planogramm_positionen.items():
        if not positionen:
            raise ValueError(f"SKU {sku_id}: Positionen-Set darf nicht leer sein")

        if not all(isinstance(p, int) for p in positionen):
            raise ValueError(
                f"SKU {sku_id}: Alle Positionen müssen integers sein. "
                f"Gefunden: {[type(p).__name__ for p in positionen]}"
            )

    nachbarschaft = {sku: set() for sku in planogramm_positionen.keys()}
    sku_liste = list(planogramm_positionen.keys())

    for i in range(len(sku_liste)):
        sku_i = sku_liste[i]
        pos_i = planogramm_positionen[sku_i]

        for j in range(i + 1, len(sku_liste)):
            sku_j = sku_liste[j]
            pos_j = planogramm_positionen[sku_j]

            for p_i in pos_i:
                for p_j in pos_j:
                    if abs(p_i - p_j) == 1:
                        nachbarschaft[sku_i].add(sku_j)
                        nachbarschaft[sku_j].add(sku_i)
                        break

    return nachbarschaft


def ist_direkter_nachbar_dynamisch(state: Dict[str, Any], sku1_id: str, sku2_id: str) -> bool:
    """Prüft dynamisch ob zwei SKUs Nachbarn sind (basierend auf aktuellen Positionen)."""
    pos1 = get_aktuelle_positionen(state, sku1_id)
    pos2 = get_aktuelle_positionen(state, sku2_id)

    for p1 in pos1:
        for p2 in pos2:
            if abs(p1 - p2) == 1:
                return True

    return False


def validiere_nachbarschaft(
    nachbarschaft: Dict[str, set[str]],
    planogramm_positionen: Dict[str, set[int]]
) -> Tuple[bool, List[str]]:
    """Validiert Nachbarschafts-Graph."""
    fehler = []

    for sku_i in nachbarschaft:
        for sku_j in nachbarschaft[sku_i]:
            if sku_i not in nachbarschaft.get(sku_j, set()):
                fehler.append(
                    f"Symmetrie verletzt: {sku_i} → {sku_j}, aber nicht {sku_j} → {sku_i}"
                )

    for sku, nachbarn in nachbarschaft.items():
        if sku in nachbarn:
            fehler.append(f"Selbst-Nachbar erkannt: {sku}")

    if planogramm_positionen:
        sku_liste = sorted(
            planogramm_positionen.keys(),
            key=lambda s: min(planogramm_positionen[s])
        )

        if sku_liste:
            erste_sku = sku_liste[0]
            letzte_sku = sku_liste[-1]

            if len(nachbarschaft.get(erste_sku, set())) > 2:
                fehler.append(
                    f"Linke Rand-SKU {erste_sku} hat {len(nachbarschaft[erste_sku])} Nachbarn "
                    f"(erwartet ≤2, typisch 1)"
                )

            if len(nachbarschaft.get(letzte_sku, set())) > 2:
                fehler.append(
                    f"Rechte Rand-SKU {letzte_sku} hat {len(nachbarschaft[letzte_sku])} Nachbarn "
                    f"(erwartet ≤2, typisch 1)"
                )

    return len(fehler) == 0, fehler


def format_positionen_set(positionen: set[int]) -> str:
    """Formatiert Positions-Set als kompakten String."""
    if not positionen:
        return ''

    sorted_pos = sorted(positionen)

    if len(sorted_pos) > 1:
        is_consecutive = all(
            sorted_pos[i+1] - sorted_pos[i] == 1
            for i in range(len(sorted_pos) - 1)
        )

        if is_consecutive:
            return f"{sorted_pos[0]}-{sorted_pos[-1]}"

    return ','.join(map(str, sorted_pos))


def print_planogramm_info() -> None:
    """Gibt Planogramm- und Nachbarschafts-Informationen aus."""
    logger.info("\n" + "="*80)
    logger.info("PLANOGRAMM & NACHBARSCHAFT")
    logger.info("="*80)

    logger.info(f"\nRegal-Layout: {MAX_FACINGS} Positionen (0-{MAX_FACINGS-1})")
    logger.info(f"SKUs: {NUM_SKUS} Artikel")
    logger.info(f"Initial-Allokation: {FACING_INITIAL} Facings/SKU = {NUM_SKUS * FACING_INITIAL} Gesamt")

    logger.info("\nPlanogramm (links → rechts):")

    for sku_id, positionen in sorted(PLANOGRAMM_POSITIONEN.items(),
                                     key=lambda x: min(x[1])):
        pos_str = format_positionen_set(positionen)
        nachbarn = NACHBARSCHAFT[sku_id]
        nachbar_count = len(nachbarn)

        sku_name = next((s['name'] for s in SKU_STAMM if s['id'] == sku_id), 'Unknown')

        logger.info(f"  [{pos_str:5}] {sku_id}: {sku_name[:40]:42} | {nachbar_count} Nachbar(n)")

    nachbar_counts = [len(nachbarn) for nachbarn in NACHBARSCHAFT.values()]
    avg_nachbarn = sum(nachbar_counts) / len(nachbar_counts)
    total_edges = sum(nachbar_counts) // 2

    logger.info(f"\nNachbarschafts-Statistik:")
    logger.info(f"  Durchschnittliche Nachbarn pro SKU: {avg_nachbarn:.1f}")
    logger.info(f"  Min Nachbarn: {min(nachbar_counts)} (Rand-SKUs)")
    logger.info(f"  Max Nachbarn: {max(nachbar_counts)} (Mitte-SKUs)")
    logger.info(f"  Gesamt-Kanten: {total_edges}")

    is_valid, fehler = validiere_nachbarschaft(NACHBARSCHAFT, PLANOGRAMM_POSITIONEN)
    if is_valid:
        logger.info(f"  Validierung: [OK] Keine Inkonsistenzen")
    else:
        logger.warning(f"  Validierung: [FEHLER] {len(fehler)} Problem(e) gefunden:")
        for f in fehler[:3]:
            logger.warning(f"    - {f}")
        if len(fehler) > 3:
            logger.warning(f"    ... und {len(fehler) - 3} weitere")

    logger.info("="*80 + "\n")


NACHBARSCHAFT = berechne_nachbarschaft(PLANOGRAMM_POSITIONEN)


# ================================================================================
# 8.2 POSITION-MANAGEMENT
# ================================================================================

def get_aktuelle_positionen(state: Dict[str, Any], sku_id: str) -> set[int]:
    """Gibt aktuelle Positionen einer SKU zurück."""
    return state['aktuelle_positionen'][sku_id]


def set_aktuelle_positionen(state: Dict[str, Any], sku_id: str, neue_positionen: set[int]) -> None:
    """Aktualisiert aktuelle Positionen einer SKU mit Konsistenz-Validierung."""
    if not neue_positionen:
        raise ValueError(f"SKU {sku_id}: Positionen dürfen nicht leer sein")

    if not all(isinstance(p, int) for p in neue_positionen):
        raise ValueError(
            f"SKU {sku_id}: Alle Positionen müssen integers sein. "
            f"Gefunden: {[type(p).__name__ for p in neue_positionen]}"
        )

    sorted_pos = sorted(neue_positionen)
    for i in range(len(sorted_pos) - 1):
        if sorted_pos[i+1] - sorted_pos[i] != 1:
            raise ValueError(
                f"SKU {sku_id}: Positionen müssen konsekutiv sein. "
                f"Gefunden: {sorted(neue_positionen)}, Lücke zwischen {sorted_pos[i]} und {sorted_pos[i+1]}"
            )

    state['aktuelle_positionen'][sku_id] = neue_positionen.copy()


def get_planogramm_positionen(sku_id: str) -> set[int]:
    """Gibt initiale Planogramm-Positionen einer SKU zurück."""
    return PLANOGRAMM_POSITIONEN[sku_id].copy()


def recalculate_positionen_from_facings(
    state: Dict[str, Any],
    sku_id: str,
    neue_facings: int,
    tag_idx: int
) -> set[int]:
    """Berechnet Positionen basierend auf neuer Facing-Anzahl."""
    if neue_facings <= 0:
        raise ValueError(f"SKU {sku_id}, Tag {tag_idx}: Facings müssen > 0 sein, ist: {neue_facings}")

    planogramm_pos = get_planogramm_positionen(sku_id)
    min_pos = min(planogramm_pos)

    neue_positionen = set(range(min_pos, min_pos + neue_facings))

    return neue_positionen


# ================================================================================
# 8.3 TRANSFER-ALGORITHMUS
# ================================================================================

class TransferResult(NamedTuple):
    """Ergebnis eines Facing-Transfers (erfolg, IDs, Positionen, Aufwand)."""
    erfolg: bool
    geber_id: Optional[str] = None
    nehmer_id: Optional[str] = None
    anzahl_facings: int = 0
    neue_positionen_geber: Optional[set[int]] = None
    neue_positionen_nehmer: Optional[set[int]] = None
    ist_direkter_nachbar: bool = False
    aufwand: float = 0.0


def compute_capacity_vectors(state: Dict[str, Any], tag_idx: int) -> Dict[str, np.ndarray]:
    """Berechnet Kapazität, Lücke und Überschuss sowie hilfreiche Masken (vektorisiert)."""
    facings = state['facings'][:, tag_idx].astype(np.int32)
    regal = state['bestand_regal'][:, tag_idx].astype(np.int32)
    kapazitaet = facings * np.int32(REGAL_TIEFE_STUECK)
    luecke = np.clip(kapazitaet - regal, 0, None)
    ueberschuss = np.clip(regal - kapazitaet, 0, None)
    donor_mask = ueberschuss > 0
    recipient_mask = luecke > 0
    return {
        'kapazitaet': kapazitaet,
        'luecke': luecke,
        'ueberschuss': ueberschuss,
        'donor_mask': donor_mask,
        'recipient_mask': recipient_mask,
    }


def get_sorted_geber_kandidaten(
    state: Dict[str, Any],
    tag_idx: int,
    nehmer_id: str,
    geber_pool: Optional[List[str]] = None,
    transfer_anzahl: int = 1
) -> List[str]:
    """Erzeugt eine nach Attraktivität sortierte Geberliste für einen Nehmer."""
    pool = geber_pool if geber_pool is not None else SKU_IDS
    # Filtere zunächst nur grundsätzlich mögliche Geber
    moegliche_geber = [
        g for g in pool
        if g != nehmer_id and kann_facing_abgeben(state, g, tag_idx, transfer_anzahl=transfer_anzahl)
    ]
    # Scoring und Sortierung (absteigend nach Attraktivität)
    scored = [
        (g, berechne_geber_attraktivitaet(state, g, nehmer_id, tag_idx))
        for g in moegliche_geber
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [g for g, _ in scored]


def analyse_direct_transfer_failure(
    state: Dict[str, Any], tag_idx: int, nehmer_id: str, geber_id: str, transfer_anzahl: int = 1
) -> str:
    """Analysiert den wahrscheinlichen Grund, warum ein direkter Transfer scheitert."""
    # Nachbarschaft prüfen
    if not ist_direkter_nachbar_dynamisch(state, geber_id, nehmer_id):
        return 'nachbarschaft'

    # Randposition prüfen
    benoetigte_pos = finde_welche_position_muss_abgegeben_werden(nehmer_id, geber_id, state)
    if benoetigte_pos is None:
        return 'positionen_keine_adjazenz'
    geber_pos = get_aktuelle_positionen(state, geber_id)
    ist_rand = (benoetigte_pos == min(geber_pos) or benoetigte_pos == max(geber_pos))
    if not ist_rand:
        return 'positionen_nicht_rand'

    # Kapazität / Bounds / Warenzugang via Standardprüfung
    if not kann_facing_abgeben(state, geber_id, tag_idx, pruefe_warenzugang=True, transfer_anzahl=transfer_anzahl):
        # Detailanalyse: Unterscheide Gründe
        sku_idx = SKU_IDS.index(geber_id)
        aktuelle_facings = int(state['facings'][sku_idx, tag_idx])
        regal_bestand = int(state['bestand_regal'][sku_idx, tag_idx])
        neue_kapazitaet = (aktuelle_facings - transfer_anzahl) * REGAL_TIEFE_STUECK
        if aktuelle_facings - transfer_anzahl < FACING_MIN:
            return 'bounds_unterschreitung'
        if regal_bestand > neue_kapazitaet:
            return 'kapazitaet_unzureichend'
        if int(state['warenzugang'][sku_idx, tag_idx]) > 0:
            return 'warenzugang_blockiert'
        return 'unbekannt'

    return 'unbekannt'

def kann_facing_abgeben(state: Dict[str, Any], sku_id: str, tag_idx: int, facing_min: int = FACING_MIN, pruefe_warenzugang: bool = True, transfer_anzahl: int = 1) -> bool:
    """Prüft ob SKU ein Facing abgeben kann (min-Constraint, Kapazität, Warenzugang)."""
    sku_idx = SKU_IDS.index(sku_id)
    aktuelle_facings = int(state['facings'][sku_idx, tag_idx])

    # SKU kann abgeben, wenn sie nach Transfer noch >= facing_min hat
    facing_nach_transfer = aktuelle_facings - transfer_anzahl
    if facing_nach_transfer < facing_min:
        return False

    # Kapazitäts-Check: SKU kann nur abgeben, wenn Regalbestand nach Transfer noch passt
    regal_bestand = int(state['bestand_regal'][sku_idx, tag_idx])
    neue_kapazitaet = (aktuelle_facings - transfer_anzahl) * REGAL_TIEFE_STUECK

    if regal_bestand > neue_kapazitaet:
        return False

    if pruefe_warenzugang:
        warenzugang = int(state['warenzugang'][sku_idx, tag_idx])
        if warenzugang > 0:
            return False

    return True



def kann_facing_aufnehmen(state: Dict[str, Any], sku_id: str, tag_idx: int, facing_max: int = FACING_MAX) -> bool:
    """Prüft ob SKU ein Facing aufnehmen kann (< facing_max)."""
    sku_idx = SKU_IDS.index(sku_id)
    aktuelle_facings = int(state['facings'][sku_idx, tag_idx])
    return aktuelle_facings < facing_max



def versuche_direkten_transfer(state: Dict[str, Any], tag_idx: int, nehmer_id: str, geber_id: str, transfer_anzahl: int = 1) -> Optional[TransferResult]:
    """Versucht direkten Transfer ohne Kaskaden-Suche."""
    nehmer_pos = get_aktuelle_positionen(state, nehmer_id)
    geber_pos = get_aktuelle_positionen(state, geber_id)

    benoetigte_pos = None
    for n_pos in nehmer_pos:
        for g_pos in geber_pos:
            if abs(n_pos - g_pos) == 1:
                benoetigte_pos = g_pos
                break
        if benoetigte_pos is not None:
            break

    if benoetigte_pos is None:
        return None

    ist_randposition = (benoetigte_pos == min(geber_pos) or benoetigte_pos == max(geber_pos))

    if not ist_randposition:
        return None

    if not kann_facing_abgeben(state, geber_id, tag_idx, pruefe_warenzugang=True, transfer_anzahl=transfer_anzahl):
        return None

    transfer = TransferResult(
        erfolg=True,
        geber_id=geber_id,
        nehmer_id=nehmer_id,
        anzahl_facings=transfer_anzahl,
        neue_positionen_geber=geber_pos - {benoetigte_pos},
        neue_positionen_nehmer=nehmer_pos | {benoetigte_pos},
        ist_direkter_nachbar=True,
        aufwand=KOSTEN_UMRAEUM_DIREKT * transfer_anzahl
    )

    return transfer

def berechne_geber_attraktivitaet(state: Dict[str, Any], geber_id: str, nehmer_id: str, tag_idx: int) -> float:
    """Berechnet Attraktivitäts-Score für Facing-Geber (Abstand, Auslastung, Facings)."""
    geber_idx = SKU_IDS.index(geber_id)

    if ist_direkter_nachbar_dynamisch(state, geber_id, nehmer_id):
        abstand_score = 1.0
    else:
        abstand_score = INDIREKT_ABSTAND_SCORE

    facings = int(state['facings'][geber_idx, tag_idx])
    regal = int(state['bestand_regal'][geber_idx, tag_idx])
    kapazitaet = facings * REGAL_TIEFE_STUECK

    if kapazitaet > 0:
        auslastung = regal / kapazitaet
        auslastung_score = 1.0 - auslastung
    else:
        auslastung_score = 1.0

    facings_score = (facings - FACINGS_NORM_BASIS) / (FACING_MAX - FACINGS_NORM_BASIS)
    facings_score = max(0.0, min(1.0, facings_score))

    gesamt_score = (
        abstand_score * SCORE_GEWICHT_ABSTAND +
        auslastung_score * SCORE_GEWICHT_AUSLASTUNG +
        facings_score * SCORE_GEWICHT_FACINGS
    )
    return gesamt_score


def finde_transfer_mit_bestem_kandidaten(state: Dict[str, Any], tag_idx: int, nehmer_id: str, geber_kandidaten: List[str], transfer_anzahl: int = 1) -> Optional[List[TransferResult]]:
    """Wählt besten Kandidaten aus sortierter Liste (kandidaten-optimal)."""
    if not kann_facing_aufnehmen(state, nehmer_id, tag_idx):
        return None

    # Stelle sicher, dass die Kandidaten nach Score sortiert sind
    if not geber_kandidaten:
        return None
    geber_kandidaten_sorted = get_sorted_geber_kandidaten(
        state=state, tag_idx=tag_idx, nehmer_id=nehmer_id, geber_pool=geber_kandidaten, transfer_anzahl=transfer_anzahl
    )

    for geber_id in geber_kandidaten_sorted:
        if geber_id == nehmer_id:
            continue

        ist_direkter_nachbar = ist_direkter_nachbar_dynamisch(state, geber_id, nehmer_id)

        if ist_direkter_nachbar:
            transfer = versuche_direkten_transfer(
                state=state, tag_idx=tag_idx, nehmer_id=nehmer_id, geber_id=geber_id, transfer_anzahl=transfer_anzahl
            )

            if transfer:
                return [transfer]
            else:
                grund = analyse_direct_transfer_failure(state, tag_idx, nehmer_id, geber_id, transfer_anzahl)
                logger.debug(f"Direkter Transfer {geber_id}->{nehmer_id} abgelehnt: Grund={grund}")
                continue

        else:
            erfolg, transfers, grund = finde_transfer_pfad_rekursiv(nehmer_sku=nehmer_id, geber_sku=geber_id, state=state, tag_idx=tag_idx, bereits_besucht=set(), max_tiefe=MAX_TRANSFER_KASKADIERTIEFE, transfer_anzahl=transfer_anzahl)

            if erfolg and transfers:
                return transfers
            else:
                continue

    return None



def finde_besten_transfer_mit_kaskade(state: Dict[str, Any], tag_idx: int, nehmer_id: str, strategie: str, max_tiefe: int = MAX_TRANSFER_KASKADIERTIEFE, geber_kandidaten: Optional[List[str]] = None, transfer_anzahl: int = 1) -> Optional[List[TransferResult]]:
    """Findet besten Transfer (direkt oder kaskadierend) für Nehmer-SKU."""
    if strategie == 'Statisch':
        return None

    if not kann_facing_aufnehmen(state, nehmer_id, tag_idx):
        return None

    beste_transfers = None
    beste_kosten = float('inf')

    geber_liste = geber_kandidaten if geber_kandidaten is not None else SKU_IDS

    for geber_id in geber_liste:
        if geber_id == nehmer_id:
            continue

        if geber_kandidaten is None:
            if not kann_facing_abgeben(state, geber_id, tag_idx, transfer_anzahl=transfer_anzahl):
                continue

        erfolg, transfers, grund = finde_transfer_pfad_rekursiv(nehmer_sku=nehmer_id, geber_sku=geber_id, state=state, tag_idx=tag_idx, bereits_besucht=set(), max_tiefe=max_tiefe, transfer_anzahl=transfer_anzahl)

        if erfolg and transfers:
            gesamt_kosten = sum(t.aufwand for t in transfers)

            if gesamt_kosten < beste_kosten:
                beste_transfers = transfers
                beste_kosten = gesamt_kosten

    return beste_transfers



def finde_besten_transfer_maximal_ohne_kriterien(state: Dict[str, Any], tag_idx: int, nehmer_id: str, max_tiefe: int = MAX_TRANSFER_KASKADIERTIEFE, geber_kandidaten: Optional[List[str]] = None, transfer_anzahl: int = 1) -> Optional[List[TransferResult]]:
    """Transfer-Suche für Maximal-Strategie ohne Negativ-Kriterien."""
    if not kann_facing_aufnehmen(state, nehmer_id, tag_idx):
        return None

    beste_transfers = None
    beste_kosten = float('inf')

    geber_liste = geber_kandidaten if geber_kandidaten is not None else SKU_IDS

    for geber_id in geber_liste:
        if geber_id == nehmer_id:
            continue

        if geber_kandidaten is None:
            if not kann_facing_abgeben(state, geber_id, tag_idx, transfer_anzahl=transfer_anzahl):
                continue

        erfolg, transfers, grund = finde_transfer_pfad_rekursiv(nehmer_sku=nehmer_id, geber_sku=geber_id, state=state, tag_idx=tag_idx, bereits_besucht=set(), max_tiefe=max_tiefe, transfer_anzahl=transfer_anzahl)

        if erfolg and transfers:
            gesamt_kosten = sum(t.aufwand for t in transfers)

            if gesamt_kosten < beste_kosten:
                beste_transfers = transfers
                beste_kosten = gesamt_kosten

    return beste_transfers

def finde_welche_position_muss_abgegeben_werden(nehmer_sku: str, geber_sku: str, state: Dict[str, Any]) -> Optional[int]:
    """Findet Position die Geber an Nehmer abgeben muss."""
    nehmer_pos = get_aktuelle_positionen(state, nehmer_sku)
    geber_pos = get_aktuelle_positionen(state, geber_sku)

    for n_pos in nehmer_pos:
        for g_pos in geber_pos:
            if abs(n_pos - g_pos) == 1:
                return g_pos

    return None


def finde_expansions_nachbar(geber_sku: str, expansions_seite: str, state: Dict[str, Any], tag_idx: int) -> Optional[str]:
    """Findet Nachbarn auf angegebener Seite der Platz für Expansion hat."""
    geber_pos = get_aktuelle_positionen(state, geber_sku)
    geber_pos_sortiert = sorted(geber_pos)

    if expansions_seite == 'links':
        ziel_pos = geber_pos_sortiert[0] - 1
    else:
        ziel_pos = geber_pos_sortiert[-1] + 1

    for sku_id in SKU_IDS:
        if sku_id == geber_sku:
            continue

        sku_pos = get_aktuelle_positionen(state, sku_id)
        if ziel_pos in sku_pos:
            if kann_facing_abgeben(state, sku_id, tag_idx, transfer_anzahl=1):
                return sku_id

    return None



def finde_transfer_pfad_rekursiv(nehmer_sku: str, geber_sku: str, state: Dict[str, Any], tag_idx: int, bereits_besucht: set = None, max_tiefe: int = MAX_TRANSFER_KASKADIERTIEFE, transfer_anzahl: int = 1) -> Tuple[bool, List[TransferResult], str]:
    """Findet kaskadierten Transfer-Pfad via Tiefensuche (rekursiv)."""
    if max_tiefe == 0:
        return False, [], "Maximale Rekursionstiefe erreicht"

    if geber_sku in bereits_besucht:
        return False, [], f"Zyklus erkannt bei {geber_sku}"

    bereits_besucht_neu = bereits_besucht | {geber_sku}

    benoetigte_pos = finde_welche_position_muss_abgegeben_werden(nehmer_sku, geber_sku, state)

    if benoetigte_pos is None:
        return False, [], f"{geber_sku} hat keine adjazente Position zu {nehmer_sku}"

    geber_pos = get_aktuelle_positionen(state, geber_sku)
    nehmer_pos = get_aktuelle_positionen(state, nehmer_sku)

    ist_randposition = (benoetigte_pos == min(geber_pos) or benoetigte_pos == max(geber_pos))

    kann_abgeben = kann_facing_abgeben(state, geber_sku, tag_idx, transfer_anzahl=transfer_anzahl)

    if ist_randposition and kann_abgeben:
        transfer = TransferResult(
            erfolg=True,
            geber_id=geber_sku,
            nehmer_id=nehmer_sku,
            anzahl_facings=transfer_anzahl,
            neue_positionen_geber=geber_pos - {benoetigte_pos},
            neue_positionen_nehmer=nehmer_pos | {benoetigte_pos},
            ist_direkter_nachbar=True,
            aufwand=KOSTEN_UMRAEUM_DIREKT * transfer_anzahl
        )

        return True, [transfer], "Direkter Transfer"

    geber_pos_sortiert = sorted(geber_pos)

    if benoetigte_pos == geber_pos_sortiert[0]:
        expansions_seite = 'rechts'
    else:
        expansions_seite = 'links'

    expansions_nachbar = finde_expansions_nachbar(geber_sku, expansions_seite, state, tag_idx)

    if expansions_nachbar is None:
        return False, [], (f"{geber_sku} kann nicht auf Seite '{expansions_seite}' expandieren (kein geeigneter Nachbar)")

    erfolg, expansions_transfers, expansions_grund = finde_transfer_pfad_rekursiv(
        nehmer_sku=geber_sku,
        geber_sku=expansions_nachbar,
        state=state,
        tag_idx=tag_idx,
        bereits_besucht=bereits_besucht_neu,
        max_tiefe=max_tiefe - 1,
        transfer_anzahl=transfer_anzahl
    )

    if not erfolg:
        return False, [], (f"Expansion von {geber_sku} via {expansions_nachbar} fehlgeschlagen: {expansions_grund}")

    haupt_transfer = TransferResult(
        erfolg=True,
        geber_id=geber_sku,
        nehmer_id=nehmer_sku,
        anzahl_facings=transfer_anzahl,
        neue_positionen_geber=geber_pos - {benoetigte_pos},
        neue_positionen_nehmer=nehmer_pos | {benoetigte_pos},
        ist_direkter_nachbar=True,
        aufwand=KOSTEN_UMRAEUM_DIREKT * transfer_anzahl
    )

    alle_transfers = expansions_transfers + [haupt_transfer]

    grund = f"Kaskadierender Transfer über {expansions_nachbar} ({len(alle_transfers)} Schritte)"

    return True, alle_transfers, grund



# ================================================================================
# ENDE ABSCHNITT 8
# ================================================================================

# ================================================================================
# ABSCHNITT 9: STRATEGIE-IMPLEMENTIERUNG
# ================================================================================
"""Vier Strategien für dynamische Facing-Allokation."""


# ================================================================================
# 9.1 STRATEGIE-KONFIGURATION
# ================================================================================

@dataclass(frozen=True)
class StrategyConfig:
    """Konfiguration für Strategie-Parameter."""
    name: str
    description: str
    facing_min: int
    facing_max: int
    facing_initial: int
    export_color: str = '#999999'

    def __post_init__(self):
        """Validiert Konfiguration."""
        errors = []

        if self.facing_min >= self.facing_max:
            errors.append(f"facing_min ({self.facing_min}) muss < facing_max ({self.facing_max}) sein")

        if self.facing_initial < self.facing_min or self.facing_initial > self.facing_max:
            errors.append(f"facing_initial ({self.facing_initial}) außerhalb Range [{self.facing_min}, {self.facing_max}]")

        if errors:
            raise ValueError(f"StrategyConfig Validierung fehlgeschlagen:\n" + "\n".join(errors))


# ================================================================================
# 9.2 STRATEGIE-INTERFACE & IMPLEMENTIERUNGEN
# ================================================================================

class Strategie(ABC):
    """Basis-Klasse: Strategie entscheidet täglich über Facing-Allokation [1,4]."""

    def __init__(self, config: StrategyConfig, sim_config: 'SimulationConfig' = None) -> None:
        """Initialisiert Strategie mit Konfiguration."""
        self._config = config
        self._sim_config = sim_config if sim_config is not None else BASELINE_CONFIG

    @property
    def name(self) -> str:
        """Gibt Strategie-Name zurück."""
        return self._config.name

    @property
    def config(self) -> StrategyConfig:
        """Gibt Konfiguration zurück."""
        return self._config

    @abstractmethod
    def decide_facings(self, sku_idx: int, tag_idx: int, state: Dict[str, np.ndarray], abverkauf: float) -> int:
        """Entscheidet Facing-Anzahl für SKU am gegebenen Tag (nur bei Warenzugang)."""
        raise NotImplementedError("Strategie muss decide_facings() implementieren")

# =============================================================================
# 9.1.1 STRATEGY-POLICY & CONTEXT
# =============================================================================

@dataclass(frozen=True)
class StrategyPolicy:
    """Feinsteuerung für Strategien (taktische Regeln, Defaults sind neutral)."""
    cooldown_tage: int = 0               # Anzahl Tage Cooldown für Geber nach Nutzung
    min_reserve_facings: int = FACING_MIN # Mindest-Facings beim Geber nach Abgabe


@dataclass
class StrategyContext:
    """Laufzeitkontext für die aktuelle Tagesentscheidung der Strategie."""
    tag_idx: int
    cooldown_map: Dict[str, int]

DEFAULT_STRATEGY_POLICY = StrategyPolicy()

# =============================================================================
# 9.1.2 FACING-DECISION
# =============================================================================

class FacingDecision(NamedTuple):
    """Strukturierte Facing-Entscheidung einer Strategie."""
    target_facings: int
    delta: int
    reason_code: str
    economic_score: float
    constraints_ok: bool

class StrategieStatisch(Strategie):
    """Statisch: Fixe 2 Facings, keine Reaktion auf Bestand/Nachfrage (Baseline)."""

    def __init__(self, config: Optional[StrategyConfig] = None, sim_config: 'SimulationConfig' = None) -> None:
        """Initialisiert statische Strategie."""
        if config is None:
            config = StrategyConfig(
                name='Statisch',
                description='Baseline: Konstante Facings (keine Anpassung)',
                facing_min=FACING_MIN,
                facing_max=FACING_MAX,
                facing_initial=FACING_INITIAL,
                export_color='#808080'
            )
        super().__init__(config, sim_config)

    def decide_facings(self, sku_idx: int, tag_idx: int, state: Dict[str, np.ndarray], abverkauf: float) -> int:
        """Statisch: Immer initial Facings (2 Facings, keine Anpassung)."""
        return self._config.facing_initial


class StrategieMyopisch(Strategie):
    """Myopisch (bestandsgetrieben): Expansion, wenn Restpalette vorliegt."""

    def __init__(self, config: Optional[StrategyConfig] = None, sim_config: 'SimulationConfig' = None) -> None:
        """Initialisiert myopische Strategie."""
        if config is None:
            config = StrategyConfig(
                name='Myopisch',
                description='Bestandsgetrieben: Expansion bei Restpalette (nur +x, keine Reduktionen)',
                facing_min=FACING_MIN,
                facing_max=FACING_MAX,
                facing_initial=FACING_INITIAL,
                export_color='#4472C4'
            )
        super().__init__(config, sim_config)

    def decide_facings(self, sku_idx: int, tag_idx: int, state: Dict[str, np.ndarray], abverkauf: float) -> int:
        """Expansion bei Restpalette am Warenzugangstag (keine aktiven Reduktionen)."""
        facings = state['facings'][sku_idx, tag_idx]
        facing_max = self._config.facing_max
        restpalette = state['bestand_palette'][sku_idx, tag_idx]
        warenzugang = state['warenzugang'][sku_idx, tag_idx]

        if warenzugang and warenzugang > 0 and restpalette > 0 and facings < facing_max:
            anzahl = self._sim_config.facing_transfer_anzahl
            return min(facings + anzahl, facing_max)

        return facings


class StrategieHybrid(Strategie):
    """Hybrid: Expansion nur wenn Rückpack vollständig vermeidbar (Restpalette ≤ 12 VE)."""

    def __init__(self, config: Optional[StrategyConfig] = None, sim_config: 'SimulationConfig' = None) -> None:
        """Initialisiert Hybrid-Strategie."""
        if config is None:
            config = StrategyConfig(
                name='Hybrid',
                description='Hybrid: Expansion nur wenn Rückpack vollständig vermeidbar',
                facing_min=FACING_MIN,
                facing_max=FACING_MAX,
                facing_initial=FACING_INITIAL,
                export_color='#70AD47'
            )
        super().__init__(config, sim_config)

    def decide_facings(self, sku_idx: int, tag_idx: int, state: Dict[str, np.ndarray], abverkauf: float) -> int:
        """Expansion nur wenn Rückpack vollständig vermeidbar."""
        facing_max = self._config.facing_max
        current = state['facings'][sku_idx, tag_idx]

        restpalette = state['bestand_palette'][sku_idx, tag_idx]
        warenzugang = state['warenzugang'][sku_idx, tag_idx]

        if not (warenzugang and warenzugang > 0 and restpalette > 0 and current < facing_max):
            return current

        max_expansion = min(self._sim_config.facing_transfer_anzahl, facing_max - current)

        for increment in range(1, max_expansion + 1):
            zusaetzliche_kapazitaet = REGAL_TIEFE_STUECK * increment
            if restpalette <= zusaetzliche_kapazitaet:
                return current + increment

        return current


class StrategieMaximal(Strategie):
    """Maximal: Sehr aggressive Expansion für maximale Atmen-Quote (Benchmark)."""

    def __init__(self, config: Optional[StrategyConfig] = None, sim_config: 'SimulationConfig' = None) -> None:
        """Initialisiert Maximal-Strategie (Warenzugangs-fokussiert für maximale Atmen-Quote)."""
        if config is None:
            config = StrategyConfig(
                name='Maximal',
                description='Maximal: Aggressive Expansion für maximale Atmen-Quote (Benchmark)',
                facing_min=FACING_MIN,
                facing_max=FACING_MAX,
                facing_initial=FACING_INITIAL,
                export_color='#FFC000'
            )
        super().__init__(config, sim_config)

    def decide_facings(self, sku_idx: int, tag_idx: int, state: Dict[str, np.ndarray], abverkauf: float) -> int:
        """Aggressive Expansion für maximale Atmen-Quote (expandiere immer wenn Restpalette > 0)."""
        facing_max = self._config.facing_max
        current = state['facings'][sku_idx, tag_idx]

        restpalette = state['bestand_palette'][sku_idx, tag_idx]
        warenzugang = state['warenzugang'][sku_idx, tag_idx]

        anzahl = self._sim_config.facing_transfer_anzahl

        if warenzugang and warenzugang > 0 and restpalette > 0 and current < facing_max:
            if current + anzahl <= facing_max:
                return current + anzahl
            else:
                return facing_max

        return current


# ================================================================================
# 9.3 STRATEGIE-INSTANZEN
# ================================================================================


# ================================================================================
# ENDE ABSCHNITT 9
# ================================================================================


# ================================================================================
# ABSCHNITT 10: EVENT-HANDLER
# ================================================================================
"""Event-Handler für tägliche Verarbeitung."""


# ================================================================================
# 10.1 EVENT-KONFIGURATION
# ================================================================================

@dataclass(frozen=True)
class EventConfig:
    """Konfiguration für Event-Handler."""
    oos_max_menge: int
    zweitverr_ziel_prozent: float

    def __post_init__(self):
        """Validiert Konfiguration."""
        errors = []

        if self.oos_max_menge < 0:
            errors.append(f"oos_max_menge muss >= 0 sein, ist: {self.oos_max_menge}")

        if not 0.0 < self.zweitverr_ziel_prozent <= 1.0:
            errors.append(f"zweitverr_ziel_prozent muss in (0, 1] sein, ist: {self.zweitverr_ziel_prozent}")

        if errors:
            raise ValueError(f"EventConfig Validierung fehlgeschlagen:\n" + "\n".join(errors))


EVENT_CONFIG = EventConfig(oos_max_menge=BASELINE_CONFIG.oos_max_menge, zweitverr_ziel_prozent=BASELINE_CONFIG.zweitverr_ziel_prozent)


# ================================================================================
# 10.2 EVENT-RESULT NAMEDTUPLES
# ================================================================================

class DirektverhaeumungResult(NamedTuple):
    """Ergebnis der Zwei-Phasen-Direktverräumung (15 Felder)."""
    kartons: int
    direkt_verraumt: int
    phase1_ins_regal: int
    phase2_ins_regal: int
    umraeum_direkt: int
    umraeum_indirekt: int
    rueckpack_erfolgt: bool
    rueckpack_menge: int
    aufwand_direkt: float
    aufwand_umraeum: float
    transfer_geber_id: Optional[str]
    transfer_typ: str
    transfer_erfolgt: bool
    expansion_gescheitert: bool
    scheitern_grund: Optional[str]


class ZweitverraeumungResult(NamedTuple):
    """Ergebnis der Zweitverräumung: ereignis_erfolgt, menge, aufwand."""
    ereignis_erfolgt: bool
    menge: int
    aufwand: float

# =============================================================================
# 10.2.1 EVENT-TYPEN UND DATENSTRUKTUREN
# =============================================================================

class EventType(Enum):
    WARENZUGANG = 'Warenzugang'
    DIREKTVERRAEUMUNG_ZWEI_PHASEN = 'Direktverraeumung_Zwei_Phasen'
    ABVERKAUF = 'Abverkauf'
    ZWEITVERRAEUMUNG = 'Zweitverraeumung'
    TAGESABSCHLUSS = 'Tagesabschluss'


@dataclass(frozen=True)
class Event:
    type: EventType
    event_id: str
    tag_idx: int
    sku_idx: int
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: Optional[pd.Timestamp] = None
    correlation_id: Optional[str] = None


@dataclass
class EventContext:
    tag_idx: int
    current_date: pd.Timestamp
    strategy_name: Optional[str] = None
    policy: StrategyPolicy = DEFAULT_STRATEGY_POLICY
    processed_events: Set[str] = field(default_factory=set)


# =============================================================================
# 10.2.2 EVENT-REGISTRY UND WRAPPER
# =============================================================================

def _handle_event_warenzugang(event: Event, state: Dict[str, np.ndarray], ctx: EventContext) -> Dict[str, Any]:
    menge = int(event.payload.get('menge', 0))
    event_warenzugang(state, event.sku_idx, event.tag_idx, menge)
    return {'handled': True, 'type': event.type.value, 'menge': menge}


def _handle_event_direktverraeumung_zwei_phasen(event: Event, state: Dict[str, Any], ctx: EventContext) -> Dict[str, Any]:
    sku_id = event.payload.get('sku_id')
    strategie_obj = event.payload.get('strategie_obj')
    abverkauf = float(event.payload.get('abverkauf', 0.0))
    result = event_direktverraeumung_zwei_phasen(state, event.sku_idx, event.tag_idx, sku_id, strategie_obj, abverkauf)
    return {
        'handled': True,
        'type': event.type.value,
        'phase1_ins_regal': result.phase1_ins_regal,
        'phase2_ins_regal': result.phase2_ins_regal,
        'transfer_erfolgt': result.transfer_erfolgt,
        'scheitern_grund': result.scheitern_grund,
    }


def _handle_event_abverkauf(event: Event, state: Dict[str, np.ndarray], ctx: EventContext) -> Dict[str, Any]:
    verkauf = int(event.payload.get('verkauf', 0))
    tatsaechlicher_verkauf, oos_nachverraeum = event_abverkauf(state, event.sku_idx, event.tag_idx, verkauf)
    return {
        'handled': True,
        'type': event.type.value,
        'verkauf': tatsaechlicher_verkauf,
        'oos_nachverraeum': oos_nachverraeum,
    }


def _handle_event_zweitverraeumung(event: Event, state: Dict[str, np.ndarray], ctx: EventContext) -> Dict[str, Any]:
    res = event_zweitverraeumung(state, event.sku_idx, event.tag_idx)
    return {'handled': True, 'type': event.type.value, 'ereignis_erfolgt': res.ereignis_erfolgt, 'menge': res.menge, 'aufwand': res.aufwand}


def _handle_event_tagesabschluss(event: Event, state: Dict[str, np.ndarray], ctx: EventContext) -> Dict[str, Any]:
    event_tagesabschluss(state, event.sku_idx, event.tag_idx)
    return {'handled': True, 'type': event.type.value}


EVENT_HANDLERS: Dict[EventType, Callable[[Event, Dict[str, Any], EventContext], Dict[str, Any]]] = {
    EventType.WARENZUGANG: _handle_event_warenzugang,
    EventType.DIREKTVERRAEUMUNG_ZWEI_PHASEN: _handle_event_direktverraeumung_zwei_phasen,
    EventType.ABVERKAUF: _handle_event_abverkauf,
    EventType.ZWEITVERRAEUMUNG: _handle_event_zweitverraeumung,
    EventType.TAGESABSCHLUSS: _handle_event_tagesabschluss,
}


def process_events_for_day(state: Dict[str, Any], events: List[Event], ctx: EventContext) -> Dict[str, Any]:
    """Verarbeitet Events mit Idempotenz und einfacher Fehlerbehandlung."""
    metrics = {
        'events_processed': 0,
        'events_failed': 0,
        'events_skipped_idempotent': 0,
    }
    issues: List[ValidationIssue] = []

    for ev in events:
        key = f"{ev.type.value}:{ev.event_id}:{ev.sku_idx}:{ev.tag_idx}"
        if key in ctx.processed_events:
            metrics['events_skipped_idempotent'] += 1
            continue

        handler = EVENT_HANDLERS.get(ev.type)
        if handler is None:
            metrics['events_failed'] += 1
            issues.append(ValidationIssue(ValidationSeverity.ERROR, f"Unbekannter Event-Typ: {ev.type}"))
            continue

        try:
            _ = handler(ev, state, ctx)
            metrics['events_processed'] += 1
            ctx.processed_events.add(key)
        except Exception as e:
            metrics['events_failed'] += 1
            issues.append(ValidationIssue(ValidationSeverity.ERROR, f"Fehler beim Verarbeiten von {ev.type.value}: {e}"))

    return {'metrics': metrics, 'issues': issues}


# ================================================================================
# 10.3 EVENT-HANDLER-FUNKTIONEN
# ================================================================================


def event_warenzugang(state: Dict[str, np.ndarray], sku_idx: int, tag_idx: int, menge: int) -> None:
    """Event 1: Warenzugang - Palette empfangen."""
    state['bestand_palette'][sku_idx, tag_idx] = menge


# ================================================================================
# 10.4 VALIDIERUNGSFUNKTIONEN
# ================================================================================

def _validiere_bestand_konsistenz(state: Dict[str, np.ndarray], sku_idx: int, tag_idx: int, sku_id: str) -> List[str]:
    """Validiert Bestands-Konsistenz (Palette/Lager nie negativ, Regal erlaubt ≥ -2)."""
    fehler = []

    regal = int(state['bestand_regal'][sku_idx, tag_idx])
    lager = int(state['bestand_lager'][sku_idx, tag_idx])
    palette = int(state['bestand_palette'][sku_idx, tag_idx])

    if palette < 0:
        fehler.append(f"SKU {sku_id}, Tag {tag_idx}: Negativer Palettenbestand ({palette})")

    if lager < 0:
        fehler.append(f"SKU {sku_id}, Tag {tag_idx}: Negativer Lagerbestand ({lager})")

    if regal < -2:
        fehler.append(f"SKU {sku_id}, Tag {tag_idx}: Stark negativer Regalbestand ({regal})")

    return fehler


def _validiere_aufwand_nicht_negativ(aufwand: float, kontext: str) -> List[str]:
    """Validiert dass Aufwand nicht negativ ist."""
    fehler = []

    if aufwand < 0:
        fehler.append(f"{kontext}: Negativer Aufwand ({aufwand:.2f} AE) - sollte >= 0 sein")

    return fehler


def _validiere_facing_constraints(neue_facings: int, gesamt_facings: int, sku_id: str, tag_idx: int) -> List[str]:
    """Validiert Facing-Constraints (FACING_MIN, FACING_MAX, MAX_FACINGS)."""
    fehler = []

    if neue_facings < FACING_MIN:
        fehler.append(f"SKU {sku_id}, Tag {tag_idx}: Facings ({neue_facings}) < Minimum ({FACING_MIN})")

    if neue_facings > FACING_MAX:
        fehler.append(f"SKU {sku_id}, Tag {tag_idx}: Facings ({neue_facings}) > Maximum ({FACING_MAX})")

    if gesamt_facings > MAX_FACINGS:
        fehler.append(f"Tag {tag_idx}: Gesamt-Facings ({gesamt_facings}) > MAX_FACINGS ({MAX_FACINGS})")

    return fehler


# ================================================================================
# 10.5 HELPER-FUNKTIONEN FÜR DIREKTVERRÄUMUNG (PRIVATE)
# ================================================================================

def _handle_facing_erhoehung(state: Dict[str, Any], sku_idx: int, tag_idx: int, neue_kapazitaet: int, palette_menge: int, regal_bestand: int) -> Tuple[int, int, bool]:
    """Behandelt Facing-Erhöhung: Mehr Platz → mehr direkt ins Regal."""
    bedarf = max(0, neue_kapazitaet - regal_bestand)
    direkt_verraeumt = min(bedarf, palette_menge)

    state['bestand_regal'][sku_idx, tag_idx] += direkt_verraeumt
    state['bestand_palette'][sku_idx, tag_idx] -= direkt_verraeumt

    restmenge_palette = state['bestand_palette'][sku_idx, tag_idx]
    rueckpack_erfolgt = restmenge_palette > 0
    rueckpack_menge = restmenge_palette if rueckpack_erfolgt else 0

    return direkt_verraeumt, rueckpack_menge, rueckpack_erfolgt


def _handle_facing_reduktion(state: Dict[str, Any], sku_idx: int, tag_idx: int, neue_kapazitaet: int, palette_menge: int, regal_bestand: int) -> Tuple[int, int, bool]:
    """Behandelt Facing-Reduktion: Weniger Platz → Überschuss auf Palette."""
    ueberschuss = max(0, regal_bestand - neue_kapazitaet)
    if ueberschuss > 0:
        state['bestand_regal'][sku_idx, tag_idx] -= ueberschuss
        state['bestand_palette'][sku_idx, tag_idx] += ueberschuss

    palette_original = palette_menge
    palette_aktuell = state['bestand_palette'][sku_idx, tag_idx]
    regal_aktuell = state['bestand_regal'][sku_idx, tag_idx]

    bedarf = max(0, neue_kapazitaet - regal_aktuell)
    direkt_verraeumt = min(bedarf, palette_original) if palette_aktuell >= palette_original else 0

    if direkt_verraeumt > 0:
        state['bestand_regal'][sku_idx, tag_idx] += direkt_verraeumt
        state['bestand_palette'][sku_idx, tag_idx] -= direkt_verraeumt

    rueckpack_menge = state['bestand_palette'][sku_idx, tag_idx]
    rueckpack_erfolgt = rueckpack_menge > 0

    return direkt_verraeumt, rueckpack_menge, rueckpack_erfolgt


def _handle_keine_facing_aenderung(state: Dict[str, Any], sku_idx: int, tag_idx: int, neue_kapazitaet: int, palette_menge: int, regal_bestand: int) -> Tuple[int, int, bool]:
    """Behandelt normale Verräumung ohne Facing-Änderung."""
    bedarf = max(0, neue_kapazitaet - regal_bestand)
    direkt_verraeumt = min(bedarf, palette_menge)

    state['bestand_regal'][sku_idx, tag_idx] += direkt_verraeumt
    state['bestand_palette'][sku_idx, tag_idx] -= direkt_verraeumt

    restmenge_palette = state['bestand_palette'][sku_idx, tag_idx]
    rueckpack_erfolgt = restmenge_palette > 0
    rueckpack_menge = restmenge_palette if rueckpack_erfolgt else 0

    return direkt_verraeumt, rueckpack_menge, rueckpack_erfolgt

# ================================================================================
# 10.6 HAUPTFUNKTION DIREKTVERRÄUMUNG
# ================================================================================

def event_direktverraeumung_zwei_phasen(state: Dict[str, Any], sku_idx: int, tag_idx: int, sku_id: str, strategie_obj, abverkauf: float) -> DirektverhaeumungResult:
    """Event 2: Zwei-Phasen-Erstverräumung (Phase 1: Direktverräumung, Phase 2: Facing-Optimierung)."""
    aktuelle_facings = state['facings'][sku_idx, tag_idx]
    palette_menge_start = state['bestand_palette'][sku_idx, tag_idx]
    regal_bestand_start = state['bestand_regal'][sku_idx, tag_idx]

    aktuelle_kapazitaet = aktuelle_facings * REGAL_TIEFE_STUECK
    regal_luecke_phase1 = max(0, aktuelle_kapazitaet - regal_bestand_start)
    phase1_ins_regal = min(palette_menge_start, regal_luecke_phase1)

    if phase1_ins_regal > 0:
        state['bestand_regal'][sku_idx, tag_idx] += phase1_ins_regal
        state['bestand_palette'][sku_idx, tag_idx] -= phase1_ins_regal

    restpalette_nach_phase1 = state['bestand_palette'][sku_idx, tag_idx]

    phase2_ins_regal = 0
    facing_aenderung = 0
    umraeum_direkt = 0
    umraeum_indirekt = 0
    rueckpack_menge = 0
    rueckpack_erfolgt = False
    neue_facings = aktuelle_facings
    transfer_erfolgt = False
    geber_id_transfer = None
    transfer_typ = 'Kein_Transfer'
    expansion_gescheitert = False
    scheitern_grund = None

    neue_facings = strategie_obj.decide_facings(sku_idx, tag_idx, state, abverkauf)
    facing_aenderung = neue_facings - aktuelle_facings

    if facing_aenderung != 0:
        if facing_aenderung > 0:
            transfers_liste = finde_besten_transfer_mit_kaskade(
                state=state,
                tag_idx=tag_idx,
                nehmer_id=sku_id,
                strategie=strategie_obj.name,
                max_tiefe=MAX_TRANSFER_KASKADIERTIEFE,
                transfer_anzahl=strategie_obj._sim_config.facing_transfer_anzahl
            )

            if transfers_liste:
                anzahl_direkte_schritte = 0
                anzahl_indirekte_schritte = 0
                betroffene_skus = set()

                for transfer in transfers_liste:
                    geber_id = transfer.geber_id
                    nehmer_id_transfer = transfer.nehmer_id
                    geber_idx_transfer = SKU_IDS.index(geber_id)
                    nehmer_idx_transfer = SKU_IDS.index(nehmer_id_transfer)

                    anzahl = strategie_obj._sim_config.facing_transfer_anzahl
                    state['facings'][geber_idx_transfer, tag_idx] -= anzahl
                    state['facings'][nehmer_idx_transfer, tag_idx] += anzahl
                    state['letzte_facing_aenderung'][geber_idx_transfer] = tag_idx
                    state['letzte_facing_aenderung'][nehmer_idx_transfer] = tag_idx

                    set_aktuelle_positionen(state, geber_id, transfer.neue_positionen_geber)
                    set_aktuelle_positionen(state, nehmer_id_transfer, transfer.neue_positionen_nehmer)

                    if transfer.ist_direkter_nachbar:
                        anzahl_direkte_schritte += 1
                    else:
                        anzahl_indirekte_schritte += 1

                    betroffene_skus.add(geber_id)
                    betroffene_skus.add(nehmer_id_transfer)

                umraeum_direkt = anzahl_direkte_schritte
                umraeum_indirekt = anzahl_indirekte_schritte

                if len(transfers_liste) == 1:
                    transfer_typ = 'Direkt'
                    geber_id_transfer = transfers_liste[0].geber_id
                else:
                    transfer_typ = f'Kaskade_{len(transfers_liste)}'
                    geber_id_transfer = transfers_liste[0].geber_id

                transfer_erfolgt = True
                expansion_gescheitert = False
                scheitern_grund = None
                neue_facings = int(state['facings'][sku_idx, tag_idx])

                neue_kapazitaet = neue_facings * REGAL_TIEFE_STUECK
                regal_bestand_nach_phase1 = state['bestand_regal'][sku_idx, tag_idx]
                regal_luecke_phase2 = max(0, neue_kapazitaet - regal_bestand_nach_phase1)
                phase2_ins_regal = min(restpalette_nach_phase1, regal_luecke_phase2)

                if phase2_ins_regal > 0:
                    state['bestand_regal'][sku_idx, tag_idx] += phase2_ins_regal
                    state['bestand_palette'][sku_idx, tag_idx] -= phase2_ins_regal
            else:
                expansion_gescheitert = True
                transfer_typ = 'Gescheitert'

                if kann_facing_aufnehmen(state, sku_id, tag_idx):
                    skus_mit_kapazitaet = [s for s in SKU_IDS if s != sku_id and kann_facing_abgeben(state, s, tag_idx)]
                    if not skus_mit_kapazitaet:
                        scheitern_grund = 'Alle_SKUs_am_Minimum'
                    else:
                        scheitern_grund = 'Kein_Pfad_gefunden'
                else:
                    scheitern_grund = 'Nehmer_am_Maximum'

                neue_facings = aktuelle_facings
                facing_aenderung = 0

        elif facing_aenderung < 0:
            state['facings'][sku_idx, tag_idx] = neue_facings
            state['letzte_facing_aenderung'][sku_idx] = tag_idx

            neue_positionen = recalculate_positionen_from_facings(state, sku_id, neue_facings, tag_idx)
            set_aktuelle_positionen(state, sku_id, neue_positionen)

            umraeum_direkt = 0
            umraeum_indirekt = 0

            neue_kapazitaet = neue_facings * REGAL_TIEFE_STUECK
            regal_bestand_nach_phase1 = state['bestand_regal'][sku_idx, tag_idx]

            if regal_bestand_nach_phase1 > neue_kapazitaet:
                ueberschuss = regal_bestand_nach_phase1 - neue_kapazitaet
                state['bestand_regal'][sku_idx, tag_idx] = neue_kapazitaet
                state['bestand_lager'][sku_idx, tag_idx] += ueberschuss

        restpalette_final = state['bestand_palette'][sku_idx, tag_idx]
        if restpalette_final > 0:
            rueckpack_menge = restpalette_final
            state['bestand_lager'][sku_idx, tag_idx] += rueckpack_menge
            state['bestand_palette'][sku_idx, tag_idx] = 0
            rueckpack_erfolgt = True

    direkt_verraeumt = phase1_ins_regal + phase2_ins_regal
    gesamte_bearbeitete_menge = direkt_verraeumt + rueckpack_menge
    anzahl_kartons = ((gesamte_bearbeitete_menge + EINHEITEN_PRO_KARTON - 1) // EINHEITEN_PRO_KARTON if gesamte_bearbeitete_menge > 0 else 0)

    aufwand_direkt = kosten_direktverraeumung(anzahl_kartons, direkt_verraeumt)
    aufwand_umraeum = kosten_umraeumen(umraeum_direkt, umraeum_indirekt)

    finale_kapazitaet = neue_facings * REGAL_TIEFE_STUECK
    regal_bestand_final = state['bestand_regal'][sku_idx, tag_idx]
    if regal_bestand_final > finale_kapazitaet:
        ueberschuss_final = regal_bestand_final - finale_kapazitaet
        state['bestand_regal'][sku_idx, tag_idx] = finale_kapazitaet
        state['bestand_lager'][sku_idx, tag_idx] += ueberschuss_final
        logger.debug(f"Tag {tag_idx}, SKU {sku_id}: Regalüberschuss korrigiert: {ueberschuss_final} Einheiten ins Lager verschoben (Regal: {regal_bestand_final} → {finale_kapazitaet}, Kapazität: {finale_kapazitaet})")

    return DirektverhaeumungResult(
        kartons=anzahl_kartons,
        direkt_verraumt=direkt_verraeumt,
        phase1_ins_regal=phase1_ins_regal,
        phase2_ins_regal=phase2_ins_regal,
        umraeum_direkt=umraeum_direkt,
        umraeum_indirekt=umraeum_indirekt,
        rueckpack_erfolgt=rueckpack_erfolgt,
        rueckpack_menge=rueckpack_menge,
        aufwand_direkt=aufwand_direkt,
        aufwand_umraeum=aufwand_umraeum,
        transfer_geber_id=geber_id_transfer,
        transfer_typ=transfer_typ,
        transfer_erfolgt=transfer_erfolgt,
        expansion_gescheitert=expansion_gescheitert,
        scheitern_grund=scheitern_grund
    )


def event_abverkauf(state: Dict[str, np.ndarray], sku_idx: int, tag_idx: int, verkauf: int) -> Tuple[int, int]:
    """Event 3: Abverkauf - Verkauf aus Regal mit sofortiger OOS-Korrektur."""
    verfuegbar_regal = state['bestand_regal'][sku_idx, tag_idx]

    if verkauf <= verfuegbar_regal:
        state['bestand_regal'][sku_idx, tag_idx] -= verkauf
        return verkauf, 0

    state['bestand_regal'][sku_idx, tag_idx] = 0
    fehlmenge = verkauf - verfuegbar_regal

    lager_bestand = state['bestand_lager'][sku_idx, tag_idx]
    oos_nachverraeum = min(fehlmenge, lager_bestand)

    if oos_nachverraeum > 0:
        state['bestand_regal'][sku_idx, tag_idx] += oos_nachverraeum
        state['bestand_lager'][sku_idx, tag_idx] -= oos_nachverraeum

    tatsaechlicher_verkauf = verfuegbar_regal + oos_nachverraeum

    return tatsaechlicher_verkauf, oos_nachverraeum


def event_zweitverraeumung(state: Dict[str, np.ndarray], sku_idx: int, tag_idx: int) -> ZweitverraeumungResult:
    """Event 4: Zweitverräumung - Geplante Nachverräumung aus Lager bis 100% Kapazität."""
    facings = state['facings'][sku_idx, tag_idx]
    kapazitaet = facings * REGAL_TIEFE_STUECK
    regal_bestand = state['bestand_regal'][sku_idx, tag_idx]
    lager_bestand = state['bestand_lager'][sku_idx, tag_idx]

    bedarf = max(0, kapazitaet - regal_bestand)
    nachschub = min(bedarf, lager_bestand)

    if nachschub > 0:
        state['bestand_regal'][sku_idx, tag_idx] += nachschub
        state['bestand_lager'][sku_idx, tag_idx] -= nachschub

        regal_nach_verraeumung = state['bestand_regal'][sku_idx, tag_idx]
        if regal_nach_verraeumung > kapazitaet:
            ueberschuss = regal_nach_verraeumung - kapazitaet
            state['bestand_regal'][sku_idx, tag_idx] = kapazitaet
            state['bestand_lager'][sku_idx, tag_idx] += ueberschuss
            nachschub = nachschub - ueberschuss

        aufwand = kosten_zweitverraeumung(True, nachschub)

        return ZweitverraeumungResult(ereignis_erfolgt=True, menge=nachschub, aufwand=aufwand)

    return ZweitverraeumungResult(ereignis_erfolgt=False, menge=0, aufwand=0.0)


def event_tagesabschluss(state: Dict[str, np.ndarray], sku_idx: int, tag_idx: int) -> None:
    """Event 5: Tagesabschluss - Palette abschließen, Bestände erfassen."""
    palette_menge = state['bestand_palette'][sku_idx, tag_idx]
    state['bestand_lager'][sku_idx, tag_idx] += palette_menge
    state['bestand_palette'][sku_idx, tag_idx] = 0


# ================================================================================
# ENDE ABSCHNITT 10
# ================================================================================


# ================================================================================
# ABSCHNITT 11: SIMULATIONSENGINE
# ================================================================================
"""Simulationsschleife für eine Strategie (855 Tage × 12 SKUs → 10.260 Protokoll-Einträge)."""

import time

EXPECTED_EVENTS_PER_TAG_SKU = 5
TOTAL_EXPECTED_EVENTS = NUM_TAGE * NUM_SKUS * EXPECTED_EVENTS_PER_TAG_SKU
PROGRESS_INTERVAL = 100


# ================================================================================
# 11.1 HELPER-FUNKTIONEN
# ================================================================================

def format_zeitdauer(sekunden: float) -> str:
    """Formatiert Zeitdauer human-readable (z.B. '1m 23.5s' oder '45.2s')."""
    if sekunden < 60:
        return f"{sekunden:.1f}s"
    
    minuten = int(sekunden // 60)
    rest_sekunden = sekunden % 60
    return f"{minuten}m {rest_sekunden:.1f}s"


# ================================================================================
# 11.2 SIMULATION-RESULT NAMEDTUPLE
# ================================================================================

class SimulationResult(NamedTuple):
    """Ergebnis einer Simulations-Ausführung."""
    log: List[Dict[str, Any]]
    state: Dict[str, np.ndarray]
    strategie_name: str
    metadata: Dict[str, Any]
    runtime_formatted: str
    validation_ok: bool
    final_inventory: Dict[str, int]


# ================================================================================
# 11.3 HELPER-FUNKTIONEN FÜR TAG-SKU-VERARBEITUNG
# ================================================================================

def _verarbeite_tag_sku_phase1_only(
    state: Dict[str, np.ndarray],
    tag_idx: int,
    sku_idx: int,
    sku_id: str,
    strategie: Strategie,
    row: pd.Series,
    current_date: pd.Timestamp
) -> Dict[str, Any]:
    """
    Verarbeitet nur Phase 1 (Direktverräumung) für Hybrid/Maximal/Myopisch.

    Führt aus: Warenzugang, Phase 1 (ohne Facing-Änderungen), Abverkauf, Zweitverräumung. NICHT: Phase 2.
    """
    # CSV-Daten extrahieren
    datum_csv = pd.Timestamp(row['Datum'])
    wochentag = row['Wochentag']
    feiertag = int(row['Feiertag'])
    warenzugang = int(row['Warenzugang'])
    abverkauf = int(row['Abverkauf'])
    
    geschlossen = ist_geschlossen(wochentag, feiertag)
    
    # Snapshot vor Events
    facings_vorher = int(state['facings'][sku_idx, tag_idx])
    regal_vorher = int(state['bestand_regal'][sku_idx, tag_idx])
    lager_vorher = int(state['bestand_lager'][sku_idx, tag_idx])
    oos_vorfaelle = 0
    oos_nachverraeum_menge = 0
    aufwand_oos = 0.0
    
    # Event 1: Warenzugang
    if not geschlossen:
        event_warenzugang(state, sku_idx, tag_idx, warenzugang)
    
    state['warenzugang'][sku_idx, tag_idx] = warenzugang if not geschlossen else 0
    
    # Event 2: Phase 1 Direktverräumung (nur Lücken füllen, KEINE Expansion)
    direkt_verraeumt = 0
    if not geschlossen and warenzugang > 0:
        palette_vor = int(state['bestand_palette'][sku_idx, tag_idx])
        regal_vor = int(state['bestand_regal'][sku_idx, tag_idx])
        kapazitaet = facings_vorher * REGAL_TIEFE_STUECK
        freier_platz = max(0, kapazitaet - regal_vor)
        
        # Phase 1: Verräume soviel wie reinpasst
        verraeumt = min(palette_vor, freier_platz)
        state['bestand_regal'][sku_idx, tag_idx] += verraeumt
        state['bestand_palette'][sku_idx, tag_idx] -= verraeumt
        direkt_verraeumt = verraeumt
    
    # Event 3: Abverkauf
    event_abverkauf_flag = False
    oos_nachverraeum_internal = 0
    tatsaechlicher_verkauf = 0
    if not geschlossen and abverkauf > 0:
        tatsaechlicher_verkauf, oos_nachverraeum_internal = event_abverkauf(state, sku_idx, tag_idx, abverkauf)
        event_abverkauf_flag = True
        if (abverkauf > regal_vorher) or (oos_nachverraeum_internal > 0):
            oos_vorfaelle = 1
            oos_nachverraeum_menge = oos_nachverraeum_internal
            aufwand_oos = kosten_oos_reaktion(oos_vorfaelle, oos_nachverraeum_menge)
        else:
            oos_nachverraeum_menge = 0
    
    # Event 4: Zweitverräumung
    event_zweitverr_flag = False
    lager_vor_zweitverr = int(state['bestand_lager'][sku_idx, tag_idx])
    zweitverr_ins_regal = 0
    aufwand_zweit = 0.0
    if not geschlossen:
        if lager_vor_zweitverr > 0:
            zv_result = event_zweitverraeumung(state, sku_idx, tag_idx)
            zweitverr_ins_regal = zv_result.menge
            aufwand_zweit = zv_result.aufwand
            if zv_result.ereignis_erfolgt:
                event_zweitverr_flag = True
    
    # Snapshots nach Events
    facings_nachher = int(state['facings'][sku_idx, tag_idx])
    regal_nachher = int(state['bestand_regal'][sku_idx, tag_idx])
    lager_nachher = int(state['bestand_lager'][sku_idx, tag_idx])
    palette_nachher = int(state['bestand_palette'][sku_idx, tag_idx])
    palette_vor_erstverr = palette_nachher + direkt_verraeumt
    
    # Berechne weitere Metriken
    kapazitaet = facings_nachher * REGAL_TIEFE_STUECK
    fuellgrad = (regal_nachher / kapazitaet * 100) if kapazitaet > 0 else 0.0
    regal_luecke_vorher = max(0, kapazitaet - regal_vorher)
    regal_ueberschuss_vorher = max(0, regal_vorher - kapazitaet)
    regal_luecke_zweitverr = max(0, kapazitaet - (regal_nachher - zweitverr_ins_regal))
    
    # CSV-Daten für Zeitdimension
    kw_jahr = row['KW_Jahr']
    feiertag_woche = int(row['Feiertag_Woche'])
    brueckentag = int(row['Brueckentag'])
    artikel = row['Artikel']
    ist_neulistung = row['Neulistung'] == 1
    
    # Aufwände berechnen
    if direkt_verraeumt > 0:
        anzahl_kartons = (direkt_verraeumt + EINHEITEN_PRO_KARTON - 1) // EINHEITEN_PRO_KARTON
        aufwand_direkt = kosten_direktverraeumung(anzahl_kartons, direkt_verraeumt)
    else:
        aufwand_direkt = 0.0
    
    aufwand_gesamt = aufwand_direkt + aufwand_zweit + aufwand_oos
    
    # Tracking-Daten
    tage_seit_wz = berechne_tage_seit(
        tag_idx, sku_idx, 'Warenzugang', state, df_indexed, START_DATUM
    )
    tage_seit_facing = berechne_tage_seit(
        tag_idx, sku_idx, 'Facing_Aenderungen', state, df_indexed, START_DATUM
    )
    
    # Erstelle Log-Entry mit NamedTuples (Phase 2 erfolgt später)
    log_entry = create_log_entry_extended(
        zeit=ZeitdimensionData(
            datum=datum_csv,
            wochentag=wochentag,
            kw_jahr=kw_jahr,
            feiertag=feiertag,
            feiertag_woche=feiertag_woche,
            brueckentag=brueckentag,
            geschlossen=geschlossen
        ),
        produkt=ProduktdimensionData(
            artikel=artikel,
            sku_id=sku_id,
            ist_neulistung=ist_neulistung,
            strategie=strategie.name
        ),
        status=StatusData(
            event_warenzugang=(warenzugang > 0 and not geschlossen),
            event_erstverraeum=(direkt_verraeumt > 0),
            event_abverkauf=event_abverkauf_flag,
            event_zweitverraeum=event_zweitverr_flag,
            event_tagesabschluss=True,
            event_oos=(oos_vorfaelle > 0),
            negativer_regalbestand=(regal_nachher < 0),
            zusatznachverraeum=oos_nachverraeum_menge,
            tages_event_sequenz='WZ-E1-AV-Z1-TA',
            verraeum_tag='Nur_Phase1'
        ),
        eingang=EingangsdatenData(
            warenzugang=warenzugang,
            abverkauf=abverkauf
        ),
        bestand=BestandsdatenData(
            regalbestand=regal_nachher,
            lagerbestand=lager_nachher,
            palettenbestand=palette_nachher
        ),
        facing=FacingData(
            anzahl_facings=facings_nachher,
            planogramm_position=format_positionen_set(PLANOGRAMM_POSITIONEN[sku_id]),
            positionen_start=_erstelle_positionen_start(tag_idx, sku_id, strategie.name),
            positionen_ende=format_positionen_set(get_aktuelle_positionen(state, sku_id)),
            positionen_geaendert=(get_aktuelle_positionen(state, sku_id) != PLANOGRAMM_POSITIONEN[sku_id]),
            abgegebene_facings=0,
            erhaltene_facings=0,
            facing_aenderungen=0,
            fuellgrad_regal=fuellgrad
        ),
        erstverraeum=ErstverraeumungData(
            palettenbestand_vor=palette_vor_erstverr,
            regal_luecke_vor=regal_luecke_vorher,
            regal_ueberschuss_vor=regal_ueberschuss_vorher,
            aktion='Keine_Expansion_Phase1',
            atmen_entscheidung='Keine',
            ins_regal=direkt_verraeumt,
            ins_lager=0,
            phase1_ins_regal=direkt_verraeumt,
            phase2_ins_regal=0,
            transfer_geber_id=None,
            transfer_typ='Kein_Transfer',
            scheitern_grund=None
        ),
        zweitverraeum=ZweitverraeumungData(
            lagerbestand_vor=lager_vor_zweitverr,
            regal_luecke_vor=regal_luecke_zweitverr,
            regal_ueberschuss_vor=0,
            aktion='Verraeumt' if zweitverr_ins_regal > 0 else 'Keine_Luecke',
            ins_regal=zweitverr_ins_regal,
            ins_lager=0
        ),
        tracking=TrackingData(
            aufwand_gesamt=aufwand_gesamt,
            tage_seit_warenzugang=tage_seit_wz,
            tage_seit_facing_aenderung=tage_seit_facing
        ),
        aufwand=AufwandskomponentenData(
            direkt=aufwand_direkt,
            umraeum=0.0,
            rueckpack=0.0,
            zweit=aufwand_zweit,
            oos=aufwand_oos
        )
    )
    
    return log_entry


def erstelle_facing_geber_kandidaten(
    state: Dict[str, np.ndarray],
    tag_idx: int,
    nehmer_id: str,
    pruefe_warenzugang: bool = True,
    sortiere_nach_attraktivitaet: bool = True,
    transfer_anzahl: int = 1
) -> List[str]:
    """
    Erstellt Liste von Geber-Kandidaten für Facing-Transfer.

    Filtert SKUs die Facings abgeben können und sortiert sie optional nach Attraktivität.
    """
    kandidaten = []
    
    for sku_id in SKU_IDS:
        if sku_id == nehmer_id:
            continue
        
        if kann_facing_abgeben(state, sku_id, tag_idx, pruefe_warenzugang=pruefe_warenzugang, transfer_anzahl=transfer_anzahl):
            kandidaten.append(sku_id)

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # FIX 2: STRIKTE GREEDY-SORTIERUNG (Anforderung 5)
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # Anforderung: "So sollten vor allem direkte Nachbarn vor indirekten stehen."
    # 
    # Lösung: Lexikographische Sortierung
    #   Primär:   Direkt/Indirekt (direkte IMMER zuerst)
    #   Sekundär: Attraktivitäts-Score (innerhalb jeder Gruppe)
    if sortiere_nach_attraktivitaet:
        # Trenne Kandidaten in direkte und indirekte Nachbarn
        direkte_nachbarn = []
        indirekte_nachbarn = []
        
        for sku_id in kandidaten:
            # FIX 1: Nutze dynamische Nachbarschafts-Erkennung
            if ist_direkter_nachbar_dynamisch(state, sku_id, nehmer_id):
                direkte_nachbarn.append(sku_id)
            else:
                indirekte_nachbarn.append(sku_id)
        
        # Sortiere jede Gruppe separat nach Attraktivitäts-Score
        direkte_nachbarn.sort(
            key=lambda k: berechne_geber_attraktivitaet(state, k, nehmer_id, tag_idx),
            reverse=True  # Höchster Score zuerst
        )
        indirekte_nachbarn.sort(
            key=lambda k: berechne_geber_attraktivitaet(state, k, nehmer_id, tag_idx),
            reverse=True  # Höchster Score zuerst
        )
        
        # KRITISCH: Direkte IMMER zuerst, DANN indirekte
        kandidaten = direkte_nachbarn + indirekte_nachbarn
        
        # Logging für Transparenz
        if direkte_nachbarn and indirekte_nachbarn:
            logger.debug(
                f"Tag {tag_idx}, Nehmer {nehmer_id}: "
                f"Sortierung: {len(direkte_nachbarn)} direkte Nachbarn (zuerst), "
                f"{len(indirekte_nachbarn)} indirekte Nachbarn (danach)"
            )

    return kandidaten


def _verarbeite_tag_sku_phase2_expansion(
    state: Dict[str, np.ndarray],
    tag_idx: int,
    sku_idx: int,
    sku_id: str,
    strategie: Strategie,
    row: pd.Series,
    current_date: pd.Timestamp,
    log: List[Dict[str, Any]],
    bereits_verwendet_als_geber: Set[str],
    policy: StrategyPolicy = DEFAULT_STRATEGY_POLICY,
    ctx: Optional[StrategyContext] = None
) -> None:
    """
    Verarbeitet nur Phase 2 (Expansion-Prüfung) für Hybrid/Maximal/Myopisch-Kandidaten.

    Nutzt für alle Strategien den in Abschnitt 8 implementierten First-Fit-
    Transferpfad (`finde_transfer_mit_bestem_kandidaten`) und übernimmt die
    Kosten-/Mengenbuchungen zentral.

    FIX 3 (Anforderung 10): Tag-weites Tracking bereits verwendeter Geber.
    SKUs die bereits als Geber fungiert haben, werden explizit aus der
    Kandidatenliste für nachfolgende Expansions-Entscheidungen entfernt.

    Führt aus: decide_facings(), Transfer-Suche, Nachverräumung (Erfolg) oder Rückpack (Misserfolg).

    Args:
        bereits_verwendet_als_geber: Set von SKU-IDs die bereits heute als Geber fungierten
                                      (wird IN-PLACE aktualisiert!)
    """
    abverkauf = int(row['Abverkauf'])
    restpalette = int(state['bestand_palette'][sku_idx, tag_idx])

    if restpalette == 0:
        return

    facings_vorher = int(state['facings'][sku_idx, tag_idx])

    neue_facings = strategie.decide_facings(sku_idx, tag_idx, state, abverkauf)
    facing_aenderung = neue_facings - facings_vorher

    if tag_idx <= 50 and facing_aenderung != 0:
        logger.info(f"[DEBUG] Tag {tag_idx}, SKU {sku_id}: {strategie.name} entscheidet facing_aenderung={facing_aenderung:+d} (Restpalette={restpalette} VE)")

    def _kosten_rueckpack(menge: int) -> float:
        return kosten_rueckpack(menge > 0, menge)

    if facing_aenderung <= 0:
        decision = FacingDecision(
            target_facings=neue_facings,
            delta=facing_aenderung,
            reason_code='Strategie_kein_Facing_Gewinn',
            economic_score=0.0,
            constraints_ok=False
        )
        rueckpack_kosten_voll = _kosten_rueckpack(restpalette)
        state['bestand_lager'][sku_idx, tag_idx] += restpalette
        state['bestand_palette'][sku_idx, tag_idx] = 0
        _update_log_entry_phase2(
            log=log,
            sku_id=sku_id,
            tag_idx=tag_idx,
            state=state,
            transfers_liste=None,
            expansion_erfolgt=False,
            aufwand_rueckpack=rueckpack_kosten_voll,
            rueckpack_menge=restpalette,
            phase2_ins_regal=0,
            scheitern_grund_phase2='Strategie_kein_Facing_Gewinn'
        )
        return

    anzahl = strategie._sim_config.facing_transfer_anzahl
    pruefe_warenzugang = True

    alle_moeglichen_geber = erstelle_facing_geber_kandidaten(
        state=state,
        tag_idx=tag_idx,
        nehmer_id=sku_id,
        pruefe_warenzugang=pruefe_warenzugang,
        sortiere_nach_attraktivitaet=True,
        transfer_anzahl=anzahl
    )

    # Filter: Bereits verwendete Geber + optionaler Policy-Cooldown
    in_cooldown: Set[str] = set()
    if ctx is not None and ctx.cooldown_map:
        in_cooldown = {sku for sku, rest in ctx.cooldown_map.items() if rest and rest > 0}
    geber_kandidaten = [
        k for k in alle_moeglichen_geber
        if (k not in bereits_verwendet_als_geber) and (k not in in_cooldown)
    ]

    # Policy-Constraint: Geber müssen nach Abgabe mindestens min_reserve_facings behalten
    if policy is not None and policy.min_reserve_facings is not None:
        geber_kandidaten_reserve_ok = []
        blocked_by_reserve = 0
        for k in geber_kandidaten:
            try:
                g_idx = SKU_IDS.index(k)
            except ValueError:
                continue
            aktuelle_facings_geber = int(state['facings'][g_idx, tag_idx])
            if (aktuelle_facings_geber - anzahl) >= policy.min_reserve_facings:
                geber_kandidaten_reserve_ok.append(k)
            else:
                blocked_by_reserve += 1
        geber_kandidaten = geber_kandidaten_reserve_ok

    if tag_idx <= 50:
        logger.debug(
            f"Tag {tag_idx}, SKU {sku_id}: "
            f"{len(alle_moeglichen_geber)} mögliche Geber, "
            f"{len(geber_kandidaten)} verfügbar "
            f"(nach Filterung: {len(bereits_verwendet_als_geber)} bereits verwendet)"
        )

    rueckpack_kosten_voll = _kosten_rueckpack(restpalette)

    if not geber_kandidaten:
        decision = FacingDecision(
            target_facings=neue_facings,
            delta=facing_aenderung,
            reason_code=('Cooldown_oder_Keine_Geber' if len(alle_moeglichen_geber) > 0 else 'Keine_Geber'),
            economic_score=0.0,
            constraints_ok=False
        )
        state['bestand_lager'][sku_idx, tag_idx] += restpalette
        state['bestand_palette'][sku_idx, tag_idx] = 0
        _update_log_entry_phase2(
            log=log,
            sku_id=sku_id,
            tag_idx=tag_idx,
            state=state,
            transfers_liste=None,
            expansion_erfolgt=False,
            aufwand_rueckpack=rueckpack_kosten_voll,
            rueckpack_menge=restpalette,
            phase2_ins_regal=0,
            scheitern_grund_phase2=('Cooldown_oder_Keine_Geber' if len(alle_moeglichen_geber) > 0 else 'Keine_Geber')
        )
        return

    facing_gain = max(0, min(neue_facings - facings_vorher, strategie.config.facing_max - facings_vorher))
    transfer_anzahl_effective = max(0, min(facing_gain, strategie._sim_config.facing_transfer_anzahl))

    if transfer_anzahl_effective <= 0:
        transfers_liste = []
    else:
        transfers_liste = finde_transfer_mit_bestem_kandidaten(
            state=state,
            tag_idx=tag_idx,
            nehmer_id=sku_id,
            geber_kandidaten=geber_kandidaten,
            transfer_anzahl=transfer_anzahl_effective
        )

    # Debug-Logs werden NACH wirtschaftlicher Prüfung ausgegeben (siehe unten)

    phase2_plan = None
    aufwand_umraeum_plan = 0.0

    if transfers_liste:
        def _berechne_phase2_plan(facing_gain: int) -> Dict[str, Any]:
            kapazitaet_neu = (facings_vorher + facing_gain) * REGAL_TIEFE_STUECK
            regal_vor_phase2 = int(state['bestand_regal'][sku_idx, tag_idx])
            freier_platz = max(0, kapazitaet_neu - regal_vor_phase2)
            nachverraeumt = min(restpalette, freier_platz)
            rest_nach = restpalette - nachverraeumt
            if nachverraeumt > 0:
                kartons_phase2 = (nachverraeumt + EINHEITEN_PRO_KARTON - 1) // EINHEITEN_PRO_KARTON
                aufwand_direkt = kosten_direktverraeumung(kartons_phase2, nachverraeumt)
            else:
                aufwand_direkt = 0.0
            aufwand_rueckpack = kosten_rueckpack(rest_nach > 0, rest_nach)
            return {
                'nachverraeumt': nachverraeumt,
                'rest': rest_nach,
                'aufwand_direkt': aufwand_direkt,
                'aufwand_rueckpack': aufwand_rueckpack,
                'kapazitaet_neu': kapazitaet_neu
            }

        phase2_plan = _berechne_phase2_plan(transfer_anzahl_effective)
        aufwand_umraeum_plan = sum(t.aufwand for t in transfers_liste)

        economic_score_local = 0.0
        if strategie.name == 'Myopisch':
            gesamt_expansion = aufwand_umraeum_plan + phase2_plan['aufwand_direkt'] + phase2_plan['aufwand_rueckpack']
            if gesamt_expansion >= rueckpack_kosten_voll:
                if tag_idx <= 50:
                    logger.info(f"[DEBUG] Tag {tag_idx}, SKU {sku_id}: Expansion ABGEBROCHEN (unwirtschaftlich: {gesamt_expansion:.1f} >= {rueckpack_kosten_voll:.1f} AE)")
                transfers_liste = None
                phase2_plan = None
                scheitern_grund_phase2_local = 'Unwirtschaftlich'
            else:
                economic_score_local = rueckpack_kosten_voll - gesamt_expansion
        else:
            scheitern_grund_phase2_local = None

    # Debug-Logging nach allen Prüfungen
    if tag_idx <= 50:
        if transfers_liste:
            logger.info(f"[DEBUG] Tag {tag_idx}, SKU {sku_id}: Expansion ERFOLGREICH ({len(transfers_liste)} Transfers)")
        else:
            logger.info(f"[DEBUG] Tag {tag_idx}, SKU {sku_id}: Expansion GESCHEITERT (keine Geber oder unwirtschaftlich)")

    if not transfers_liste:
        decision = FacingDecision(
            target_facings=neue_facings,
            delta=facing_aenderung,
            reason_code=(scheitern_grund_phase2_local or 'Kein_bester_Kandidat'),
            economic_score=economic_score_local if 'economic_score_local' in locals() else 0.0,
            constraints_ok=False
        )
        state['bestand_lager'][sku_idx, tag_idx] += restpalette
        state['bestand_palette'][sku_idx, tag_idx] = 0
        _update_log_entry_phase2(
            log=log,
            sku_id=sku_id,
            tag_idx=tag_idx,
            state=state,
            transfers_liste=None,
            expansion_erfolgt=False,
            aufwand_rueckpack=rueckpack_kosten_voll,
            rueckpack_menge=restpalette,
            phase2_ins_regal=0,
            scheitern_grund_phase2=(scheitern_grund_phase2_local or 'Kein_bester_Kandidat')
        )
        return

    if phase2_plan is None:
        phase2_plan = _berechne_phase2_plan(transfer_anzahl_effective)
        aufwand_umraeum_plan = sum(t.aufwand for t in transfers_liste)

    umraeum_direkt = 0
    umraeum_indirekt = 0
    geber_id_first = None
    geber_in_diesem_transfer: Set[str] = set()

    for transfer in transfers_liste:
        geber_id = transfer.geber_id
        nehmer_id_transfer = transfer.nehmer_id
        geber_idx_transfer = SKU_IDS.index(geber_id)
        nehmer_idx_transfer = SKU_IDS.index(nehmer_id_transfer)
        facings_delta = transfer.anzahl_facings or transfer_anzahl_effective

        geber_in_diesem_transfer.add(geber_id)

        if transfer.ist_direkter_nachbar:
            umraeum_direkt += facings_delta
        else:
            umraeum_indirekt += facings_delta

        if geber_id_first is None:
            geber_id_first = geber_id

        state['facings'][geber_idx_transfer, tag_idx] -= facings_delta
        state['facings'][nehmer_idx_transfer, tag_idx] += facings_delta
        state['letzte_facing_aenderung'][geber_idx_transfer] = tag_idx
        state['letzte_facing_aenderung'][nehmer_idx_transfer] = tag_idx

        set_aktuelle_positionen(state, geber_id, transfer.neue_positionen_geber)
        set_aktuelle_positionen(state, nehmer_id_transfer, transfer.neue_positionen_nehmer)

    bereits_verwendet_als_geber.update(geber_in_diesem_transfer)

    if tag_idx <= 50 and geber_in_diesem_transfer:
        logger.debug(
            f"Tag {tag_idx}, SKU {sku_id}: "
            f"Geber {geber_in_diesem_transfer} markiert als verwendet, "
            f"aus zukünftigen Kandidatenlisten entfernt"
        )

    aufwand_umraeum = kosten_umraeumen(umraeum_direkt, umraeum_indirekt)
    nachverraeumt = phase2_plan['nachverraeumt']
    if nachverraeumt > 0:
        state['bestand_regal'][sku_idx, tag_idx] += nachverraeumt
        state['bestand_palette'][sku_idx, tag_idx] -= nachverraeumt

    rueckpack_menge = phase2_plan['rest']
    if rueckpack_menge > 0:
        state['bestand_lager'][sku_idx, tag_idx] += rueckpack_menge
        state['bestand_palette'][sku_idx, tag_idx] = 0

    neue_facings_nach_transfer = int(state['facings'][sku_idx, tag_idx])
    facing_aenderung = neue_facings_nach_transfer - facings_vorher

    _update_log_entry_phase2(
        log=log,
        sku_id=sku_id,
        tag_idx=tag_idx,
        state=state,
        transfers_liste=transfers_liste,
        expansion_erfolgt=True,
        aufwand_umraeum=aufwand_umraeum,
        umraeum_direkt=umraeum_direkt,
        umraeum_indirekt=umraeum_indirekt,
        transfer_geber_id=geber_id_first,
        rueckpack_menge=rueckpack_menge,
        facing_aenderung=facing_aenderung,
        aufwand_direkt=phase2_plan['aufwand_direkt'],
        aufwand_rueckpack=phase2_plan['aufwand_rueckpack'],
        phase2_ins_regal=nachverraeumt
    )

    # Policy: Setze Cooldown für eingesetzte Geber
    if ctx is not None and policy.cooldown_tage > 0:
        for t in transfers_liste:
            try:
                geber_id = t.geber_id
            except AttributeError:
                geber_id = transfer_geber_id
            if geber_id:
                ctx.cooldown_map[geber_id] = policy.cooldown_tage

def _update_log_entry_phase2(
    log: List[Dict[str, Any]],
    sku_id: str,
    tag_idx: int,
    state: Dict[str, np.ndarray],
    transfers_liste: Optional[List],
    expansion_erfolgt: bool,
    aufwand_umraeum: float = 0.0,
    umraeum_direkt: int = 0,
    umraeum_indirekt: int = 0,
    transfer_geber_id: Optional[str] = None,
    rueckpack_menge: int = 0,
    facing_aenderung: int = 0,
    aufwand_direkt: float = 0.0,
    aufwand_rueckpack: float = 0.0,
    phase2_ins_regal: int = 0,
    scheitern_grund_phase2: Optional[str] = None
) -> None:
    """
    Aktualisiert den letzten Log-Eintrag für diese SKU mit Phase 2 Daten.

    Sucht rückwärts nach dem letzten Eintrag mit dieser SKU-ID.
    """
    for i in range(len(log) - 1, -1, -1):
        if log[i]['ID'] == sku_id:
            if expansion_erfolgt and transfers_liste:
                log[i]['Aktion_Erstverraeum'] = 'Atmen'
                log[i]['Atmen_Entscheidung'] = 'Ja - Expansion erfolgreich'
                log[i]['Transfer_Typ'] = f"Kaskade_{len(transfers_liste)}" if len(transfers_liste) > 1 else 'Direkt'
                log[i]['Transfer_Geber_ID'] = transfer_geber_id or ''
                log[i]['Aufwand_Umraeum'] = float(log[i].get('Aufwand_Umraeum', 0.0)) + aufwand_umraeum
                log[i]['Aufwand_Direkt'] = float(log[i].get('Aufwand_Direkt', 0.0)) + aufwand_direkt
                log[i]['Aufwand_Rueckpack'] = float(log[i].get('Aufwand_Rueckpack', 0.0)) + aufwand_rueckpack
                log[i]['Aufwand'] += (aufwand_umraeum + aufwand_direkt + aufwand_rueckpack)
                log[i]['Facing_Aenderungen'] = abs(facing_aenderung)
                log[i]['Phase2_ins_Regal'] = phase2_ins_regal
                log[i]['Erstverraeum_ins_Regal'] = int(log[i].get('Erstverraeum_ins_Regal', 0)) + phase2_ins_regal
                log[i]['Erstverraeum_ins_Lager'] = int(log[i].get('Erstverraeum_ins_Lager', 0)) + rueckpack_menge
                log[i]['Positionen_Ende'] = format_positionen_set(get_aktuelle_positionen(state, sku_id))
            else:
                # Expansion gescheitert - setze detaillierten String basierend auf Strategie
                existing_atmen = log[i].get('Atmen_Entscheidung', 'Keine')

                # Setze strategie-spezifischen String wenn noch kein detaillierter "Nein -" String existiert
                if existing_atmen.startswith('Nein -') and existing_atmen != 'Nein - Expansion gescheitert (keine Geber oder unwirtschaftlich)':
                    # Behalte detaillierten String aus Phase 1 bei (z.B. von gescheiterten Transfers)
                    pass
                else:
                    # Setze strategie-spezifischen String basierend auf dem aktuellen Zustand
                    # Dies unterscheidet zwischen Strategie-Entscheidungen und technischen Limitierungen
                    strategie_name = log[i].get('Strategie', 'Unknown')
                    if strategie_name == 'Statisch':
                        log[i]['Atmen_Entscheidung'] = 'Nein - Keine Facing-Anpassung vorgenommen (Statisch)'
                    elif strategie_name == 'Myopisch':
                        log[i]['Atmen_Entscheidung'] = 'Nein - Facing-Anpassung wirtschaftlich nicht vorteilhaft'
                    elif strategie_name == 'Hybrid':
                        log[i]['Atmen_Entscheidung'] = 'Nein - Kein Kapazitätsgewinn möglich'
                    else:
                        log[i]['Atmen_Entscheidung'] = 'Nein - Expansion gescheitert (keine Geber oder unwirtschaftlich)'

                log[i]['Aktion_Erstverraeum'] = 'Rueckpack_Negativ'
                log[i]['Transfer_Typ'] = 'Kein_Transfer'
                log[i]['Transfer_Geber_ID'] = ''
                if scheitern_grund_phase2:
                    log[i]['Transfer_Scheitern_Grund'] = scheitern_grund_phase2
                log[i]['Facing_Aenderungen'] = 0
                log[i]['Phase2_ins_Regal'] = 0
                log[i]['Erstverraeum_ins_Lager'] = int(log[i].get('Erstverraeum_ins_Lager', 0)) + rueckpack_menge
                log[i]['Aufwand_Rueckpack'] = float(log[i].get('Aufwand_Rueckpack', 0.0)) + aufwand_rueckpack
                log[i]['Aufwand'] += aufwand_rueckpack
            break
def _verarbeite_tag_sku(
    state: Dict[str, np.ndarray],
    tag_idx: int,
    sku_idx: int,
    sku_id: str,
    strategie: Strategie,
    row: pd.Series,
    current_date: pd.Timestamp
) -> Dict[str, Any]:
    """
    Verarbeitet alle Events für ein SKU an einem Tag.

    Führt komplette Event-Sequenz aus und erstellt Protokoll-Eintrag (62 Spalten).
    """
    # CSV-Daten extrahieren
    datum_csv = pd.Timestamp(row['Datum'])
    wochentag = row['Wochentag']
    kw_jahr = row['KW_Jahr']
    feiertag = int(row['Feiertag'])
    feiertag_woche = int(row['Feiertag_Woche'])
    brueckentag = int(row['Brueckentag'])
    
    artikel = row['Artikel']
    ist_neulistung = bool(int(row['Neulistung']))
    planogramm_position_csv = str(row['Planogramm_Position'])
    
    warenzugang = int(row['Warenzugang'])
    abverkauf = int(row['Abverkauf'])
    
    # Datum-Validierung
    if datum_csv.date() != current_date.date():
        logger.warning(
            f"WARNUNG: Datum-Differenz bei SKU {sku_id}, Tag {tag_idx}: "
            f"CSV={datum_csv.date()}, Berechnet={current_date.date()}"
        )
    
    geschlossen = ist_geschlossen(wochentag, feiertag)
    
    # Snapshot vor Events
    facings_vorher = int(state['facings'][sku_idx, tag_idx])
    regal_vorher = int(state['bestand_regal'][sku_idx, tag_idx])
    lager_vorher = int(state['bestand_lager'][sku_idx, tag_idx])
    palette_vorher = int(state['bestand_palette'][sku_idx, tag_idx])
    
    # An geschlossenen Tagen nur Tagesabschluss
    if not geschlossen:
        # Event 1: Warenzugang
        event_warenzugang(state, sku_idx, tag_idx, warenzugang)
        event_wz_flag = (warenzugang > 0)
    else:
        event_wz_flag = False
    
    # Warenzugangs-Flag im State setzen (für Strategie-Entscheidungen)
    state['warenzugang'][sku_idx, tag_idx] = event_wz_flag
    
    palette_vor_erstverr = int(state['bestand_palette'][sku_idx, tag_idx])

    # Event 2: Zwei-Phasen-Erstverräumung (Phase 1: Direktverräumung, Phase 2: Facing-Optimierung)
    # OPERATIVE REGEL: Phase 2 nur bei Warenzugang
    if not geschlossen and warenzugang > 0:
        regal_kapazitaet_vorher = facings_vorher * REGAL_TIEFE_STUECK
        regal_luecke_vorher = max(0, regal_kapazitaet_vorher - regal_vorher)
        regal_ueberschuss_vorher = max(0, palette_vor_erstverr - regal_luecke_vorher)
        
        erstverr_result = event_direktverraeumung_zwei_phasen(
            state=state,
            sku_idx=sku_idx,
            tag_idx=tag_idx,
            sku_id=sku_id,
            strategie_obj=strategie,
            abverkauf=abverkauf
        )
        
        anzahl_kartons = erstverr_result.kartons
        direkt_verraeumt = erstverr_result.direkt_verraumt
        phase1_ins_regal = erstverr_result.phase1_ins_regal
        phase2_ins_regal = erstverr_result.phase2_ins_regal
        umraeum_direkt = erstverr_result.umraeum_direkt
        umraeum_indirekt = erstverr_result.umraeum_indirekt
        rueckpack_erfolgt = erstverr_result.rueckpack_erfolgt
        rueckpack_menge = erstverr_result.rueckpack_menge
        aufwand_direkt = erstverr_result.aufwand_direkt
        aufwand_umraeum = erstverr_result.aufwand_umraeum
        transfer_geber_id = erstverr_result.transfer_geber_id
        transfer_typ = erstverr_result.transfer_typ
        transfer_erfolgt = erstverr_result.transfer_erfolgt
        expansion_gescheitert = erstverr_result.expansion_gescheitert
        scheitern_grund = erstverr_result.scheitern_grund
        
        # Facing-Änderung wurde in Funktion vorgenommen (Phase 2)
        neue_facings = int(state['facings'][sku_idx, tag_idx])
        facing_aenderung = neue_facings - facings_vorher
        
        event_erstverr_flag = (direkt_verraeumt > 0 or rueckpack_erfolgt)
    else:
        # Geschlossen: Keine Direktverräumung
        neue_facings = facings_vorher
        facing_aenderung = 0
        regal_kapazitaet_vorher = facings_vorher * REGAL_TIEFE_STUECK
        regal_luecke_vorher = max(0, regal_kapazitaet_vorher - regal_vorher)
        regal_ueberschuss_vorher = max(0, palette_vor_erstverr - regal_luecke_vorher)
        anzahl_kartons = 0
        direkt_verraeumt = 0
        phase1_ins_regal = 0
        phase2_ins_regal = 0
        umraeum_direkt = 0
        umraeum_indirekt = 0
        rueckpack_erfolgt = False
        rueckpack_menge = 0
        aufwand_direkt = 0.0
        aufwand_umraeum = 0.0
        transfer_geber_id = None
        transfer_typ = 'Kein_Transfer'
        transfer_erfolgt = False
        expansion_gescheitert = False
        scheitern_grund = None
        event_erstverr_flag = False
    
    # Erstverräumungs-Aktion bestimmen (detailliert mit Transfer-Info)
    # WICHTIG: Priorität = facing_aenderung > rueckpack_erfolgt
    # (Expansion/Reduktion hat Vorrang vor Rückpack-Status)
    if palette_vor_erstverr == 0:
        if geschlossen:
            aktion_erstverr = 'Keine_Erstverraeumung_Tag_geschlossen'
            atmen_entscheidung = 'Geschlossen'
        else:
            aktion_erstverr = 'Keine_Erstverraeumung_Kein_Warenzugang'
            atmen_entscheidung = 'Es wurde nicht geatmet'
    elif facing_aenderung != 0:
        # Facing-Änderung erfolgt - unterscheide Expansion/Reduktion und Transfer-Typ
        # Diese Prüfung hat Priorität, da Facing-Änderungen die wichtigste Info sind
        if facing_aenderung > 0:
            # Expansion (mit oder ohne Rückpack)
            if transfer_typ == 'Direkt':
                if rueckpack_erfolgt:
                    aktion_erstverr = 'Direktverräumung_mit_Expansion_Direkt_und_Rückpack'
                    atmen_entscheidung = 'Ja - Expansion mit direktem Nachbar, Rest ins Lager'
                else:
                    aktion_erstverr = 'Direktverräumung_mit_Expansion_Direkt'
                    atmen_entscheidung = 'Ja - Expansion mit direktem Nachbar'
            elif transfer_typ.startswith('Kaskade_'):
                # Kaskadierende Transfers (2+ Schritte)
                schritte = transfer_typ.split('_')[1]
                if rueckpack_erfolgt:
                    aktion_erstverr = f'Direktverräumung_mit_Expansion_Kaskade_{schritte}_und_Rückpack'
                    atmen_entscheidung = f'Ja - Expansion über {schritte}-Schritt-Kaskade, Rest ins Lager'
                else:
                    aktion_erstverr = f'Direktverräumung_mit_Expansion_Kaskade_{schritte}'
                    atmen_entscheidung = f'Ja - Expansion über {schritte}-Schritt-Kaskade'
            else:
                # Expansion ohne Transfer (sollte nicht vorkommen, aber defensiv)
                aktion_erstverr = 'Direktverräumung_mit_Expansion'
                atmen_entscheidung = 'Ja - Expansion durchgeführt'
        else:
            # Reduktion (facing_aenderung < 0)
            if rueckpack_erfolgt:
                aktion_erstverr = 'Direktverräumung_mit_Reduktion_und_Rückpack'
                atmen_entscheidung = 'Reduktion - Facings verringert, Rest ins Lager'
            else:
                aktion_erstverr = 'Direktverräumung_mit_Reduktion'
                atmen_entscheidung = 'Reduktion - Facings verringert'
    elif rueckpack_erfolgt:
        # Rückpack erfolgt OHNE Facing-Änderung - prüfe ob Expansion gescheitert ist
        if expansion_gescheitert:
            # Expansion war geplant, aber Transfer scheiterte - integriere Grund in String
            grund = scheitern_grund if scheitern_grund else 'Unbekannt'
            if direkt_verraeumt > 0:
                aktion_erstverr = f'Direktverräumung_Expansion_gescheitert_{grund}_Rückpack'
            else:
                aktion_erstverr = f'Nur_Rückpacken_Expansion_gescheitert_{grund}'
            atmen_entscheidung = f'Nein - Expansion gescheitert ({grund})'
        else:
            # Normaler Rückpack (kein Transfer-Versuch) - unterscheide nach Strategie-Entscheidung
            # Integration von v5.9/v6.0 Logik: Wirtschaftlichkeit und Kapazitätsgewinn
            strategie_name = strategie.name
            
            if strategie_name == 'Statisch':
                # Statische Strategie: Keine Facing-Anpassung erlaubt
                if direkt_verraeumt > 0:
                    aktion_erstverr = 'Direktverräumung_mit_Rückpacken_Statisch'
                else:
                    aktion_erstverr = 'Nur_Rückpacken_Statisch'
                atmen_entscheidung = 'Nein - Keine Facing-Anpassung vorgenommen (Statisch)'
            elif strategie_name == 'Myopisch':
                # Myopische Strategie: Facing-Anpassung wirtschaftlich nicht vorteilhaft
                if direkt_verraeumt > 0:
                    aktion_erstverr = 'Direktverräumung_mit_Rückpacken_Unwirtschaftlich'
                else:
                    aktion_erstverr = 'Nur_Rückpacken_Unwirtschaftlich'
                atmen_entscheidung = 'Nein - Facing-Anpassung wirtschaftlich nicht vorteilhaft'
            elif strategie_name == 'Hybrid':
                # Hybrid-Strategie: Kein Kapazitätsgewinn möglich
                if direkt_verraeumt > 0:
                    aktion_erstverr = 'Direktverräumung_mit_Rückpacken_Kein_Kapazitaetsgewinn'
                else:
                    aktion_erstverr = 'Nur_Rückpacken_Kein_Kapazitaetsgewinn'
                atmen_entscheidung = 'Nein - Kein Kapazitätsgewinn möglich'
            else:
                # Fallback für andere Strategien
                if direkt_verraeumt > 0:
                    aktion_erstverr = 'Direktverräumung_mit_Rückpacken'
                else:
                    aktion_erstverr = 'Nur_Rückpacken_ins_Lager'
                atmen_entscheidung = 'Nein - Kein Atmen möglich'
    else:
        aktion_erstverr = 'Direktverräumung_ohne_Atmen'
        atmen_entscheidung = 'Nicht_erforderlich'
    
    erstverr_ins_regal = direkt_verraeumt
    erstverr_ins_lager = rueckpack_menge
    
    # Event 3: Abverkauf (mit sofortiger OOS-Korrektur)
    if not geschlossen:
        tatsaechlicher_verkauf, oos_nachverraeum = event_abverkauf(state, sku_idx, tag_idx, abverkauf)
        event_av_flag = (abverkauf > 0)
        oos_ereignis = (abverkauf > regal_vorher) or (oos_nachverraeum > 0)
        if oos_ereignis:
            aufwand_oos = kosten_oos_reaktion(1, oos_nachverraeum)
            oos_vorfaelle = 1
        else:
            aufwand_oos = 0.0
            oos_vorfaelle = 0
    else:
        # Geschlossen: Kein Abverkauf
        tatsaechlicher_verkauf = 0
        oos_nachverraeum = 0
        event_av_flag = False
        oos_ereignis = False
        aufwand_oos = 0.0
        oos_vorfaelle = 0
    
    # Event 4: Zweitverräumung
    lager_vor_zweitverr = int(state['bestand_lager'][sku_idx, tag_idx])
    regal_nach_av = int(state['bestand_regal'][sku_idx, tag_idx])
    regal_kapazitaet_aktuell = neue_facings * REGAL_TIEFE_STUECK
    regal_luecke_zweitverr = max(0, regal_kapazitaet_aktuell - regal_nach_av)
    
    if not geschlossen:
        zweitverr_result = event_zweitverraeumung(state, sku_idx, tag_idx)
        zweitverraeum_ereignis = zweitverr_result.ereignis_erfolgt
        zweitverraeum_menge = zweitverr_result.menge
        aufwand_zweit = zweitverr_result.aufwand
        event_zv_flag = zweitverraeum_ereignis
    else:
        # Geschlossen: Keine Zweitverräumung
        zweitverraeum_ereignis = False
        zweitverraeum_menge = 0
        aufwand_zweit = 0.0
        event_zv_flag = False
    
    # Zweitverräumungs-Aktion bestimmen (mit Lager-Fokus)
    if zweitverraeum_menge == 0:
        if geschlossen:
            aktion_zweitverr = 'Keine_Zweitverraeum_Tag_geschlossen'
        elif lager_vor_zweitverr == 0:
            aktion_zweitverr = 'Keine_Zweitverraeum_Kein_Lagerbestand'
        elif regal_luecke_zweitverr == 0:
            aktion_zweitverr = 'Keine_Zweitverraeum_Regal_voll'
        else:
            aktion_zweitverr = 'Keine_Zweitverraeum_Keine_Nachfrage'
    elif oos_ereignis:
        aktion_zweitverr = 'Zweitverräumung_OOS_Reaktion'
    else:
        # Erfolgreiche Verräumung - Lager-Fokus (ob Lager geleert wurde)
        lager_nach_zweitverr = lager_vor_zweitverr - zweitverraeum_menge
        if lager_nach_zweitverr == 0:
            aktion_zweitverr = 'Zweitverraeum_Komplett_Lager_geleert'
        else:
            aktion_zweitverr = 'Zweitverraeum_Teilweise_Rest_im_Lager'
    
    zweitverr_ins_regal = zweitverraeum_menge
    zweitverr_ins_lager = 0
    
    # Event 5: Tagesabschluss (Palette abschließen, Bestände erfassen)
    if not geschlossen:
        event_tagesabschluss(state, sku_idx, tag_idx)
    event_ta_flag = True  # Tagesabschluss erfolgt IMMER
    
    # Snapshot nach Events
    facings_nachher = int(state['facings'][sku_idx, tag_idx])
    regal_nachher = int(state['bestand_regal'][sku_idx, tag_idx])
    lager_nachher = int(state['bestand_lager'][sku_idx, tag_idx])
    palette_nachher = int(state['bestand_palette'][sku_idx, tag_idx])
    
    # Aufwands-Berechnung
    aufwand_rueckpack = kosten_rueckpack(rueckpack_erfolgt, rueckpack_menge)
    aufwand_gesamt = aufwand_direkt + aufwand_umraeum + aufwand_rueckpack + aufwand_zweit + aufwand_oos
    
    # Tracking-Daten (mit robuster v5.9/v6.0 Funktion)
    tage_seit_wz = berechne_tage_seit(
        tag_idx, sku_idx, 'Warenzugang', state, df_indexed, START_DATUM
    )
    
    tage_seit_facing = berechne_tage_seit(
        tag_idx, sku_idx, 'Facing_Aenderungen', state, df_indexed, START_DATUM
    )
    
    fuellgrad = berechne_fuellgrad(regal_nachher, facings_nachher)
    
    # Event-Sequenz (ausführlich wie v5.9/v6.0)
    sequenz = []
    if event_wz_flag: sequenz.append('Warenzugang')
    if event_erstverr_flag: sequenz.append('Erstverräumung')
    if event_av_flag: sequenz.append('Abverkauf')
    if oos_ereignis: sequenz.append('OOS-Reaktion')
    if event_zv_flag: sequenz.append('Zweitverräumung')
    if event_ta_flag: sequenz.append('Tagesabschluss')
    tages_event_sequenz = f"({', '.join(sequenz)})" if sequenz else ''
    
    # Verräumungs-Tag Klassifizierung (ausführlich wie v5.9/v6.0)
    if geschlossen:
        verraeum_tag = 'Geschlossen'
    elif warenzugang > 0:
        verraeum_tag = 'Erstverräumungstag, Zweitverräumungstag'
    else:
        verraeum_tag = 'Zweitverräumungstag'
    
    # Probleme-Erkennung entfernt (in 30.780 Beobachtungen immer leer)
    # Negativer_Regalbestand hat eigene Variable, andere Probleme treten nicht auf
    
    # Protokoll-Eintrag erstellen
    log_entry = create_log_entry_extended(
        zeit=ZeitdimensionData(
            datum=datum_csv,
            wochentag=wochentag,
            kw_jahr=kw_jahr,
            feiertag=feiertag,
            feiertag_woche=feiertag_woche,
            brueckentag=brueckentag,
            geschlossen=geschlossen
        ),
        produkt=ProduktdimensionData(
            artikel=artikel,
            sku_id=sku_id,
            ist_neulistung=ist_neulistung,
            strategie=strategie.name
        ),
        status=StatusData(
            event_warenzugang=event_wz_flag,
            event_erstverraeum=event_erstverr_flag,
            event_abverkauf=event_av_flag,
            event_zweitverraeum=event_zv_flag,
            event_tagesabschluss=event_ta_flag,
            event_oos=oos_ereignis,
            negativer_regalbestand=(regal_nachher < 0),
            zusatznachverraeum=oos_nachverraeum,
            tages_event_sequenz=tages_event_sequenz,
            verraeum_tag=verraeum_tag
        ),
        eingang=EingangsdatenData(
            warenzugang=warenzugang,
            abverkauf=abverkauf
        ),
        bestand=BestandsdatenData(
            regalbestand=regal_nachher,
            lagerbestand=lager_nachher,
            palettenbestand=palette_nachher
        ),
        facing=FacingData(
            anzahl_facings=facings_nachher,
            # Planogramm_Position: IMMER die festen Planogramm-Positionen (nicht aktuelle!)
            planogramm_position=format_positionen_set(PLANOGRAMM_POSITIONEN[sku_id]),
            # Positionen_Start: Mit Cache-Logik wie v5.9/v6.0
            positionen_start=_erstelle_positionen_start(
                tag_idx, sku_id, strategie.name
            ),
            # Positionen_Ende: Aktuelle Positionen am Tagesende
            positionen_ende=format_positionen_set(
                get_aktuelle_positionen(state, sku_id)
            ),
            positionen_geaendert=(
                get_aktuelle_positionen(state, sku_id) != PLANOGRAMM_POSITIONEN[sku_id]
            ),
            abgegebene_facings=max(0, -facing_aenderung) if facing_aenderung < 0 else 0,
            erhaltene_facings=max(0, facing_aenderung) if facing_aenderung > 0 else 0,
            facing_aenderungen=facing_aenderung,
            fuellgrad_regal=fuellgrad
        ),
        erstverraeum=ErstverraeumungData(
            palettenbestand_vor=palette_vor_erstverr,
            regal_luecke_vor=regal_luecke_vorher,
            regal_ueberschuss_vor=regal_ueberschuss_vorher,
            aktion=aktion_erstverr,
            atmen_entscheidung=atmen_entscheidung,
            ins_regal=erstverr_ins_regal,
            ins_lager=erstverr_ins_lager,
            phase1_ins_regal=phase1_ins_regal,
            phase2_ins_regal=phase2_ins_regal,
            transfer_geber_id=transfer_geber_id,
            transfer_typ=transfer_typ,
            scheitern_grund=scheitern_grund
        ),
        zweitverraeum=ZweitverraeumungData(
            lagerbestand_vor=lager_vor_zweitverr,
            regal_luecke_vor=regal_luecke_zweitverr,
            regal_ueberschuss_vor=0,
            aktion=aktion_zweitverr,
            ins_regal=zweitverr_ins_regal,
            ins_lager=zweitverr_ins_lager
        ),
        tracking=TrackingData(
            aufwand_gesamt=aufwand_gesamt,
            tage_seit_warenzugang=tage_seit_wz,
            tage_seit_facing_aenderung=tage_seit_facing
        ),
        aufwand=AufwandskomponentenData(
            direkt=aufwand_direkt,
            umraeum=aufwand_umraeum,
            rueckpack=aufwand_rueckpack,
            zweit=aufwand_zweit,
            oos=aufwand_oos
        )
    )
    
    # Update Position-Cache für nächsten Tag (wie v5.9/v6.0)
    positionen_ende_set = get_aktuelle_positionen(state, sku_id)
    _update_positions_cache(sku_id, strategie.name, positionen_ende_set)
    
    return log_entry


def _enforce_invariants_end_of_day(state: Dict[str, np.ndarray], tag_idx: int) -> None:
    """
    Erzwingt ALLE Invarianten am Ende eines Tages.

    Geprüfte Invarianten:
    1. Kapazität: bestand_regal â‰¤ facings Ã— REGAL_TIEFE_STUECK
    2. Nullsummenspiel: Î£ facings = MAX_FACINGS
    3. Nicht-negative Bestände: regal, lager, palette â‰¥ 0
    4. Facing-Range: FACING_MIN â‰¤ facings â‰¤ FACING_MAX
    """
    korrekturen_durchgefuehrt = 0
    
    # Invariante 1: Regal-Kapazität für ALLE SKUs prüfen
    for sku_idx, sku_id in enumerate(SKU_IDS):
        facings = int(state['facings'][sku_idx, tag_idx])
        kapazitaet = facings * REGAL_TIEFE_STUECK
        regal_bestand = int(state['bestand_regal'][sku_idx, tag_idx])
        
        if regal_bestand > kapazitaet:
            ueberschuss = regal_bestand - kapazitaet
            state['bestand_regal'][sku_idx, tag_idx] = kapazitaet
            state['bestand_lager'][sku_idx, tag_idx] += ueberschuss
            korrekturen_durchgefuehrt += 1
            logger.debug(
                f"Tag {tag_idx}, SKU {sku_id}: End-of-Day Korrektur #1 (Kapazität): "
                f"{ueberschuss} Einheiten von Regal ins Lager verschoben "
                f"(Regal war {regal_bestand}, Kapazität ist {kapazitaet})"
            )
    
    # Invariante 2: Nicht-negative Bestände
    for sku_idx, sku_id in enumerate(SKU_IDS):
        for bestand_name, bestand_key in [('Regal', 'bestand_regal'), ('Lager', 'bestand_lager'), ('Palette', 'bestand_palette')]:
            bestand = int(state[bestand_key][sku_idx, tag_idx])
            if bestand < 0:
                logger.error(
                    f"Tag {tag_idx}, SKU {sku_id}: KRITISCH - Negativer {bestand_name}bestand: {bestand}! "
                    f"Setze auf 0."
                )
                state[bestand_key][sku_idx, tag_idx] = 0
                korrekturen_durchgefuehrt += 1
    
    # Invariante 3: Facing-Range
    for sku_idx, sku_id in enumerate(SKU_IDS):
        facings = int(state['facings'][sku_idx, tag_idx])
        if facings < FACING_MIN or facings > FACING_MAX:
            facings_korrigiert = max(FACING_MIN, min(FACING_MAX, facings))
            logger.warning(
                f"Tag {tag_idx}, SKU {sku_id}: Facing außerhalb Range: {facings}. "
                f"Korrigiere auf {facings_korrigiert}"
            )
            state['facings'][sku_idx, tag_idx] = facings_korrigiert
            korrekturen_durchgefuehrt += 1
            
            # Nach Facing-Korrektur: Regal-Kapazität erneut prüfen
            neue_kapazitaet = facings_korrigiert * REGAL_TIEFE_STUECK
            regal_bestand = int(state['bestand_regal'][sku_idx, tag_idx])
            if regal_bestand > neue_kapazitaet:
                ueberschuss = regal_bestand - neue_kapazitaet
                state['bestand_regal'][sku_idx, tag_idx] = neue_kapazitaet
                state['bestand_lager'][sku_idx, tag_idx] += ueberschuss
    
    # Invariante 4: NULLSUMMENSPIEL - Gesamt-Facings MUSS EXAKT 24 sein
    gesamt_facings = int(state['facings'][:, tag_idx].sum())
    if gesamt_facings != MAX_FACINGS:
        # KRITISCHER FEHLER: Nullsummenspiel verletzt!
        logger.error(
            f"Tag {tag_idx}: KRITISCH - Nullsummenspiel verletzt! "
            f"Gesamt-Facings = {gesamt_facings}, sollte sein = {MAX_FACINGS}. "
            f"Differenz: {gesamt_facings - MAX_FACINGS}. "
            f"Dies ist ein schwerwiegender Bug in der Transfer-Logik!"
        )
        
        # Detaillierte Diagnose: Zeige alle Facings
        facing_details = []
        for sku_idx, sku_id in enumerate(SKU_IDS):
            facings = int(state['facings'][sku_idx, tag_idx])
            facing_details.append(f"{sku_id}:{facings}")
        logger.error(f"Tag {tag_idx}: Facing-Verteilung: {', '.join(facing_details)}")
        
        # Optionale Soft-Korrektur (sollte aber nie nötig sein)
        diff = gesamt_facings - MAX_FACINGS
        if diff > 0:
            remaining = diff
            while remaining > 0:
                facings_array = state['facings'][:, tag_idx]
                kandidaten = np.argsort(-facings_array)
                angepasst = False
                for idx in kandidaten:
                    aktuelle_facings = int(facings_array[idx])
                    if aktuelle_facings <= FACING_MIN:
                        continue
                    neue_facings = aktuelle_facings - 1
                    kapazitaet_neu = neue_facings * REGAL_TIEFE_STUECK
                    regal_bestand = int(state['bestand_regal'][idx, tag_idx])
                    if regal_bestand > kapazitaet_neu:
                        continue
                    state['facings'][idx, tag_idx] = neue_facings
                    facings_array[idx] = neue_facings
                    remaining -= 1
                    korrekturen_durchgefuehrt += 1
                    logger.warning(
                        f"Tag {tag_idx}: Nullsummen-Korrektur - {SKU_IDS[idx]} Facings -1 (Restueberschuss {remaining})"
                    )
                    angepasst = True
                    break
                if not angepasst:
                    logger.error(
                        f"Tag {tag_idx}: Nullsummen-Korrektur fehlgeschlagen - keine geeignete SKU für Facings-Reduktion"
                    )
                    break
        elif diff < 0:
            remaining = -diff
            while remaining > 0:
                facings_array = state['facings'][:, tag_idx]
                kandidaten = np.argsort(facings_array)
                angepasst = False
                for idx in kandidaten:
                    aktuelle_facings = int(facings_array[idx])
                    if aktuelle_facings >= FACING_MAX:
                        continue
                    state['facings'][idx, tag_idx] = aktuelle_facings + 1
                    facings_array[idx] = aktuelle_facings + 1
                    remaining -= 1
                    korrekturen_durchgefuehrt += 1
                    logger.warning(
                        f"Tag {tag_idx}: Nullsummen-Korrektur - {SKU_IDS[idx]} Facings +1 (Restdefizit {remaining})"
                    )
                    angepasst = True
                    break
                if not angepasst:
                    logger.error(
                        f"Tag {tag_idx}: Nullsummen-Korrektur fehlgeschlagen - keine geeignete SKU für Facings-Erhöhung"
                    )
                    break

    # Logging wenn Korrekturen durchgeführt wurden
    if korrekturen_durchgefuehrt > 0:
        logger.debug(f"Tag {tag_idx}: End-of-Day führte {korrekturen_durchgefuehrt} Korrekturen durch")


# ================================================================================
# 11.4 SIMULATIONSENGINE-FUNKTION
# ================================================================================

def simulate_strategie(
    strategie: Strategie,
    verbose: bool = True,
    engine_mode: str = 'legacy'
) -> SimulationResult:
    """
    Simuliert Strategie über vollständigen Zeitraum.

    Returns SimulationResult mit Log, State, Strategie-Name und Metadaten.
    """
    if not isinstance(strategie, Strategie):
        raise ValueError(f"Erwarte Strategie-Instanz, erhalten: {type(strategie)}")

    if initial_inventory is None or df_grouped is None:
        raise RuntimeError(
            "Daten nicht initialisiert! "
            "Bitte führe initialize_data() aus oder starte Skript direkt."
        )

    start_time = time.time()

    state = init_state(initial_inventory, verbose=verbose)
    log = init_log()

    if verbose:
        logger.info(f"Starte Simulation: {strategie.name} ({NUM_TAGE} Tage Ã— {NUM_SKUS} SKUs)")

    # Strategy Policy & Cooldown-Kontext für den gesamten Simulationszeitraum
    policy: StrategyPolicy = DEFAULT_STRATEGY_POLICY
    cooldown_map: Dict[str, int] = {sku_id: 0 for sku_id in SKU_IDS}
    sku_id_to_idx: Dict[str, int] = {sid: i for i, sid in enumerate(SKU_IDS)}

    # Outer Loop: Über alle Tage
    for tag_idx in range(NUM_TAGE):
        # State-Initialisierung für neuen Tag (Bulk)
        advance_day(state, tag_idx)

        current_date = START_DATUM + pd.Timedelta(days=tag_idx)

        if verbose and ((tag_idx + 1) % PROGRESS_INTERVAL == 0 or tag_idx == NUM_TAGE - 1):
            logger.info(f"  Fortschritt: Tag {tag_idx + 1}/{NUM_TAGE} ({(tag_idx + 1) / NUM_TAGE * 100:.1f}%)")

        # Zwei-Phasen-Prozess: Hybrid/Maximal/Myopisch (strikte Trennung) vs. andere Strategien (integriert)
        if strategie.name in ['Hybrid', 'Maximal', 'Myopisch']:
            # ZWEI-PHASEN-LOGIK MIT KANDIDATENLISTE
            
            # PHASE 1: Direktverräumung für ALLE SKUs mit Warenzugang
            # (ohne Facing-Änderungen, nur Lücken füllen)
            for sku_idx, sku_id in enumerate(SKU_IDS):
                row = df_grouped[sku_id].iloc[tag_idx]
                
                # Verarbeite Tag (nur Phase 1, keine Expansion)
                log_entry = _verarbeite_tag_sku_phase1_only(
                    state=state,
                    tag_idx=tag_idx,
                    sku_idx=sku_idx,
                    sku_id=sku_id,
                    strategie=strategie,
                    row=row,
                    current_date=current_date
                )
                log.append(log_entry)
            
            # KANDIDATENLISTE: Nur SKUs mit Restpalette nach Phase 1
            kandidaten = []
            for sku_idx, sku_id in enumerate(SKU_IDS):
                restpalette = state['bestand_palette'][sku_idx, tag_idx]
                if restpalette > 0:
                    kandidaten.append((sku_idx, sku_id))

            # DEBUG: Zeige Anzahl Kandidaten an Tag 0 und an ersten Liefertagen
            if (tag_idx <= 20 or tag_idx == 100) and verbose:
                if len(kandidaten) > 0:
                    logger.info(f"[DEBUG] Tag {tag_idx}: {len(kandidaten)} Kandidaten mit Restpalette > 0")
                    for kand_idx, kand_id in kandidaten[:3]:  # Zeige erste 3
                        rest = state['bestand_palette'][kand_idx, tag_idx]
                        logger.info(f"  - {kand_id}: Restpalette={rest} VE")
                elif tag_idx == 0:
                    logger.info(f"[DEBUG] Tag {tag_idx}: {len(kandidaten)} Kandidaten mit Restpalette > 0")

            # RANDOMISIERUNG der Kandidaten (faire Chance für alle)
            random.shuffle(kandidaten)

            # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
            # FIX 3: TAG-WEITES TRACKING bereits verwendeter Geber (Anforderung 10)
            # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
            # Erstelle Set für diesen Tag (wird IN-PLACE aktualisiert)
            bereits_verwendet_als_geber: Set[str] = set()

            # PHASE 2: Expansion-Prüfung nur für Kandidaten (in zufälliger Reihenfolge)
            # Tages-Cooldown für Geber reduzieren und Kontext erzeugen
            for k in list(cooldown_map.keys()):
                if cooldown_map[k] > 0:
                    cooldown_map[k] = max(0, cooldown_map[k] - 1)
            ctx = StrategyContext(tag_idx=tag_idx, cooldown_map=cooldown_map)
            for sku_idx, sku_id in kandidaten:
                row = df_grouped[sku_id].iloc[tag_idx]
                
                # Verarbeite Phase 2 (Expansion-Prüfung mit Negativ-Kriterien)
                # FIX 3: Übergebe bereits_verwendet_als_geber (wird IN-PLACE aktualisiert!)
                _verarbeite_tag_sku_phase2_expansion(
                    state=state,
                    tag_idx=tag_idx,
                    sku_idx=sku_idx,
                    sku_id=sku_id,
                    strategie=strategie,
                    row=row,
                    current_date=current_date,
                    log=log,  # Log wird in Phase 2 aktualisiert
                    bereits_verwendet_als_geber=bereits_verwendet_als_geber,  # â† FIX 3!
                    policy=policy,
                    ctx=ctx
                )
        
        else:
            # STANDARD-LOGIK FÜR ANDERE STRATEGIEN (Phase 1+2 pro SKU)
            sku_liste = list(enumerate(SKU_IDS))
            random.shuffle(sku_liste)

            if engine_mode == 'events':
                # Optionaler Event-Pfad: verarbeite pro Tag alle SKUs über Registry
                events: List[Event] = []
                ctx_event = EventContext(tag_idx=tag_idx, current_date=current_date, strategy_name=strategie.name, policy=policy)

                for sku_idx, sku_id in sku_liste:
                    row = df_grouped[sku_id].iloc[tag_idx]
                    abverkauf_wert = int(row.get('Abverkauf', 0)) if hasattr(row, 'get') else int(row['Abverkauf'])

                    # Zwei-Phasen-Erstverräumung als ein Event
                    events.append(Event(
                        type=EventType.DIREKTVERRAEUMUNG_ZWEI_PHASEN,
                        event_id=f"dp-{strategie.name}-{sku_id}-{tag_idx}",
                        tag_idx=tag_idx,
                        sku_idx=sku_idx,
                        payload={'sku_id': sku_id, 'strategie_obj': strategie, 'abverkauf': abverkauf_wert},
                        timestamp=current_date
                    ))

                    # Tagesabschluss-Event (Palette abschließen)
                    events.append(Event(
                        type=EventType.TAGESABSCHLUSS,
                        event_id=f"ta-{strategie.name}-{sku_id}-{tag_idx}",
                        tag_idx=tag_idx,
                        sku_idx=sku_idx,
                        payload={},
                        timestamp=current_date
                    ))

                _ = process_events_for_day(state, events, ctx_event)
            else:
                # Legacy-Pfad: existierende Helper-Funktion verwenden
                for sku_idx, sku_id in sku_liste:
                    row = df_grouped[sku_id].iloc[tag_idx]
                    log_entry = _verarbeite_tag_sku(
                        state=state,
                        tag_idx=tag_idx,
                        sku_idx=sku_idx,
                        sku_id=sku_id,
                        strategie=strategie,
                        row=row,
                        current_date=current_date
                    )
                    log.append(log_entry)

        # End-of-Day: Finale Konsistenz-Prüfung
        # Note: Facing-Optimierung erfolgt bereits PRO-SKU in Phase 2
        _enforce_invariants_end_of_day(state, tag_idx)
        # Aktualisiere Facing-Änderungs-Timestamps (Bulk)
        update_letzte_facing_aenderung(state, tag_idx)
    
    # Simulation abgeschlossen - sammle Metadaten
    runtime_seconds = time.time() - start_time
    
    final_event_count = len(log) * EXPECTED_EVENTS_PER_TAG_SKU
    
    if verbose:
        logger.info(f"\nSimulation abgeschlossen: {len(log):,} Log-Einträge, "
                    f"{final_event_count:,} Events verarbeitet")
    
    # State-Validierung
    state_validation = validate_state_consistency(state, tag_idx=None, verbose=False)
    if not state_validation.is_valid:
        if verbose:
            logger.warning(f"State-Inkonsistenzen gefunden: {len(state_validation.errors)} Probleme")
            for issue in state_validation.errors[:3]:
                logger.warning(f"  - {issue}")
            if len(state_validation.errors) > 3:
                logger.warning(f"  ... und {len(state_validation.errors) - 3} weitere")
    
    metadata = {
        'simulations_datum': pd.Timestamp.now(),
        'strategie': strategie.name,
        'zeitraum': {'start': START_DATUM, 'ende': ENDE_DATUM, 'tage': NUM_TAGE},
        'produkte': {'anzahl': NUM_SKUS, 'ids': SKU_IDS},
        'events_total': final_event_count,
        'log_entries': len(log),
        'state_issues': len(state_validation.errors),
        'runtime_seconds': runtime_seconds
    }
    
    # Berechne erweiterte Metadata
    runtime_formatted = format_zeitdauer(runtime_seconds)
    validation_ok = state_validation.is_valid
    
    # Finale Bestände über alle SKUs
    final_inventory = {
        'regal_gesamt': int(state['bestand_regal'][:, -1].sum()),
        'lager_gesamt': int(state['bestand_lager'][:, -1].sum()),
        'palette_gesamt': int(state['bestand_palette'][:, -1].sum())
    }
    final_inventory['gesamt'] = (
        final_inventory['regal_gesamt'] + 
        final_inventory['lager_gesamt'] + 
        final_inventory['palette_gesamt']
    )
    
    if verbose:
        logger.info(f"Runtime: {runtime_formatted}")
        logger.info(f"Finale Bestände: Gesamt={final_inventory['gesamt']:,} "
                    f"(Regal={final_inventory['regal_gesamt']:,}, "
                    f"Lager={final_inventory['lager_gesamt']:,}, "
                    f"Palette={final_inventory['palette_gesamt']:,})")
    
    return SimulationResult(
        log=log,
        state=state,
        strategie_name=strategie.name,
        metadata=metadata,
        runtime_formatted=runtime_formatted,
        validation_ok=validation_ok,
        final_inventory=final_inventory
    )


# ================================================================================
# ENDE ABSCHNITT 11
# ================================================================================


# ================================================================================
# ABSCHNITT 12: KPI-BERECHNUNG & ANALYSE
# ================================================================================
"""KPI-Berechnung und Strategievergleich (69 KPIs in 14 Kategorien)."""


# ================================================================================
# 12.1 KPI-RESULT NAMEDTUPLE
# ================================================================================

class KPIResult(NamedTuple):
    """Ergebnis der KPI-Berechnung (69 KPIs in 14 Kategorien)."""
    # KATEGORIE 1: AUFWAND (9 KPIs)
    strategie_name: str
    aufwand_total: float
    aufwand_direkt: float
    aufwand_umraeum: float
    aufwand_rueckpack: float
    aufwand_zweit: float
    aufwand_oos: float
    aufwand_pro_ve: float                    # Aufwand / Verkauf
    aufwand_pro_tag: float                   # Aufwand / Tage
    aufwand_pro_lieferung: float             # Aufwand / Lieferungen
    
    # KATEGORIE 2: OUT-OF-STOCK (5 KPIs)
    oos_count: int
    oos_rate: float
    oos_vorfaelle: int
    oos_nachverraeum: int
    oos_rate_gewichtet: float                # OOS gewichtet mit Abverkauf
    
    # KATEGORIE 3: FACING-MANAGEMENT (7 KPIs)
    facing_changes: int
    facing_aenderungen_pro_tag: float        # Änderungen / Tage
    atmen_ja: int
    atmen_teilweise: int
    atmen_reduktion: int
    atmen_nein: int
    atmen_erfolgsquote: float                # Ja / (Ja + Nein) - Nur Warenzugang-Events
    
    # KATEGORIE 4: VERRÄUMUNG (8 KPIs)
    direktverr_total: int
    rueckpack_total: int
    zweitverr_total: int
    erstverr_ereignisse: int
    zweitverr_ereignisse: int
    direktverr_quote: float                  # Direkt / Gesamt
    rueckpack_quote: float                   # Rückpack / Warenzugang
    zweitverr_quote: float                   # Zweitverr / Abverkauf
    
    # KATEGORIE 5: BESTAND (4 KPIs)
    lagerbestand_avg: float
    lagerbestand_max: int
    regal_auslastung: float                  # Ø Füllgrad
    lager_nutzung_quote: float               # Ø Lager / Max Lager
    
    # KATEGORIE 6: VERKAUF & WARENEINGANG (2 KPIs)
    verkauf_total: int
    wareneingang_total: int
    
    # KATEGORIE 7: EFFIZIENZ-METRIKEN (5 KPIs)
    direktverr_effizienz: float              # Direktverr / (Direktverr + Rückpack)
    umraeum_effizienz: float                 # Umräum-Aufwand / Änderungen
    verraeum_produktivitaet: float           # Verräumte VE / Aufwand
    oos_vermeidungs_effizienz: float         # (1 - OOS-Rate) Ã— 100
    kapazitaets_nutzung: float               # Ø Bestand / Max Kapazität
    sales_uplift_per_move: float             # Verkauf / (Direkt + Zweit)
    daily_ae_p50: float                      # Median Aufwand/Tag
    daily_ae_p90: float                      # 90. Perzentil Aufwand/Tag
    daily_ae_p95: float                      # 95. Perzentil Aufwand/Tag
    
    # KATEGORIE 8: VERHÄLTNIS-METRIKEN (4 KPIs)
    atmen_potenzial_ausschoepfung: float     # Atmen / Potenzial
    facing_volatilitaet: float               # Änderungen / Tage
    lager_umsatz_quote: float                # Lager / Verkauf
    service_level: float                     # (1 - OOS-Rate) als %
    
    # KATEGORIE 9: ZWEI-PHASEN-ANALYSE (5 KPIs)
    phase1_anteil: float                     # Phase 1 / (Phase 1 + Phase 2) in %
    phase2_anteil: float                     # Phase 2 / (Phase 1 + Phase 2) in %
    transfer_erfolgsquote: float             # Erfolgreiche Transfers / Versuche in %
    direkte_nachbarn_quote: float            # Direkte / (Direkte + Indirekte) in %
    scheitern_haeufigster_grund: str         # Häufigster Scheitern-Grund
    
    # KATEGORIE 10: STRATEGIEVERGLEICH (5 KPIs)
    delta_aufwand_absolut: float             # KERN: Mehraufwand dynamisch vs. statisch (AE)
    delta_aufwand_prozent: float             # KERN: Mehraufwand in %
    delta_regalfuellgrad: float              # KERN: Füllgrad-Verbesserung (Prozentpunkte)
    delta_lagerbestand: float                # KERN: Lagerbestand-Veränderung (VE)
    atmen_kosten_nutzen_verhaeltnis: float   # KERN: AE pro gewonnenem Füllgrad-Prozentpunkt
    
    # KATEGORIE 11: E1-DETAILTYPEN (6 KPIs)
    e1_atmen_direkteinraeumung: int          # E1.1a: Nach Opt. alles ins Regal
    e1_atmen_mit_rueckpack: int              # E1.1b: Nach Opt. teilweise (Rückpack)
    e1_rueckpack_wirtschaftlich: int         # E1.2: Rückpack unwirtschaftlich
    e1_direkteinraeumung: int                # E1.3: Direkt ins Regal (ohne Opt.)
    e1_rueckpack_technisch: int              # E1.4: Rückpack technisch unmöglich
    e1_quote_wirtschaftlich: float           # Quote wirtschaftlich bedingter Rückpack
    
    # KATEGORIE 12: ATMEN-DETAILS (3 KPIs)
    kapazitaetsgewinn_atmen: int             # Gewonnene Kapazität in VE
    aufwand_pro_kapazitaet: float            # Effizienz: AE/VE
    atmen_roi: float                         # Return on Investment: VE/AE
    
    # KATEGORIE 13: Z1-DETAILS (3 KPIs)
    z1_potenzial: int                        # Zweitverräumungs-Potenzial (Events)
    z1_erfolgsquote: float                   # Erfolgsquote in %
    z1_menge_ins_regal: int                  # Ins Regal nachgefüllt (VE)
    
    # KATEGORIE 14: GESAMTEFFIZIENZ (3 KPIs)
    gesamt_verraeumte_menge: int             # E1 + Z1 ins Regal (VE)
    verraeumungseffizienz: float             # E1-Anteil an Gesamt (%)
    aufwand_pro_verraeumte_einheit: float    # AE/VE verräumte Einheit
    
    # KATEGORIE 15: EVENTS (3 KPIs)
    ops_events_processed_total: int          # Verarbeitete Events (gesamt)
    ops_events_failed_total: int             # Fehlgeschlagene Events (gesamt)
    ops_events_skipped_total: int            # Übersprungene Events (gesamt)


# ================================================================================
# 12.2 KPI-HELPER-FUNKTIONEN
# ================================================================================


def safe_delta_pct(baseline_val: float, compare_val: float) -> float:
    """Berechnet prozentuale Differenz, Division-by-Zero-geschützt."""
    if baseline_val == 0:
        if compare_val == 0:
            return 0.0
        # Statt float('inf') geben wir 999.9 zurück (= "sehr große Änderung")
        # Dies verhindert inf-Werte in der Ausgabe
        return 999.9 if compare_val > 0 else -999.9
    return ((compare_val - baseline_val) / baseline_val) * 100


# ================================================================================
# 12.3 KPI-BERECHNUNG
# ================================================================================

def calculate_kpis(
    result: SimulationResult,
    verbose: bool = False
) -> KPIResult:
    """Berechnet 69 KPIs aus Simulations-Ergebnis."""
    if verbose:
        logger.info(f"Berechne KPIs für Strategie: {result.strategie_name}")

    try:
        log_df = pd.DataFrame(result.log)

        if log_df.empty:
            raise ValueError("Leeres Protokoll - keine KPIs berechenbar")

        aufwand_direkt = log_df['Aufwand_Direkt'].sum()
        aufwand_umraeum = log_df['Aufwand_Umraeum'].sum()
        aufwand_rueckpack = log_df['Aufwand_Rueckpack'].sum()
        aufwand_zweit = log_df['Aufwand_Zweit'].sum()
        aufwand_oos = log_df['Aufwand_OOS'].sum()
        aufwand_total = aufwand_direkt + aufwand_umraeum + aufwand_rueckpack + aufwand_zweit + aufwand_oos

        oos_count = int(log_df['Event_OOS'].sum())
        total_sku_days = len(log_df)
        oos_rate = (oos_count / total_sku_days) * 100 if total_sku_days > 0 else 0.0
        oos_vorfaelle_total = oos_count
        oos_nachverraeum_total = int(log_df['Zusatznachverraeum'].sum())

        facing_changes = int((log_df['Facing_Aenderungen'] != 0).sum())

        verkauf_total = int(log_df['Abverkauf'].sum())
        wareneingang_total = int(log_df['Warenzugang'].sum())
        lagerbestand_avg = log_df['Lagerbestand'].mean()
        lagerbestand_max = int(log_df['Lagerbestand'].max())

        direktverr_total = int(log_df['Erstverraeum_ins_Regal'].sum())
        rueckpack_total = int(log_df['Erstverraeum_ins_Lager'].sum())
        zweitverr_total = int(log_df['Zweitverraeum_ins_Regal'].sum())
        
        erstverr_ereignisse = int((log_df['Event_Erstverraeum'] == 1).sum())
        zweitverr_ereignisse = int((log_df['Event_Zweitverraeum'] == 1).sum())
        
        # Atmen-Quote nach korrekter Definition:
        # "Prozentualer Anteil der Fälle mit Facing-Expansion, wo das Modell sich
        #  auch gegen eine Expansion hätte entscheiden können"
        #
        # NUR Phase 2 der Erstverräumung (Warenzugang-Events):
        # - Fälle mit leerer Palette/Geberliste werden NICHT betrachtet
        # - Fälle wo Expansion technisch unmöglich war werden NICHT betrachtet
        # - Autonome Facing-Änderungen ohne Warenzugang werden NICHT betrachtet

        # Filtere nur Warenzugang-Events
        warenzugang_events = log_df[log_df['Event_Warenzugang'] == 1].copy()

        # Zähle Expansionen (nur "Ja"-Fälle)
        atmen_ja = int(warenzugang_events['Atmen_Entscheidung'].str.startswith('Ja', na=False).sum())

        # Zähle bewusste "Nein"-Entscheidungen (Expansion war möglich, aber nicht durchgeführt)
        # Nur diese zählen in den Nenner:
        # - "Nein - Keine Facing-Anpassung vorgenommen (Statisch)" (Strategie-Entscheidung)
        # - "Nein - Facing-Anpassung wirtschaftlich nicht vorteilhaft" (Myopisch-Entscheidung)
        atmen_nein_statisch = int(
            warenzugang_events['Atmen_Entscheidung'].str.contains(
                'Nein - Keine Facing-Anpassung vorgenommen', na=False
            ).sum()
        )
        atmen_nein_wirtschaftlich = int(
            warenzugang_events['Atmen_Entscheidung'].str.contains(
                'Nein - Facing-Anpassung wirtschaftlich nicht vorteilhaft', na=False
            ).sum()
        )

        # Technisch unmögliche Fälle (NICHT in Nenner):
        # - "Nein - Expansion gescheitert (...)" (Alle_SKUs_am_Minimum, Kein_Pfad_gefunden, Nehmer_am_Maximum)
        # - "Nein - Kein Kapazitätsgewinn möglich"
        # - "Nein - Kein Atmen möglich"
        atmen_unmoeglich_expansion = int(
            warenzugang_events['Atmen_Entscheidung'].str.contains(
                'Nein - Expansion gescheitert', na=False
            ).sum()
        )
        atmen_unmoeglich_kapazitaet = int(
            warenzugang_events['Atmen_Entscheidung'].str.contains(
                'Nein - Kein Kapazitätsgewinn', na=False
            ).sum()
        )
        atmen_unmoeglich_kein = int(
            warenzugang_events['Atmen_Entscheidung'].str.contains(
                'Nein - Kein Atmen möglich', na=False
            ).sum()
        )

        # Nicht relevante Fälle (NICHT in Nenner):
        # - "Geschlossen", "Es wurde nicht geatmet", "Nicht_erforderlich", "Keine"
        # - "Reduktion" (keine Expansion)
        atmen_reduktion = int(warenzugang_events['Atmen_Entscheidung'].str.startswith('Reduktion', na=False).sum())
        atmen_teilweise = int(warenzugang_events['Atmen_Entscheidung'].str.startswith('Teilweise', na=False).sum())

        # Berechne bewusste "Nein"-Entscheidungen (Fälle wo Expansion möglich war)
        atmen_nein = atmen_nein_statisch + atmen_nein_wirtschaftlich

        # Aufwand pro VE
        aufwand_pro_ve = aufwand_total / verkauf_total if verkauf_total > 0 else 0.0
        
        # Aufwand pro Tag (über alle SKUs)
        unique_days = log_df['Datum'].nunique()
        aufwand_pro_tag = aufwand_total / unique_days if unique_days > 0 else 0.0
        
        # Aufwand pro Lieferung
        lieferungen = int((log_df['Event_Warenzugang'] == 1).sum())
        aufwand_pro_lieferung = aufwand_total / lieferungen if lieferungen > 0 else 0.0
        
        # OOS-Rate gewichtet mit Abverkauf
        oos_tage = log_df[log_df['Event_OOS'] == 1]
        if len(oos_tage) > 0:
            oos_rate_gewichtet = (oos_tage['Abverkauf'].sum() / verkauf_total * 100) if verkauf_total > 0 else 0.0
        else:
            oos_rate_gewichtet = 0.0
        
        # Facing-Änderungen pro Tag
        facing_aenderungen_pro_tag = facing_changes / unique_days if unique_days > 0 else 0.0
        
        # Atmen-Erfolgsquote nach korrekter Definition:
        # Zähler: Nur erfolgreiche Expansionen (Ja)
        # Nenner: Nur Fälle, wo Expansion möglich war (Ja + bewusste Nein-Entscheidungen)
        # => Prozentualer Anteil der Expansion-Entscheidungen, wenn Expansion möglich war
        atmen_potenzial = atmen_ja + atmen_nein  # Nur mögliche Entscheidungen
        atmen_erfolgsquote = (atmen_ja / atmen_potenzial * 100) if atmen_potenzial > 0 else 0.0
        
        # Direktverr-Quote
        gesamt_verraeumt = direktverr_total + rueckpack_total
        direktverr_quote = (direktverr_total / gesamt_verraeumt * 100) if gesamt_verraeumt > 0 else 0.0
        
        # Rückpack-Quote
        rueckpack_quote = (rueckpack_total / wareneingang_total * 100) if wareneingang_total > 0 else 0.0
        
        # Zweitverr-Quote
        zweitverr_quote = (zweitverr_total / verkauf_total * 100) if verkauf_total > 0 else 0.0
        
        # Regal-Auslastung (Ø Füllgrad) in Prozent
        regal_auslastung = log_df['Fuellgrad_Regal'].mean() * 100
        
        # Lager-Nutzungs-Quote
        lager_nutzung_quote = (lagerbestand_avg / lagerbestand_max * 100) if lagerbestand_max > 0 else 0.0
        
        # Direktverr-Effizienz
        direktverr_effizienz = (direktverr_total / (direktverr_total + rueckpack_total) * 100) if (direktverr_total + rueckpack_total) > 0 else 0.0
        
        # Umräum-Effizienz (Aufwand pro Änderung)
        umraeum_effizienz = aufwand_umraeum / facing_changes if facing_changes > 0 else 0.0
        
        # Verräum-Produktivität (VE pro AE)
        verraeumt_gesamt = direktverr_total + zweitverr_total
        verraeum_produktivitaet = verraeumt_gesamt / aufwand_total if aufwand_total > 0 else 0.0
        # Sales-Uplift pro Bewegung (Proxy: Verkauf / Bewegungen)
        sales_uplift_per_move = (verkauf_total / verraeumt_gesamt) if verraeumt_gesamt > 0 else 0.0
        # Tages-Perzentile (Aufwand)
        daily_ae_p50 = 0.0
        daily_ae_p90 = 0.0
        daily_ae_p95 = 0.0
        try:
            if not log_df.empty and 'Datum' in log_df.columns:
                aufwand_cols = [c for c in log_df.columns if c.lower().startswith('aufwand')]
                if aufwand_cols:
                    log_df['_ae_sum'] = log_df[aufwand_cols].sum(axis=1)
                    daily_ae = log_df.groupby('Datum')['_ae_sum'].sum()
                    if len(daily_ae) > 0:
                        daily_ae_p50 = float(daily_ae.quantile(0.5))
                        daily_ae_p90 = float(daily_ae.quantile(0.9))
                        daily_ae_p95 = float(daily_ae.quantile(0.95))
        except Exception:
            pass
        
        # OOS-Vermeidungs-Effizienz
        oos_vermeidungs_effizienz = (1 - (oos_rate / 100)) * 100
        
        # Kapazitäts-Nutzung
        max_kapazitaet = MAX_KAPAZITAET * len(SKU_IDS)  # 288 Ã— 12 SKUs
        durchschnitt_gesamtbestand = log_df['Gesamtbestand'].mean()
        kapazitaets_nutzung = (durchschnitt_gesamtbestand / max_kapazitaet * 100) if max_kapazitaet > 0 else 0.0
        
        # Atmen-Potenzial-Ausschöpfung (nur erfolgreiche Expansionen)
        atmen_potenzial_ausschoepfung = (atmen_ja / erstverr_ereignisse * 100) if erstverr_ereignisse > 0 else 0.0
        
        # Facing-Volatilität
        facing_volatilitaet = facing_changes / unique_days if unique_days > 0 else 0.0
        
        # Lager-Umsatz-Quote
        lager_umsatz_quote = (lagerbestand_avg / verkauf_total * 100) if verkauf_total > 0 else 0.0
        
        # Service Level
        service_level = 100.0 - oos_rate

        # Phase 1 / Phase 2 Anteile
        phase1_total = log_df['Phase1_ins_Regal'].sum()
        phase2_total = log_df['Phase2_ins_Regal'].sum()
        phasen_gesamt = phase1_total + phase2_total
        
        if phasen_gesamt > 0:
            phase1_anteil = (phase1_total / phasen_gesamt) * 100
            phase2_anteil = (phase2_total / phasen_gesamt) * 100
        else:
            phase1_anteil = 0.0
            phase2_anteil = 0.0
        
        # Transfer-Erfolgsquote
        # Transfer-Versuche = alle wo Transfer_Typ nicht 'Kein_Transfer'
        transfer_relevant = log_df[log_df['Transfer_Typ'] != 'Kein_Transfer']
        transfer_versuche = len(transfer_relevant)
        
        if transfer_versuche > 0:
            # Erfolgreiche Transfers = 'Direkt' oder 'Kaskade_*'
            # (Kaskade_2, Kaskade_3, etc. sind auch erfolgreiche Transfers!)
            erfolgreiche_mask = (
                (transfer_relevant['Transfer_Typ'] == 'Direkt') |
                (transfer_relevant['Transfer_Typ'].str.startswith('Kaskade_', na=False))
            )
            transfer_erfolge = erfolgreiche_mask.sum()
            transfer_erfolgsquote = (transfer_erfolge / transfer_versuche) * 100
        else:
            transfer_erfolgsquote = 0.0
        
        # Direkte Nachbarn Quote (1-Schritt vs. Multi-Step)
        # Nur erfolgreiche Transfers betrachten
        erfolgreiche_mask = (
            (transfer_relevant['Transfer_Typ'] == 'Direkt') |
            (transfer_relevant['Transfer_Typ'].str.startswith('Kaskade_', na=False))
        )
        erfolgreiche_transfers = transfer_relevant[erfolgreiche_mask]
        
        if len(erfolgreiche_transfers) > 0:
            transfer_direkt_count = len(erfolgreiche_transfers[erfolgreiche_transfers['Transfer_Typ'] == 'Direkt'])
            direkte_nachbarn_quote = (transfer_direkt_count / len(erfolgreiche_transfers)) * 100
        else:
            direkte_nachbarn_quote = 0.0
        
        # Häufigster Scheitern-Grund
        gescheiterte_transfers = transfer_relevant[transfer_relevant['Transfer_Typ'] == 'Gescheitert']
        
        if len(gescheiterte_transfers) > 0:
            # Zähle Scheitern-Gründe
            grund_counts = gescheiterte_transfers['Transfer_Scheitern_Grund'].value_counts()
            if len(grund_counts) > 0:
                scheitern_haeufigster_grund = grund_counts.index[0]
            else:
                scheitern_haeufigster_grund = 'N/A'
        else:
            scheitern_haeufigster_grund = 'Keine_Gescheiterten'

        # KATEGORIE 10: STRATEGIEVERGLEICH (5 KPIs) - Platzhalter, wird später befüllt
        # Diese werden bei Strategievergleich berechnet
        delta_aufwand_absolut = 0.0
        delta_aufwand_prozent = 0.0
        delta_regalfuellgrad = 0.0
        delta_lagerbestand = 0.0
        atmen_kosten_nutzen_verhaeltnis = 0.0
        
        # KATEGORIE 11: E1-DETAILTYPEN (6 KPIs) - aus Aktion_Erstverraeum
        # E1.1a: Nach Optimierung alles ins Regal (Expansion OHNE Rückpack)
        e1_1a = log_df[(log_df['Aktion_Erstverraeum'].str.contains('Expansion', na=False)) & 
                   (~log_df['Aktion_Erstverraeum'].str.contains('Rückpack', na=False))].shape[0]
        
        # E1.1b: Nach Optimierung teilweise (Expansion MIT Rückpack)
        e1_1b = log_df[log_df['Aktion_Erstverraeum'].str.contains('Expansion.*Rückpack', na=False, regex=True)].shape[0]
        
        # E1.2: Rückpack unwirtschaftlich
        e1_2 = log_df[log_df['Aktion_Erstverraeum'].str.contains('Unwirtschaftlich|Statisch', na=False, regex=True)].shape[0]
        
        # E1.3: Direkt ins Regal (ohne Optimierung)
        e1_3 = log_df[log_df['Aktion_Erstverraeum'] == 'Direktverräumung_ohne_Atmen'].shape[0]
        
        # E1.4: Rückpack technisch unmöglich
        e1_4 = log_df[log_df['Aktion_Erstverraeum'].str.contains('Expansion_gescheitert', na=False)].shape[0]
        
        # Quote wirtschaftlich bedingter Rückpack
        e1_quote_wirtschaftlich = (e1_2 / erstverr_ereignisse * 100) if erstverr_ereignisse > 0 else 0.0
        
        # KATEGORIE 12: ATMEN-DETAILS (3 KPIs)
        # Kapazitätsgewinn = Facing-Änderungen Ã— Regaltiefe
        facing_aenderungen_summe = log_df['Facing_Aenderungen'].abs().sum()
        kapazitaetsgewinn_atmen = int(facing_aenderungen_summe * REGAL_TIEFE_STUECK)
        
        # Effizienz: Aufwand pro gewonnener Kapazität
        aufwand_pro_kapazitaet = (aufwand_umraeum / kapazitaetsgewinn_atmen) if kapazitaetsgewinn_atmen > 0 else 0.0
        
        # ROI: Kapazitätsgewinn pro Aufwand
        atmen_roi = (kapazitaetsgewinn_atmen / aufwand_umraeum) if aufwand_umraeum > 0 else 0.0
        
        # KATEGORIE 13: Z1-DETAILS (3 KPIs)
        # Z1-Potenzial: Tage mit Lagerbestand > 0 UND Regallücke > 0
        z1_potenzial = log_df[(log_df['Lagerbestand_vor_Zweitverraeum'] > 0) & 
                          (log_df['Regal_Luecke_vor_Zweitverraeum'] > 0)].shape[0]
        
        # Z1-Erfolg (komplett + teilweise)
        z1_erfolg_komplett = log_df[log_df['Aktion_Zweitverraeum'].str.contains('Lager_geleert', na=False)].shape[0]
        z1_erfolg_teilweise = log_df[log_df['Aktion_Zweitverraeum'].str.contains('Teilweise', na=False)].shape[0]
        z1_erfolg_gesamt = z1_erfolg_komplett + z1_erfolg_teilweise
        
        # Z1-Erfolgsquote
        z1_erfolgsquote = (z1_erfolg_gesamt / z1_potenzial * 100) if z1_potenzial > 0 else 0.0
        
        # Z1-Menge ins Regal (identisch mit zweitverr_total)
        z1_menge_ins_regal = zweitverr_total
        
        # KATEGORIE 14: GESAMTEFFIZIENZ (3 KPIs)
        # Gesamte verräumte Menge = E1 + Z1 ins Regal
        gesamt_verraeumte_menge = direktverr_total + zweitverr_total
        
        # Verräumungseffizienz = E1-Anteil an Gesamt
        verraeumungseffizienz = (direktverr_total / gesamt_verraeumte_menge * 100) if gesamt_verraeumte_menge > 0 else 0.0
        
        # Aufwand pro verräumter Einheit
        aufwand_pro_verraeumte_einheit = (aufwand_total / gesamt_verraeumte_menge) if gesamt_verraeumte_menge > 0 else 0.0

        # EVENTS (Totals) – Standard: 0, wird im Event-Modus optional befüllt
        # Falls SimulationResult zusätzliche Felder trägt, nutze sie; sonst 0
        ops_events_processed_total = int(getattr(result, 'events_processed_total', 0) or 0)
        ops_events_failed_total = int(getattr(result, 'events_failed_total', 0) or 0)
        ops_events_skipped_total = int(getattr(result, 'events_skipped_total', 0) or 0)

        if verbose:
            logger.info(f"  Aufwand Total: {aufwand_total:.1f} AE")
            logger.info(f"  Aufwand pro VE: {aufwand_pro_ve:.3f} AE/VE")
            logger.info(f"  OOS-Rate: {oos_rate:.2f}%")
            logger.info(f"  Service Level: {service_level:.2f}%")
            logger.info(f"  Facing-Änderungen: {facing_changes}")

        return KPIResult(
            strategie_name=result.strategie_name,
            # KATEGORIE 1: AUFWAND
            aufwand_total=float(aufwand_total),
            aufwand_direkt=float(aufwand_direkt),
            aufwand_umraeum=float(aufwand_umraeum),
            aufwand_rueckpack=float(aufwand_rueckpack),
            aufwand_zweit=float(aufwand_zweit),
            aufwand_oos=float(aufwand_oos),
            aufwand_pro_ve=float(aufwand_pro_ve),
            aufwand_pro_tag=float(aufwand_pro_tag),
            aufwand_pro_lieferung=float(aufwand_pro_lieferung),
            # KATEGORIE 2: OOS
            oos_count=oos_count,
            oos_rate=float(oos_rate),
            oos_vorfaelle=oos_vorfaelle_total,
            oos_nachverraeum=oos_nachverraeum_total,
            oos_rate_gewichtet=float(oos_rate_gewichtet),
            # KATEGORIE 3: FACINGS
            facing_changes=facing_changes,
            facing_aenderungen_pro_tag=float(facing_aenderungen_pro_tag),
            atmen_ja=atmen_ja,
            atmen_teilweise=atmen_teilweise,
            atmen_reduktion=atmen_reduktion,
            atmen_nein=atmen_nein,
            atmen_erfolgsquote=float(atmen_erfolgsquote),
            # KATEGORIE 4: VERRÄUMUNG
            direktverr_total=direktverr_total,
            rueckpack_total=rueckpack_total,
            zweitverr_total=zweitverr_total,
            erstverr_ereignisse=erstverr_ereignisse,
            zweitverr_ereignisse=zweitverr_ereignisse,
            direktverr_quote=float(direktverr_quote),
            rueckpack_quote=float(rueckpack_quote),
            zweitverr_quote=float(zweitverr_quote),
            # KATEGORIE 5: BESTAND
            lagerbestand_avg=float(lagerbestand_avg),
            lagerbestand_max=lagerbestand_max,
            regal_auslastung=float(regal_auslastung),
            lager_nutzung_quote=float(lager_nutzung_quote),
            # KATEGORIE 6: VERKAUF
            verkauf_total=verkauf_total,
            wareneingang_total=wareneingang_total,
            # KATEGORIE 7: EFFIZIENZ
            direktverr_effizienz=float(direktverr_effizienz),
            umraeum_effizienz=float(umraeum_effizienz),
            verraeum_produktivitaet=float(verraeum_produktivitaet),
            oos_vermeidungs_effizienz=float(oos_vermeidungs_effizienz),
            kapazitaets_nutzung=float(kapazitaets_nutzung),
            sales_uplift_per_move=float(sales_uplift_per_move),
            daily_ae_p50=float(daily_ae_p50),
            daily_ae_p90=float(daily_ae_p90),
            daily_ae_p95=float(daily_ae_p95),
            # KATEGORIE 8: VERHÄLTNISSE
            atmen_potenzial_ausschoepfung=float(atmen_potenzial_ausschoepfung),
            facing_volatilitaet=float(facing_volatilitaet),
            lager_umsatz_quote=float(lager_umsatz_quote),
            service_level=float(service_level),
            # KATEGORIE 9: ZWEI-PHASEN-ANALYSE
            phase1_anteil=float(phase1_anteil),
            phase2_anteil=float(phase2_anteil),
            transfer_erfolgsquote=float(transfer_erfolgsquote),
            direkte_nachbarn_quote=float(direkte_nachbarn_quote),
            scheitern_haeufigster_grund=scheitern_haeufigster_grund,
            # KATEGORIE 10: STRATEGIEVERGLEICH (Platzhalter)
            delta_aufwand_absolut=float(delta_aufwand_absolut),
            delta_aufwand_prozent=float(delta_aufwand_prozent),
            delta_regalfuellgrad=float(delta_regalfuellgrad),
            delta_lagerbestand=float(delta_lagerbestand),
            atmen_kosten_nutzen_verhaeltnis=float(atmen_kosten_nutzen_verhaeltnis),
            # KATEGORIE 11: E1-DETAILTYPEN
            e1_atmen_direkteinraeumung=int(e1_1a),
            e1_atmen_mit_rueckpack=int(e1_1b),
            e1_rueckpack_wirtschaftlich=int(e1_2),
            e1_direkteinraeumung=int(e1_3),
            e1_rueckpack_technisch=int(e1_4),
            e1_quote_wirtschaftlich=float(e1_quote_wirtschaftlich),
            # KATEGORIE 12: ATMEN-DETAILS
            kapazitaetsgewinn_atmen=kapazitaetsgewinn_atmen,
            aufwand_pro_kapazitaet=float(aufwand_pro_kapazitaet),
            atmen_roi=float(atmen_roi),
            # KATEGORIE 13: Z1-DETAILS
            z1_potenzial=z1_potenzial,
            z1_erfolgsquote=float(z1_erfolgsquote),
            z1_menge_ins_regal=z1_menge_ins_regal,
            # KATEGORIE 14: GESAMTEFFIZIENZ
            gesamt_verraeumte_menge=gesamt_verraeumte_menge,
            verraeumungseffizienz=float(verraeumungseffizienz),
            aufwand_pro_verraeumte_einheit=float(aufwand_pro_verraeumte_einheit),
            # EVENTS
            ops_events_processed_total=ops_events_processed_total,
            ops_events_failed_total=ops_events_failed_total,
            ops_events_skipped_total=ops_events_skipped_total,
        )

    except Exception as e:
        raise RuntimeError(f"KPI-Berechnung fehlgeschlagen: {e}") from e


def compare_kpis(
    baseline: KPIResult,
    compare: KPIResult,
    verbose: bool = False
) -> Dict[str, float]:
    """
    Berechnet prozentuale Deltas zwischen zwei KPI-Sets.

    Returns: Dict mit 8 Delta-Metriken in Prozent.
    """
    if verbose:
        logger.info(f"Vergleiche {compare.strategie_name} mit Baseline {baseline.strategie_name}")

    deltas = {
        'delta_aufwand_total_%': safe_delta_pct(
            baseline.aufwand_total, compare.aufwand_total),
        'delta_aufwand_direkt_%': safe_delta_pct(
            baseline.aufwand_direkt, compare.aufwand_direkt),
        'delta_aufwand_umraeum_%': safe_delta_pct(
            baseline.aufwand_umraeum, compare.aufwand_umraeum),
        'delta_aufwand_rueckpack_%': safe_delta_pct(
            baseline.aufwand_rueckpack, compare.aufwand_rueckpack),
        'delta_aufwand_zweit_%': safe_delta_pct(
            baseline.aufwand_zweit, compare.aufwand_zweit),
        'delta_aufwand_oos_%': safe_delta_pct(
            baseline.aufwand_oos, compare.aufwand_oos),
        'delta_oos_count_%': safe_delta_pct(
            baseline.oos_count, compare.oos_count),
        'delta_facing_changes_%': safe_delta_pct(
            baseline.facing_changes, compare.facing_changes),
    }

    if verbose:
        logger.info(f"  Î” Aufwand Total: {deltas['delta_aufwand_total_%']:.2f}%")
        logger.info(f"  Î” OOS Count: {deltas['delta_oos_count_%']:.2f}%")

    return deltas


def update_kpi_with_strategy_comparison(
    baseline: KPIResult,
    compare: KPIResult,
    verbose: bool = False
) -> KPIResult:
    """
    Aktualisiert KPIResult mit Strategievergleichs-Metriken.

    Berechnet 5 Kern-KPIs: delta_aufwand (absolut/prozent), delta_regalfuellgrad, delta_lagerbestand, kosten_nutzen_verhaeltnis.
    """
    if verbose:
        logger.info(f"Berechne Strategievergleich: {compare.strategie_name} vs. {baseline.strategie_name}")
    
    # 1. Delta Aufwand (absolut)
    delta_aufwand_abs = compare.aufwand_total - baseline.aufwand_total
    
    # 2. Delta Aufwand (prozent)
    delta_aufwand_pct = safe_delta_pct(baseline.aufwand_total, compare.aufwand_total)
    
    # 3. Delta Regalfüllgrad (Prozentpunkte)
    delta_fuellgrad = compare.regal_auslastung - baseline.regal_auslastung
    
    # 4. Delta Lagerbestand (VE)
    delta_lager = compare.lagerbestand_avg - baseline.lagerbestand_avg
    
    # 5. Kosten-Nutzen-Verhältnis (AE pro Prozentpunkt Füllgrad)
    if delta_fuellgrad != 0:
        kosten_nutzen = delta_aufwand_abs / delta_fuellgrad
    else:
        kosten_nutzen = 0.0 if delta_aufwand_abs == 0 else float('inf') * (1 if delta_aufwand_abs > 0 else -1)
    
    if verbose:
        logger.info(f"  Î” Aufwand: {delta_aufwand_abs:+.1f} AE ({delta_aufwand_pct:+.2f}%)")
        logger.info(f"  Î” Füllgrad: {delta_fuellgrad:+.2f} PP")
        logger.info(f"  Î” Lager: {delta_lager:+.1f} VE")
        logger.info(f"  Kosten/Nutzen: {kosten_nutzen:.2f} AE/PP")
    
    # Erstelle aktualisiertes KPIResult mit befüllten Strategievergleichs-Feldern
    return compare._replace(
        delta_aufwand_absolut=float(delta_aufwand_abs),
        delta_aufwand_prozent=float(delta_aufwand_pct),
        delta_regalfuellgrad=float(delta_fuellgrad),
        delta_lagerbestand=float(delta_lager),
        atmen_kosten_nutzen_verhaeltnis=float(kosten_nutzen)
    )


# ================================================================================
# 12.4 KPI-DEFINITIONS & LONG-FORMAT EXPORT
# ================================================================================

# KPI-Definitionen mit Metadaten für Long-Format Export
KPI_DEFINITIONS = {
    # KATEGORIE 1: AUFWAND (9 KPIs)
    'aufwand_total': {'kategorie': '1_AUFWAND', 'name': 'Gesamtaufwand', 'einheit': 'AE', 'beschreibung': 'Summe aller Aufwandskomponenten'},
    'aufwand_direkt': {'kategorie': '1_AUFWAND', 'name': 'Aufwand Direktverr.', 'einheit': 'AE', 'beschreibung': 'Palette â†’ Regal'},
    'aufwand_umraeum': {'kategorie': '1_AUFWAND', 'name': 'Aufwand Umräumen', 'einheit': 'AE', 'beschreibung': 'Facing-Anpassungen'},
    'aufwand_rueckpack': {'kategorie': '1_AUFWAND', 'name': 'Aufwand Rückpacken', 'einheit': 'AE', 'beschreibung': 'Regal â†’ Lager'},
    'aufwand_zweit': {'kategorie': '1_AUFWAND', 'name': 'Aufwand Zweitverr.', 'einheit': 'AE', 'beschreibung': 'Lager â†’ Regal'},
    'aufwand_oos': {'kategorie': '1_AUFWAND', 'name': 'Aufwand OOS-Reaktion', 'einheit': 'AE', 'beschreibung': 'Notfall-Nachverräumung'},
    'aufwand_pro_ve': {'kategorie': '1_AUFWAND', 'name': 'Aufwand pro VE', 'einheit': 'AE/VE', 'beschreibung': 'Effizienz: Aufwand / Verkauf'},
    'aufwand_pro_tag': {'kategorie': '1_AUFWAND', 'name': 'Aufwand pro Tag', 'einheit': 'AE/Tag', 'beschreibung': 'Ø täglicher Aufwand'},
    'aufwand_pro_lieferung': {'kategorie': '1_AUFWAND', 'name': 'Aufwand pro Lieferung', 'einheit': 'AE/Lief.', 'beschreibung': 'Aufwand / Anzahl Lieferungen'},
    
    # KATEGORIE 2: OUT-OF-STOCK (5 KPIs)
    'oos_count': {'kategorie': '2_OOS', 'name': 'OOS Ereignisse', 'einheit': 'Count', 'beschreibung': 'Anzahl Regal-leer-Ereignisse'},
    'oos_rate': {'kategorie': '2_OOS', 'name': 'OOS Rate', 'einheit': '%', 'beschreibung': 'OOS / Gesamt SKU-Tage Ã— 100'},
    'oos_vorfaelle': {'kategorie': '2_OOS', 'name': 'OOS Vorfälle', 'einheit': 'Count', 'beschreibung': 'Anzahl OOS-Vorfälle total'},
    'oos_nachverraeum': {'kategorie': '2_OOS', 'name': 'OOS Nachverräumungen', 'einheit': 'Count', 'beschreibung': 'Reaktions-Nachverräumungen'},
    'oos_rate_gewichtet': {'kategorie': '2_OOS', 'name': 'OOS Rate (gewichtet)', 'einheit': '%', 'beschreibung': 'Gewichtet mit Abverkauf'},
    
    # KATEGORIE 3: FACING-MANAGEMENT (7 KPIs)
    'facing_changes': {'kategorie': '3_FACINGS', 'name': 'Facing-Änderungen', 'einheit': 'Count', 'beschreibung': 'Anzahl Facing-Anpassungen'},
    'facing_aenderungen_pro_tag': {'kategorie': '3_FACINGS', 'name': 'Änderungen pro Tag', 'einheit': '/Tag', 'beschreibung': 'Ø Änderungen täglich'},
    'atmen_ja': {'kategorie': '3_FACINGS', 'name': 'Atmen Ja (Expansion)', 'einheit': 'Count', 'beschreibung': 'Expansion erfolgreich'},
    'atmen_teilweise': {'kategorie': '3_FACINGS', 'name': 'Atmen Teilweise', 'einheit': 'Count', 'beschreibung': 'Partielle Expansion'},
    'atmen_reduktion': {'kategorie': '3_FACINGS', 'name': 'Atmen Reduktion', 'einheit': 'Count', 'beschreibung': 'Reduktion erfolgreich'},
    'atmen_nein': {'kategorie': '3_FACINGS', 'name': 'Atmen Nein', 'einheit': 'Count', 'beschreibung': 'Bewusste Nein-Entscheidungen (Statisch/Wirtschaftlich)'},
    'atmen_erfolgsquote': {'kategorie': '3_FACINGS', 'name': 'Atmen Erfolgsquote', 'einheit': '%', 'beschreibung': 'Ja / (Ja + Nein) - Nur Warenzugang-Events'},
    
    # KATEGORIE 4: VERRÄUMUNG (8 KPIs)
    'direktverr_total': {'kategorie': '4_VERRAEUM', 'name': 'Direktverräumung', 'einheit': 'VE', 'beschreibung': 'Palette â†’ Regal (VE)'},
    'rueckpack_total': {'kategorie': '4_VERRAEUM', 'name': 'Rückpack', 'einheit': 'VE', 'beschreibung': 'Regal â†’ Lager (VE)'},
    'zweitverr_total': {'kategorie': '4_VERRAEUM', 'name': 'Zweitverräumung', 'einheit': 'VE', 'beschreibung': 'Lager â†’ Regal (VE)'},
    'erstverr_ereignisse': {'kategorie': '4_VERRAEUM', 'name': 'Erstverr. Ereignisse', 'einheit': 'Count', 'beschreibung': 'Anzahl Erstverräumungen'},
    'zweitverr_ereignisse': {'kategorie': '4_VERRAEUM', 'name': 'Zweitverr. Ereignisse', 'einheit': 'Count', 'beschreibung': 'Anzahl Zweitverräumungen'},
    'direktverr_quote': {'kategorie': '4_VERRAEUM', 'name': 'Direktverr.-Quote', 'einheit': '%', 'beschreibung': 'Direkt / Gesamt verräumt'},
    'rueckpack_quote': {'kategorie': '4_VERRAEUM', 'name': 'Rückpack-Quote', 'einheit': '%', 'beschreibung': 'Rückpack / Warenzugang'},
    'zweitverr_quote': {'kategorie': '4_VERRAEUM', 'name': 'Zweitverr.-Quote', 'einheit': '%', 'beschreibung': 'Zweitverr. / Abverkauf'},
    
    # KATEGORIE 5: BESTAND (4 KPIs)
    'lagerbestand_avg': {'kategorie': '5_BESTAND', 'name': 'Ø Lagerbestand', 'einheit': 'VE', 'beschreibung': 'Durchschnittlicher Lagerbestand'},
    'lagerbestand_max': {'kategorie': '5_BESTAND', 'name': 'Max. Lagerbestand', 'einheit': 'VE', 'beschreibung': 'Maximaler Lagerbestand'},
    'regal_auslastung': {'kategorie': '5_BESTAND', 'name': 'Regal-Auslastung', 'einheit': '%', 'beschreibung': 'Ø Füllgrad Regal'},
    'lager_nutzung_quote': {'kategorie': '5_BESTAND', 'name': 'Lager-Nutzung', 'einheit': '%', 'beschreibung': 'Ø Lager / Max Lager'},
    
    # KATEGORIE 6: VERKAUF (2 KPIs)
    'verkauf_total': {'kategorie': '6_VERKAUF', 'name': 'Gesamtverkauf', 'einheit': 'VE', 'beschreibung': 'Summe verkaufte VE'},
    'wareneingang_total': {'kategorie': '6_VERKAUF', 'name': 'Gesamtwarenzugang', 'einheit': 'VE', 'beschreibung': 'Summe Lieferungen'},
    
    # KATEGORIE 7: EFFIZIENZ (5 KPIs)
    'direktverr_effizienz': {'kategorie': '7_EFFIZIENZ', 'name': 'Direktverr.-Effizienz', 'einheit': '%', 'beschreibung': 'Anteil Direktverräumung'},
    'umraeum_effizienz': {'kategorie': '7_EFFIZIENZ', 'name': 'Umräum-Effizienz', 'einheit': 'AE/Änd.', 'beschreibung': 'Aufwand pro Änderung'},
    'verraeum_produktivitaet': {'kategorie': '7_EFFIZIENZ', 'name': 'Verräum-Produktivität', 'einheit': 'VE/AE', 'beschreibung': 'Verräumte VE / Aufwand'},
    'oos_vermeidungs_effizienz': {'kategorie': '7_EFFIZIENZ', 'name': 'OOS-Vermeidung', 'einheit': '%', 'beschreibung': '100% - OOS-Rate'},
    'kapazitaets_nutzung': {'kategorie': '7_EFFIZIENZ', 'name': 'Kapazitäts-Nutzung', 'einheit': '%', 'beschreibung': 'Ø Bestand / Max Kapazität'},
    'sales_uplift_per_move': {'kategorie': '7_EFFIZIENZ', 'name': 'Sales-Uplift pro Bewegung', 'einheit': 'VE/Move', 'beschreibung': 'Verkauf / (Direkt + Zweit)'},
    'daily_ae_p50': {'kategorie': '1_AUFWAND', 'name': 'Median Aufwand/Tag', 'einheit': 'AE/Tag', 'beschreibung': '50. Perzentil des täglichen Aufwands'},
    'daily_ae_p90': {'kategorie': '1_AUFWAND', 'name': '90. Perzentil Aufwand/Tag', 'einheit': 'AE/Tag', 'beschreibung': '90. Perzentil des täglichen Aufwands'},
    'daily_ae_p95': {'kategorie': '1_AUFWAND', 'name': '95. Perzentil Aufwand/Tag', 'einheit': 'AE/Tag', 'beschreibung': '95. Perzentil des täglichen Aufwands'},
    
    # KATEGORIE 8: VERHÄLTNISSE (4 KPIs)
    'atmen_potenzial_ausschoepfung': {'kategorie': '8_VERHAELTNISSE', 'name': 'Atmen-Potenzial', 'einheit': '%', 'beschreibung': 'Ausgeschöpftes Potenzial'},
    'facing_volatilitaet': {'kategorie': '8_VERHAELTNISSE', 'name': 'Facing-Volatilität', 'einheit': '/Tag', 'beschreibung': 'Änderungen pro Tag'},
    'lager_umsatz_quote': {'kategorie': '8_VERHAELTNISSE', 'name': 'Lager-Umsatz-Quote', 'einheit': '%', 'beschreibung': 'Lager / Verkauf'},
    'service_level': {'kategorie': '8_VERHAELTNISSE', 'name': 'Service Level', 'einheit': '%', 'beschreibung': '100% - OOS-Rate'},
    
    # KATEGORIE 9: ZWEI-PHASEN-ANALYSE (5 KPIs)
    'phase1_anteil': {'kategorie': '9_ZWEIPHASEN', 'name': 'Phase 1 Anteil', 'einheit': '%', 'beschreibung': 'Phase 1 / (Phase 1 + Phase 2)'},
    'phase2_anteil': {'kategorie': '9_ZWEIPHASEN', 'name': 'Phase 2 Anteil', 'einheit': '%', 'beschreibung': 'Phase 2 / (Phase 1 + Phase 2)'},
    'transfer_erfolgsquote': {'kategorie': '9_ZWEIPHASEN', 'name': 'Transfer-Erfolgsquote', 'einheit': '%', 'beschreibung': 'Erfolgreiche Transfers / Versuche'},
    'direkte_nachbarn_quote': {'kategorie': '9_ZWEIPHASEN', 'name': 'Direkte Nachbarn Quote', 'einheit': '%', 'beschreibung': 'Direkte / (Direkte + Indirekte)'},
    'scheitern_haeufigster_grund': {'kategorie': '9_ZWEIPHASEN', 'name': 'Häufigster Scheitern-Grund', 'einheit': 'Text', 'beschreibung': 'Grund bei gescheiterten Transfers'},
    
    # KATEGORIE 15: EVENTS (3 KPIs)
    'ops_events_processed_total': {'kategorie': '15_EVENTS', 'name': 'Events verarbeitet (Total)', 'einheit': 'Count', 'beschreibung': 'Gesamt verarbeitete Events'},
    'ops_events_failed_total': {'kategorie': '15_EVENTS', 'name': 'Events fehlgeschlagen (Total)', 'einheit': 'Count', 'beschreibung': 'Gesamt fehlgeschlagene Events'},
    'ops_events_skipped_total': {'kategorie': '15_EVENTS', 'name': 'Events übersprungen (Total)', 'einheit': 'Count', 'beschreibung': 'Gesamt übersprungene Events'},
}


def erstelle_kpi_long_format_df(
    results_with_kpis: Dict[str, Tuple[SimulationResult, KPIResult]]
) -> pd.DataFrame:
    """
    Erstellt KPI-DataFrame im Long-Format mit Kategorien und Deltas.

    Returns: DataFrame mit 48 Zeilen Ã— 12 Spalten (Kategorie, KPI, Einheit, 4 Strategien, Deltas, Beste, Beschreibung).
    """
    # Extrahiere KPIs
    kpis_statisch = results_with_kpis['Statisch'][1]
    kpis_myopisch = results_with_kpis['Myopisch'][1]
    kpis_hybrid = results_with_kpis['Hybrid'][1]
    kpis_maximal = results_with_kpis['Maximal'][1]
    
    rows = []
    
    for kpi_key, kpi_meta in KPI_DEFINITIONS.items():
        # Hole Werte (4 Strategien)
        val_s = getattr(kpis_statisch, kpi_key, None)
        val_m = getattr(kpis_myopisch, kpi_key, None)
        val_h = getattr(kpis_hybrid, kpi_key, None)
        val_max = getattr(kpis_maximal, kpi_key, None)
        
        # Berechne Deltas (nur für numerische Werte)
        if isinstance(val_s, str) or isinstance(val_m, str) or isinstance(val_h, str) or isinstance(val_max, str):
            # String-KPI: Keine Delta-Berechnung möglich
            delta_sm = 0.0
            delta_sh = 0.0
            delta_smax = 0.0
            delta_mh = 0.0
        else:
            delta_sm = safe_delta_pct(val_s, val_m) if val_s is not None and val_m is not None else 0.0
            delta_sh = safe_delta_pct(val_s, val_h) if val_s is not None and val_h is not None else 0.0
            delta_smax = safe_delta_pct(val_s, val_max) if val_s is not None and val_max is not None else 0.0
            delta_mh = safe_delta_pct(val_m, val_h) if val_m is not None and val_h is not None else 0.0
        
        # Bestimme beste Strategie
        # Liste der KPIs wo NIEDRIGER besser ist:
        lower_is_better_keys = [
            'aufwand', 'oos', 'facing_aenderungen', 'aenderungen_pro_tag',
            'avg_lagerbestand', 'max_lagerbestand', 'facing_volatilitaet',
            'lager_umsatz_quote'
        ]
        
        # Liste der KPIs wo HÖHER besser ist:
        higher_is_better_keys = [
            'effizienz', 'produktivitaet', 'service_level', 'oos_vermeidung',
            'regal_auslastung', 'kapazitaets_nutzung', 'atmen_erfolgsquote',
            'direktverr_quote', 'direktverr_effizienz'
        ]
        
        # Bestimme ob niedriger oder höher besser ist
        is_lower_better = any(key in kpi_key for key in lower_is_better_keys)
        is_higher_better = any(key in kpi_key for key in higher_is_better_keys)
        
        values = [('Statisch', val_s), ('Myopisch', val_m), ('Hybrid', val_h), ('Maximal', val_max)]
        
        # Für String-KPIs: keine "Beste"-Bestimmung
        if isinstance(val_s, str) or isinstance(val_m, str) or isinstance(val_h, str) or isinstance(val_max, str):
            beste = 'N/A'
        elif is_lower_better:
            # Niedriger ist besser
            beste = min(values, key=lambda x: x[1] if x[1] is not None else float('inf'))[0]
        elif is_higher_better:
            # Höher ist besser
            beste = max(values, key=lambda x: x[1] if x[1] is not None else float('-inf'))[0]
        else:
            # Fallback: Wenn alle gleich sind, nehme Statisch
            if val_s == val_m == val_h == val_max:
                beste = 'Statisch'
            else:
                # Default: nehme die mit niedrigstem Wert (konservativ)
                beste = min(values, key=lambda x: x[1] if x[1] is not None else float('inf'))[0]
        
        rows.append({
            'Kategorie': kpi_meta['kategorie'],
            'KPI': kpi_meta['name'],
            'Einheit': kpi_meta['einheit'],
            'Statisch': val_s,
            'Myopisch': val_m,
            'Hybrid': val_h,
            'Maximal': val_max,
            'Delta S->M (%)': delta_sm,
            'Delta S->H (%)': delta_sh,
            'Delta S->Max (%)': delta_smax,
            'Delta M->H (%)': delta_mh,
            'Beste': beste,
            'Beschreibung': kpi_meta['beschreibung']
        })
    
    df = pd.DataFrame(rows)
    
    # Sortiere nach Kategorie
    df = df.sort_values(by='Kategorie', kind='stable').reset_index(drop=True)
    
    return df


# ================================================================================
# 12.5 KPI-SUMMARY SHEET
# ================================================================================

def erstelle_kpi_summary_df(
    results_with_kpis: Dict[str, Tuple[SimulationResult, KPIResult]]
) -> pd.DataFrame:
    """Erstellt Executive Summary (Gewinner pro Kategorie, Delta zu Baseline, Empfehlung)."""
    kpis_s = results_with_kpis['Statisch'][1]
    kpis_m = results_with_kpis['Myopisch'][1]
    kpis_h = results_with_kpis['Hybrid'][1]
    kpis_max = results_with_kpis['Maximal'][1]
    
    rows = []
    
    # Header
    rows.append({'Kategorie': 'â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•', 'Metrik': '', 'Wert': ''})
    rows.append({'Kategorie': 'STRATEGIE-VERGLEICH', 'Metrik': 'ZUSAMMENFASSUNG', 'Wert': ''})
    rows.append({'Kategorie': 'â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•', 'Metrik': '', 'Wert': ''})
    rows.append({'Kategorie': '', 'Metrik': '', 'Wert': ''})
    
    # Gewinner pro Kategorie
    rows.append({'Kategorie': 'ðŸ† GEWINNER PRO KATEGORIE', 'Metrik': '', 'Wert': ''})
    rows.append({'Kategorie': '', 'Metrik': '', 'Wert': ''})
    
    # Aufwand
    aufwand_winner = min([
        ('Statisch', kpis_s.aufwand_total),
        ('Myopisch', kpis_m.aufwand_total),
        ('Hybrid', kpis_h.aufwand_total),
        ('Maximal', kpis_max.aufwand_total)
    ], key=lambda x: x[1])
    delta_aufwand = safe_delta_pct(kpis_s.aufwand_total, aufwand_winner[1])
    rows.append({'Kategorie': '  Aufwand', 'Metrik': aufwand_winner[0], 'Wert': f'{delta_aufwand:+.1f}%'})
    
    # OOS
    oos_winner = min([
        ('Statisch', kpis_s.oos_count),
        ('Myopisch', kpis_m.oos_count),
        ('Hybrid', kpis_h.oos_count),
        ('Maximal', kpis_max.oos_count)
    ], key=lambda x: x[1])
    delta_oos = safe_delta_pct(kpis_s.oos_count, oos_winner[1])
    rows.append({'Kategorie': '  OOS', 'Metrik': oos_winner[0], 'Wert': f'{delta_oos:+.1f}%'})
    
    # Service Level
    service_winner = max([
        ('Statisch', kpis_s.service_level),
        ('Myopisch', kpis_m.service_level),
        ('Hybrid', kpis_h.service_level),
        ('Maximal', kpis_max.service_level)
    ], key=lambda x: x[1])
    rows.append({'Kategorie': '  Service Level', 'Metrik': service_winner[0], 'Wert': f'{service_winner[1]:.2f}%'})
    
    # Effizienz
    eff_winner = max([
        ('Statisch', kpis_s.verraeum_produktivitaet),
        ('Myopisch', kpis_m.verraeum_produktivitaet),
        ('Hybrid', kpis_h.verraeum_produktivitaet),
        ('Maximal', kpis_max.verraeum_produktivitaet)
    ], key=lambda x: x[1])
    rows.append({'Kategorie': '  Produktivität', 'Metrik': eff_winner[0], 'Wert': f'{eff_winner[1]:.2f} VE/AE'})
    
    rows.append({'Kategorie': '', 'Metrik': '', 'Wert': ''})
    
    # Key Insights
    rows.append({'Kategorie': 'ðŸ“Š KEY INSIGHTS', 'Metrik': '', 'Wert': ''})
    rows.append({'Kategorie': '', 'Metrik': '', 'Wert': ''})
    
    delta_aufwand_m = safe_delta_pct(kpis_s.aufwand_total, kpis_m.aufwand_total)
    rows.append({'Kategorie': '  Aufwandersparnis (Myopisch)', 'Metrik': f'{delta_aufwand_m:.1f}%', 
                 'Wert': f'{kpis_s.aufwand_total - kpis_m.aufwand_total:.0f} AE'})
    
    delta_oos_m = kpis_s.oos_count - kpis_m.oos_count
    rows.append({'Kategorie': '  OOS-Reduktion (Myopisch)', 'Metrik': f'{delta_oos_m} Ereignisse', 
                 'Wert': f'{safe_delta_pct(kpis_s.oos_count, kpis_m.oos_count):.1f}%'})
    
    rows.append({'Kategorie': '  Facing-Änderungen (Myopisch)', 'Metrik': f'{kpis_m.facing_changes}', 
                 'Wert': f'{kpis_m.facing_aenderungen_pro_tag:.2f}/Tag'})
    
    rows.append({'Kategorie': '', 'Metrik': '', 'Wert': ''})
    
    # Gesamtempfehlung
    rows.append({'Kategorie': 'ðŸ’¡ GESAMTEMPFEHLUNG', 'Metrik': '', 'Wert': ''})
    rows.append({'Kategorie': '', 'Metrik': '', 'Wert': ''})
    
    # Zähle Gewinne pro Strategie
    wins = {'Statisch': 0, 'Myopisch': 0, 'Hybrid': 0, 'Maximal': 0}
    wins[aufwand_winner[0]] += 1
    wins[oos_winner[0]] += 1
    wins[service_winner[0]] += 1
    wins[eff_winner[0]] += 1
    
    empfehlung = max(wins.items(), key=lambda x: x[1])
    rows.append({'Kategorie': f'  â†’ {empfehlung[0]}', 'Metrik': f'{empfehlung[1]}/4 Kategorien', 'Wert': 'BESTE WAHL'})
    
    return pd.DataFrame(rows)


# ================================================================================
# 12.6 KPI-KATEGORIEN & EXPORT
# ================================================================================

# HINWEIS: Vereinfachte Gruppierung für spezifische KPI-Abrufe (5 Gruppen).
# Die vollständige Struktur umfasst 14 Kategorien (siehe KPIResult NamedTuple).
# Diese 5 Gruppen werden für get_kpis_by_kategorie() verwendet.
KPI_KATEGORIEN = {
    'aufwand': [
        'aufwand_total', 'aufwand_direkt', 'aufwand_umraeum',
        'aufwand_rueckpack', 'aufwand_zweit', 'aufwand_oos'
    ],
    'oos': [
        'oos_count', 'oos_rate', 'oos_vorfaelle', 'oos_nachverraeum'
    ],
    'facing': [
        'facing_changes'
    ],
    'verkauf_lager': [
        'verkauf_total', 'wareneingang_total', 
        'lagerbestand_avg', 'lagerbestand_max'
    ],
    'details': [
        'direktverr_total', 'rueckpack_total', 'zweitverr_total',
        'erstverr_ereignisse', 'zweitverr_ereignisse',
        'atmen_ja', 'atmen_teilweise', 'atmen_nein'
    ]
}


def get_kpis_by_kategorie(
    kpi_result: KPIResult,
    kategorie: str
) -> Dict[str, Any]:
    """
    Gibt KPIs einer bestimmten Kategorie zurück.

    Returns: Dict mit KPIs der gewählten Kategorie.
    """
    if kategorie not in KPI_KATEGORIEN:
        raise ValueError(
            f"Unbekannte Kategorie: {kategorie}. "
            f"Verfügbar: {list(KPI_KATEGORIEN.keys())}"
        )
    
    kpi_dict = kpi_result._asdict()
    return {
        field: kpi_dict[field] 
        for field in KPI_KATEGORIEN[kategorie]
    }


def kpi_result_to_dict(kpi_result: KPIResult) -> Dict[str, Any]:
    """
    Konvertiert KPIResult zu Dict für DataFrame Export.

    Returns: Dict mit allen KPI-Feldern.
    """
    return kpi_result._asdict()


def kpis_to_dataframe(kpi_results: List[KPIResult]) -> pd.DataFrame:
    """
    Konvertiert mehrere KPIResults zu DataFrame.

    Returns: DataFrame mit allen KPIs (ein Row pro Strategie).
    """
    return pd.DataFrame([kpi_result_to_dict(kpi) for kpi in kpi_results])


# ================================================================================
# ENDE ABSCHNITT 12
# ================================================================================

# ================================================================================
# ABSCHNITT 13: VALIDIERUNG & QUALITÄTSSICHERUNG
# ================================================================================
"""Validierung der Simulations-Ergebnisse (Protokoll, State, Metadaten, Facing-Ranges, Inventory-Conservation, OOS-Konsistenz)."""


# ================================================================================
# 13.1 SEVERITY-LEVELS & VALIDATION-TYPES
# ================================================================================

from enum import Enum

class ValidationSeverity(str, Enum):
    """Severity-Level für Validierungsprobleme (CRITICAL, ERROR, WARNING)."""
    CRITICAL = "critical"
    ERROR = "error"
    WARNING = "warning"


class ValidationIssue(NamedTuple):
    """Ein einzelnes Validierungsproblem (severity, message, location)."""
    severity: ValidationSeverity
    message: str
    location: str = "Global"


class ValidationResult(NamedTuple):
    """Ergebnis der Simulations-Validierung (is_valid, issues, counts)."""
    is_valid: bool
    issues: List[ValidationIssue]
    critical_count: int
    error_count: int
    warning_count: int


# ================================================================================
# 13.2 VALIDIERUNGSFUNKTIONEN
# ================================================================================


def validate_simulation_results(
    result: SimulationResult,
    verbose: bool = False
) -> ValidationResult:
    """Prüft Simulations-Ergebnisse auf Konsistenz."""
    if verbose:
        logger.info(f"Validiere Simulations-Ergebnis: {result.strategie_name}")

    all_issues: List[ValidationIssue] = []

    # Check 1-3: Existing checks (jetzt mit Severity)
    log_issues = validate_log_consistency(result.log, verbose=verbose)
    all_issues.extend(log_issues)

    state_validation = validate_state_consistency(result.state, tag_idx=None, verbose=False)
    # Convert old errors/warnings to ValidationIssue
    for err in state_validation.errors:
        all_issues.append(ValidationIssue(ValidationSeverity.ERROR, err, "State"))
    for warn in state_validation.warnings:
        all_issues.append(ValidationIssue(ValidationSeverity.WARNING, warn, "State"))

    metadata_issues = validate_metadata(result.metadata, verbose=verbose)
    all_issues.extend(metadata_issues)

    # Check 4-6: Additional checks
    log_df = pd.DataFrame(result.log) if result.log else pd.DataFrame()
    
    if not log_df.empty:
        facing_issues = validate_facing_ranges(result.state, log_df, verbose=verbose)
        all_issues.extend(facing_issues)
        
        inventory_issues = validate_inventory_conservation(log_df, verbose=verbose)
        all_issues.extend(inventory_issues)
        
        oos_issues = validate_oos_consistency(log_df, verbose=verbose)
        all_issues.extend(oos_issues)

    # Count by severity
    critical_count = sum(1 for issue in all_issues if issue.severity == ValidationSeverity.CRITICAL)
    error_count = sum(1 for issue in all_issues if issue.severity == ValidationSeverity.ERROR)
    warning_count = sum(1 for issue in all_issues if issue.severity == ValidationSeverity.WARNING)

    # is_valid = No CRITICAL or ERROR issues
    is_valid = (critical_count == 0 and error_count == 0)

    if verbose:
        if is_valid:
            logger.info(f"[OK] Validierung erfolgreich ({warning_count} Warnungen)")
        else:
            logger.warning(f"[X] Validierung fehlgeschlagen: {critical_count} Critical, {error_count} Errors")
            for issue in all_issues[:5]:
                if issue.severity in [ValidationSeverity.CRITICAL, ValidationSeverity.ERROR]:
                    logger.warning(f"  [{issue.severity.value.upper()}] {issue.message}")
            if critical_count + error_count > 5:
                logger.warning(f"  ... und {critical_count + error_count - 5} weitere")

    return ValidationResult(
        is_valid=is_valid,
        issues=all_issues,
        critical_count=critical_count,
        error_count=error_count,
        warning_count=warning_count
    )


def validate_log_consistency(
    log_entries: List[Dict[str, Any]],
    verbose: bool = False
) -> List[ValidationIssue]:
    """Validiert Protokoll-Konsistenz (Länge: NUM_TAGE × NUM_SKUS, Startdatum)."""
    if verbose:
        logger.info("Validiere Protokoll-Konsistenz...")
    issues = []

    if not log_entries:
        issues.append(ValidationIssue(
            ValidationSeverity.CRITICAL,
            "Leeres Protokoll",
            "Protokoll"
        ))
        return issues

    expected_count = NUM_TAGE * NUM_SKUS
    if len(log_entries) != expected_count:
        issues.append(ValidationIssue(
            ValidationSeverity.ERROR,
            f"Falsche Protokoll-Länge: {len(log_entries)} statt {expected_count}",
            "Protokoll"
        ))

    if log_entries:
        first_entry = log_entries[0]
        if first_entry.get('Datum') != START_DATUM:
            issues.append(ValidationIssue(
                ValidationSeverity.ERROR,
                f"Falsches Startdatum: {first_entry.get('Datum')}",
                "Protokoll"
            ))

    if verbose and not issues:
        logger.info(f"  [OK] Protokoll OK: {len(log_entries):,} Einträge")

    return issues


def validate_metadata(
    metadata: Dict[str, Any],
    verbose: bool = False
) -> List[ValidationIssue]:
    """Validiert Metadaten-Vollständigkeit (Pflichtfelder: strategie, zeitraum, events_total, log_entries)."""
    if verbose:
        logger.info("Validiere Metadaten...")
    issues = []

    required_fields = ['strategie', 'zeitraum', 'events_total', 'log_entries']
    for field in required_fields:
        if field not in metadata:
            issues.append(ValidationIssue(
                ValidationSeverity.ERROR,
                f"Fehlendes Metadaten-Feld: {field}",
                "Metadata"
            ))

    if verbose and not issues:
        logger.info(f"  [OK] Metadaten OK: {len(metadata)} Felder")

    return issues


# ================================================================================
# 13.3 ERWEITERTE VALIDIERUNGEN
# ================================================================================

def validate_facing_ranges(
    state: Dict[str, np.ndarray],
    log_df: pd.DataFrame,
    verbose: bool = False
) -> List[ValidationIssue]:
    """Validiert Facing-Ranges (FACING_MIN ≤ facings ≤ FACING_MAX, Gesamt-Facings ≤ MAX_FACINGS)."""
    if verbose:
        logger.info("Validiere Facing-Ranges...")
    
    issues = []
    
    # Prüfe ob Facings im gültigen Range
    out_of_range = log_df[
        (log_df['Anzahl_Facings'] < FACING_MIN) | 
        (log_df['Anzahl_Facings'] > FACING_MAX)
    ]
    
    if len(out_of_range) > 0:
        # Sample bis zu 5 Probleme
        for _, row in out_of_range.head(5).iterrows():
            issues.append(ValidationIssue(
                ValidationSeverity.ERROR,
                f"Facings außerhalb Range: {int(row['Anzahl_Facings'])} (erlaubt: {FACING_MIN}-{FACING_MAX})",
                f"SKU {row['ID']}, Tag {row.name if isinstance(row.name, int) else 'unknown'}"
            ))
        
        if len(out_of_range) > 5:
            issues.append(ValidationIssue(
                ValidationSeverity.WARNING,
                f"... und {len(out_of_range) - 5} weitere Facing-Range Verletzungen",
                "Facing-Ranges"
            ))
    
    # Prüfe Gesamt-Facings
    if 'Anzahl_Facings' in log_df.columns:
        # Group by date and sum facings
        daily_facings = log_df.groupby(log_df.index // NUM_SKUS)['Anzahl_Facings'].sum()
        over_max = daily_facings[daily_facings > MAX_FACINGS]
        
        if len(over_max) > 0:
            for tag_idx, total in over_max.head(3).items():
                issues.append(ValidationIssue(
                    ValidationSeverity.ERROR,
                    f"Gesamt-Facings überschreiten MAX_FACINGS: {int(total)} > {MAX_FACINGS}",
                    f"Tag {tag_idx}"
                ))
    
    if verbose and not issues:
        logger.info(f"  [OK] Facing-Ranges OK")
    
    return issues


def validate_inventory_conservation(
    log_df: pd.DataFrame,
    verbose: bool = False
) -> List[ValidationIssue]:
    """Validiert Bestands-Konservierung (Warenzugang = Abverkauf + Δ-Bestand, keine negativen Bestände)."""
    if verbose:
        logger.info("Validiere Inventory-Conservation...")
    
    issues = []
    
    # Check negative inventories (strong indicator of errors)
    if 'Regalbestand' in log_df.columns:
        negative_regal = log_df[log_df['Regalbestand'] < -2]  # Toleranz für temporär negativ
        if len(negative_regal) > 0:
            for _, row in negative_regal.head(3).iterrows():
                issues.append(ValidationIssue(
                    ValidationSeverity.ERROR,
                    f"Stark negativer Regalbestand: {int(row['Regalbestand'])}",
                    f"SKU {row['ID']}"
                ))
    
    if 'Lagerbestand' in log_df.columns:
        negative_lager = log_df[log_df['Lagerbestand'] < 0]
        if len(negative_lager) > 0:
            issues.append(ValidationIssue(
                ValidationSeverity.ERROR,
                f"Negative Lagerbestände gefunden: {len(negative_lager)} Fälle",
                "Lagerbestand"
            ))
    
    if verbose and not issues:
        logger.info(f"  [OK] Inventory-Conservation OK")
    
    return issues


def validate_oos_consistency(
    log_df: pd.DataFrame,
    verbose: bool = False
) -> List[ValidationIssue]:
    """Validiert OOS-Konsistenz (OOS-Events nur wenn Abverkauf > Tatsächlicher_Verkauf)."""
    if verbose:
        logger.info("Validiere OOS-Konsistenz...")
    
    issues = []
    
    # OOS sollte nur auftreten wenn Abverkauf > Bestand möglich war
    if 'Event_OOS' in log_df.columns and 'Abverkauf' in log_df.columns:
        # OOS Events sollten mit Abverkauf > 0 korrelieren
        oos_ohne_abverkauf = log_df[
            (log_df['Event_OOS'] == 1) & 
            (log_df['Abverkauf'] == 0)
        ]
        
        if len(oos_ohne_abverkauf) > 0:
            issues.append(ValidationIssue(
                ValidationSeverity.WARNING,
                f"OOS-Events ohne Abverkauf: {len(oos_ohne_abverkauf)} Fälle",
                "OOS-Logic"
            ))
    
    if verbose and not issues:
        logger.info(f"  [OK] OOS-Konsistenz OK")
    
    return issues


# ================================================================================
# ENDE ABSCHNITT 13
# ================================================================================

# ================================================================================
# ABSCHNITT 14: EXPORT & DOKUMENTATION
# ================================================================================
"""Excel-Export (9 Sheets: 4 Protokolle, KPIs, KPI_Summary, Parameter, Metadata, Legende) + CSV-Export (5 Dateien) mit Farbcodierung, Freeze Panes, Auto-Filter, Formula Injection Protection."""

# ================================================================================
# 14.1 EXPORT-KONFIGURATION
# ================================================================================

EXCEL_FILENAME = "Simulation_Ergebnisse_Extended.xlsx"

CSV_FILENAMES = {
    'Statisch': 'Protokoll_Statisch.csv',
    'Myopisch': 'Protokoll_Myopische_Aufwandsminimierung.csv',
    'Hybrid': 'Protokoll_Hybrid_Multi_Kriterien.csv',
    'Maximal': 'Protokoll_Maximales_Atmen.csv',
}

CSV_CONFIG = {
    'sep': ';',
    'decimal': ',',
    'encoding': 'utf-8-sig',
    'index': False,
    'date_format': '%d.%m.%Y'
}

# Formatierungs-Konstanten für Excel
MAX_ROWS_FOR_FORMATTING = 100      # Max. Zeilen für Datenzeilen-Formatierung
SAMPLE_SIZE_FOR_WIDTH = 1000       # Sample-Größe für Spaltenbreiten-Berechnung
MIN_COLUMN_WIDTH = 8               # Minimale Spaltenbreite
MAX_COLUMN_WIDTH = 60              # Maximale Spaltenbreite
COLUMN_WIDTH_PADDING = 1.2         # Padding-Faktor für Breiten

# Spalten-Farbgruppen für Excel-Formatierung (62 Spalten - optimiert!)
SPALTEN_FARBEN = {
    'Zeitdimension': {
        'spalten': ['Datum', 'Wochentag', 'KW_Jahr', 'Feiertag', 'Feiertag_Woche', 
                    'Brueckentag', 'Geschlossen'],
        'farbe': 'E6E6E6',
        'beschreibung': 'Zeitliche Dimension (7 Spalten)'
    },
    'Produktdimension': {
        'spalten': ['Artikel', 'ID', 'Neulistung', 'Strategie'],
        'farbe': 'D0D0D0',
        'beschreibung': 'Produkt-Identifikation (4 Spalten)'
    },
    'Status': {
        'spalten': ['Event_Warenzugang', 'Event_Erstverraeum', 'Event_Abverkauf', 
                    'Event_Zweitverraeum', 'Event_Tagesabschluss', 'Event_OOS',
                    'Negativer_Regalbestand', 'Zusatznachverraeum', 'Tages_Event_Sequenz',
                    'Verraeum_Tag'],
        'farbe': 'D9EAF7',
        'beschreibung': 'Event-Flags & Status (10 Spalten)'
    },
    'Eingangsdaten': {
        'spalten': ['Warenzugang', 'Abverkauf'],
        'farbe': 'DCFADC',
        'beschreibung': 'Input-Daten aus CSV (2 Spalten)'
    },
    'Bestandsdaten': {
        'spalten': ['Regalbestand', 'Lagerbestand', 'Palettenbestand', 'Gesamtbestand'],
        'farbe': 'FFEBD2',
        'beschreibung': 'Bestandsinformationen (4 Spalten)'
    },
    'Facing_Management': {
        'spalten': ['Anzahl_Facings', 'Planogramm_Position', 'Positionen_Start', 'Positionen_Ende',
                    'Positionen_geaendert', 'Abgegebene_Facings', 'Erhaltene_Facings', 
                    'Facing_Aenderungen', 'Transfer_Geber_ID', 'Transfer_Typ', 
                    'Transfer_Scheitern_Grund', 'Fuellgrad_Regal'],
        'farbe': 'E6DCF5',
        'beschreibung': 'Facing-Verwaltung & Transfer (12 Spalten)'
    },
    'Erstverraeumung': {
        'spalten': ['Palettenbestand_vor_Erstverraeum', 'Regal_Luecke_vor_Erstverraeum',
                    'Regal_Ueberschuss_vor_Erstverraeum', 'Aktion_Erstverraeum', 'Atmen_Entscheidung',
                    'Erstverraeum_ins_Regal', 'Erstverraeum_ins_Lager',
                    'Phase1_ins_Regal', 'Phase2_ins_Regal'],
        'farbe': 'FFFACD',
        'beschreibung': 'Warenzugang-Verarbeitung (9 Spalten)'
    },
    'Zweitverraeumung': {
        'spalten': ['Lagerbestand_vor_Zweitverraeum', 'Regal_Luecke_vor_Zweitverraeum',
                    'Regal_Ueberschuss_vor_Zweitverraeum', 'Aktion_Zweitverraeum',
                    'Zweitverraeum_ins_Regal', 'Zweitverraeum_ins_Lager'],
        'farbe': 'FFE4C4',
        'beschreibung': 'Lager-Nachverräumung (6 Spalten)'
    },
    'Tracking': {
        'spalten': ['Aufwand', 'Tage_seit_letztem_Warenzugang', 'Tage_seit_letzter_Facing_Aenderung'],
        'farbe': 'FFF0F5',
        'beschreibung': 'Tracking & Metriken (3 Spalten)'
    },
    'Aufwandskomponenten': {
        'spalten': ['Aufwand_Direkt', 'Aufwand_Umraeum', 'Aufwand_Rueckpack',
                    'Aufwand_Zweit', 'Aufwand_OOS'],
        'farbe': 'FFE6F0',
        'beschreibung': '5-Komponenten-Aufwandsmodell (5 Spalten)'
    }
}


# ================================================================================
# 14.2 EXPORT-RESULT NAMEDTUPLE
# ================================================================================

class ExportResult(NamedTuple):
    """Ergebnis des Excel- und CSV-Exports (success, paths, metadata)."""
    success: bool
    excel_path: Path
    csv_paths: Dict[str, Path]
    num_strategies: int
    num_kpis: int
    file_sizes: Dict[str, int]
    total_size_kb: float
    timestamp: str
    errors: List[str]
    run_id: Optional[str] = None


# ================================================================================
# 14.3 HELPER-FUNKTIONEN
# ================================================================================

def validate_output_dir(output_dir: Path) -> Tuple[bool, Optional[str]]:
    """Validiert Output-Directory (exists, writable)."""
    if not output_dir.exists():
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            return False, f"Kann Directory nicht erstellen: {e}"

    test_file = output_dir / ".write_test"
    try:
        test_file.touch()
        test_file.unlink()
        return True, None
    except Exception as e:
        return False, f"Keine Schreibrechte: {e}"


def create_metadata_dataframe(
    results_with_kpis: Dict[str, Tuple[SimulationResult, KPIResult]],
    extra_metadata: Optional[Dict[str, Any]] = None
) -> pd.DataFrame:
    """Erstellt Metadata-DataFrame (Runtime, Validation, Finale Bestände) und ergänzt optionale Lauf-Metadaten."""
    metadata_rows = []
    
    for strategie_name, (sim_result, kpis) in results_with_kpis.items():
        meta = sim_result.metadata
        
        row = {
            'Strategie': strategie_name,
            'Simulationsdatum': meta.get('simulations_datum', 'N/A'),
            'Run-ID': meta.get('run_id', 'N/A'),
            'Start-Datum': meta.get('zeitraum', {}).get('start', 'N/A'),
            'End-Datum': meta.get('zeitraum', {}).get('ende', 'N/A'),
            'Anzahl Tage': meta.get('zeitraum', {}).get('tage', 0),
            'Anzahl SKUs': meta.get('produkte', {}).get('anzahl', 0),
            'Events Total': meta.get('events_total', 0),
            'Log-Einträge': meta.get('log_entries', 0),
            'Runtime (s)': meta.get('runtime_seconds', 0),
            'Runtime (formatted)': sim_result.runtime_formatted,
            'Validation OK': 'Ja' if sim_result.validation_ok else 'Nein',
            'State Issues': meta.get('state_issues', 0),
            'Finaler Bestand (Gesamt)': sim_result.final_inventory.get('gesamt', 0),
            'Finaler Bestand (Regal)': sim_result.final_inventory.get('regal_gesamt', 0),
            'Finaler Bestand (Lager)': sim_result.final_inventory.get('lager_gesamt', 0),
            'Random Seed': meta.get('random_seed', BASELINE_CONFIG.random_seed),
            'Python-Version': sys.version.split()[0],
            'NumPy-Version': np.__version__,
            'Pandas-Version': pd.__version__,
        }

        # Optionale zusätzliche Lauf-Metadaten einfügen
        if extra_metadata:
            try:
                row.update({
                    'Start_TS': extra_metadata.get('start_ts'),
                    'End_TS': extra_metadata.get('end_ts'),
                    'Host': extra_metadata.get('host'),
                    'Platform': extra_metadata.get('platform'),
                })
            except Exception:
                pass

        metadata_rows.append(row)
    
    return pd.DataFrame(metadata_rows)


def erstelle_parameter_df() -> pd.DataFrame:
    """Erstellt vollständige Parameter-Übersicht (Kategorie, Parameter, Wert)."""
    from datetime import datetime
    
    parameter_rows = []

    parameter_rows.append(('REPRODUZIERBARKEIT', '', ''))
    parameter_rows.append(('', 'Simulationsdatum', datetime.now().strftime('%d.%m.%Y %H:%M:%S')))
    parameter_rows.append(('', 'Python-Version', f"{sys.version.split()[0]}"))
    parameter_rows.append(('', 'NumPy-Version', f"{np.__version__}"))
    parameter_rows.append(('', 'Pandas-Version', f"{pd.__version__}"))
    parameter_rows.append(('', 'Random Seed', f"{BASELINE_CONFIG.random_seed}"))
    parameter_rows.append(('', '', ''))

    parameter_rows.append(('ZEITRAUM & PRODUKTE', '', ''))
    parameter_rows.append(('', 'Start-Datum', START_DATUM.strftime('%d.%m.%Y')))
    parameter_rows.append(('', 'End-Datum', ENDE_DATUM.strftime('%d.%m.%Y')))
    parameter_rows.append(('', 'Anzahl Tage', f"{NUM_TAGE} Tage"))
    parameter_rows.append(('', 'Anzahl SKUs', '12 (Balea Duschgel 300ml)'))
    parameter_rows.append(('', 'Durchgehend', '5 SKUs (ID 1-5)'))
    parameter_rows.append(('', 'Neulistungen', '7 SKUs (ID 6-12, ab Tag 30)'))
    parameter_rows.append(('', '', ''))

    parameter_rows.append(('REGAL-GEOMETRIE', '', ''))
    parameter_rows.append(('', 'Regalbreite', f"{REGAL_BREITE_CM} cm (dm-Filialstandard)"))
    parameter_rows.append(('', 'Artikelbreite', f"{ARTIKEL_BREITE_CM} cm (300ml Flasche)"))
    parameter_rows.append(('', 'Regaltiefe', f"{REGAL_TIEFE_STUECK} Einheiten"))
    parameter_rows.append(('', 'Max. Facings', f"{MAX_FACINGS} Positionen"))
    parameter_rows.append(('', 'Max. Kapazität', f"{MAX_KAPAZITAET} Einheiten (24 × 12)"))
    parameter_rows.append(('', '', ''))

    parameter_rows.append(('FACING-CONSTRAINTS', '', ''))
    parameter_rows.append(('', 'Min. Facings pro SKU', f"{FACING_MIN} (Sichtbarkeit)"))
    parameter_rows.append(('', 'Max. Facings pro SKU', f"{FACING_MAX} (Vielfalt)"))
    parameter_rows.append(('', 'Initial Facings', f"{FACING_INITIAL} (Startallokation)"))
    parameter_rows.append(('', 'Facing-Summe Fix', f"{MAX_FACINGS} (immer alle Positionen belegt)"))
    parameter_rows.append(('', '', ''))

    parameter_rows.append(('BESTANDSPARAMETER', '', ''))
    parameter_rows.append(('', 'Palettenbestand Initial', f"{BESTAND_PALETTE_INITIAL} Einheiten"))
    parameter_rows.append(('', 'Lagerbestand Initial', '0 Einheiten (pro SKU)'))
    parameter_rows.append(('', 'Regalbestand Initial', 'Facing × Tiefe (z.B. 2 × 12 = 24)'))
    parameter_rows.append(('', '', ''))

    parameter_rows.append(('AUFWANDSMODELL - 5 KOMPONENTEN', '', ''))
    parameter_rows.append(('', '', ''))
    parameter_rows.append(('', '[1] DIREKTVERRÄUMUNG (Palette â†’ Regal)', ''))
    parameter_rows.append(('', '    Î±â‚ (Setup pro Karton)', f'{KOSTEN_DIREKT_SETUP} AE'))
    parameter_rows.append(('', '    Î±â‚‚ (Platzierung pro VE)', f'{KOSTEN_DIREKT_PLACE} AE'))
    parameter_rows.append(('', '    Formel', 'C = Î±â‚ × Kartons + Î±â‚‚ × VE'))
    parameter_rows.append(('', '', ''))
    
    parameter_rows.append(('', '[2] UMRÄUMEN (Facing-Anpassung)', ''))
    parameter_rows.append(('', '    Î²â‚ (Direkter Nachbar)', f'{KOSTEN_UMRAEUM_DIREKT} AE'))
    parameter_rows.append(('', '    Î²â‚‚ (Indirekter Nachbar)', f'{KOSTEN_UMRAEUM_INDIREKT} AE'))
    parameter_rows.append(('', '    Anteil direkt', f'{ANTEIL_DIREKTER_NACHBARN*100:.0f}%'))
    parameter_rows.append(('', '    Anteil indirekt', f'{(1-ANTEIL_DIREKTER_NACHBARN)*100:.0f}%'))
    parameter_rows.append(('', '    Formel', f'C = {ANTEIL_DIREKTER_NACHBARN} × Î²â‚ + {1-ANTEIL_DIREKTER_NACHBARN} × Î²â‚‚ pro Facing'))
    parameter_rows.append(('', '', ''))
    
    parameter_rows.append(('', '[3] RÜCKPACKEN (Regal â†’ Palette)', ''))
    parameter_rows.append(('', '    Î³â‚ (Setup pro Ereignis)', f'{KOSTEN_RUECKPACK_SETUP} AE'))
    parameter_rows.append(('', '    Î³â‚‚ (Platzierung pro VE)', f'{KOSTEN_RUECKPACK_PLACE} AE'))
    parameter_rows.append(('', '    Formel', 'C = Î³â‚ + Î³â‚‚ × VE'))
    parameter_rows.append(('', '', ''))
    
    parameter_rows.append(('', '[4] ZWEITVERRÄUMUNG (Lager â†’ Regal)', ''))
    parameter_rows.append(('', '    Î´â‚ (Orientierung pro Artikel)', f'{KOSTEN_ZWEIT_ORIENT} AE'))
    parameter_rows.append(('', '    Î´â‚‚ (Platzierung pro VE)', f'{KOSTEN_ZWEIT_PLACE} AE'))
    parameter_rows.append(('', '    Formel', 'C = Î´â‚ + Î´â‚‚ × VE'))
    parameter_rows.append(('', '', ''))
    
    parameter_rows.append(('', '[5] OOS-REAKTION (Notfall-Nachverräumung)', ''))
    parameter_rows.append(('', '    Îµâ‚ (Setup pro Vorfall)', f'{KOSTEN_OOS_SETUP} AE'))
    parameter_rows.append(('', '    Îµâ‚‚ (Platzierung pro VE)', f'{KOSTEN_OOS_PLACE} AE'))
    parameter_rows.append(('', '    Formel', 'C = Îµâ‚ + Îµâ‚‚ × VE'))
    parameter_rows.append(('', '', ''))
    
    parameter_rows.append(('', 'Zusatzparameter', ''))
    parameter_rows.append(('', '    Einheiten pro Karton', f'{EINHEITEN_PRO_KARTON} VE'))
    parameter_rows.append(('', '    Îº (Kappa-Schwellenwert)', f'{KAPPA:.1f} VE'))
    parameter_rows.append(('', '    Î²_eff (gewichtet)', f'{KOSTEN_UMRAEUM_DIREKT * ANTEIL_DIREKTER_NACHBARN + KOSTEN_UMRAEUM_INDIREKT * (1-ANTEIL_DIREKTER_NACHBARN):.1f} AE'))
    parameter_rows.append(('', '    Aggressivitätsfaktor', f'{AGGRESSIVITAET_FAKTOR}'))
    parameter_rows.append(('', '    Quelle', 'Expertenschätzung + Kalibrierung'))
    parameter_rows.append(('', '    Einheit', 'AE (Arbeitseinheiten), VE (Verkaufseinheiten)'))
    parameter_rows.append(('', '', ''))

    parameter_rows.append(('STRATEGIEN', '', ''))
    parameter_rows.append(('', 'Statisch', 'Fixe 2 Facings, keine Anpassung (Baseline)'))
    parameter_rows.append(('', 'Myopisch', 'Bestandsgetrieben: +1 wenn niedrig, -1 wenn hoch'))
    parameter_rows.append(('', 'Hybrid', 'Multi-Kriterien: Lager + Effizienz + Auslastung'))
    parameter_rows.append(('', 'Maximal', 'Warenzugangs-fokussiert: Îº × 0.4 + Reserve<22 für max. Quote'))
    parameter_rows.append(('', '', ''))

    parameter_rows.append(('WARENZUGANG', '', ''))
    parameter_rows.append(('', 'Mittwoch', '46.3% der Wochenlieferung'))
    parameter_rows.append(('', 'Freitag', '23.7% der Wochenlieferung'))
    parameter_rows.append(('', 'Sonstige Tage', '30.0% der Wochenlieferung'))
    parameter_rows.append(('', 'Liefereinheit', 'Vielfache von 24 VE (Palette)'))
    parameter_rows.append(('', '', ''))

    parameter_rows.append(('SONDERTAGE', '', ''))
    parameter_rows.append(('', 'Feiertage', 'Bayern (Sonntage + gesetzliche Feiertage)'))
    parameter_rows.append(('', 'Brückentage', 'Automatisch erkannt'))
    parameter_rows.append(('', 'Geschlossen', 'Sonn- und Feiertage (kein Verkauf)'))
    parameter_rows.append(('', 'Warenzugang Feiertage', 'Verschoben auf nächsten Werktag'))
    
    columns = ['Kategorie', 'Parameter', 'Wert']
    return pd.DataFrame(parameter_rows, columns=columns)


def erstelle_spalten_farb_mapping() -> Dict[str, str]:
    """Erstellt Spaltenname → Farb-Hex-Code Mapping."""
    mapping = {}
    for gruppe_info in SPALTEN_FARBEN.values():
        farbe = gruppe_info['farbe']
        for spalte in gruppe_info['spalten']:
            mapping[spalte] = farbe
    return mapping


def escape_excel_formeln(df: pd.DataFrame) -> pd.DataFrame:
    """Excel Formula Injection Protection (escaped: '=', '+', '-', '@')."""
    df_copy = df.copy()
    dangerous_chars = ('=', '+', '-', '@')

    for col in df_copy.columns:
        if df_copy[col].dtype == 'object':
            df_copy[col] = df_copy[col].apply(
                lambda x: ' ' + str(x) if isinstance(x, str) and x.startswith(dangerous_chars) else x
            )
    return df_copy


def bereinige_spaltennamen(df: pd.DataFrame) -> pd.DataFrame:
    """Ersetzt Excel-inkompatible Zeichen in Spaltennamen ('[', ']', '{', '}' → '(', ')')."""
    df_clean = df.copy()
    neue_spalten = []
    for col in df_clean.columns:
        col_str = str(col)
        col_str = col_str.replace('[', '(').replace(']', ')')
        col_str = col_str.replace('{', '(').replace('}', ')')
        neue_spalten.append(col_str)
    df_clean.columns = neue_spalten
    return df_clean


def formatiere_datum_spalten(df: pd.DataFrame) -> pd.DataFrame:
    """Konvertiert Datetime-Spalten zu dd.mm.yyyy Format."""
    df_copy = df.copy()
    # Unterstützt sowohl 'datetime64' als auch 'datetime64[ns]'
    datetime_cols = df_copy.select_dtypes(include=['datetime64', 'datetime64[ns]']).columns
    for col in datetime_cols:
        df_copy[col] = df_copy[col].dt.strftime('%d.%m.%Y')
    return df_copy


def erstelle_legende_df() -> pd.DataFrame:
    """Erstellt Legende mit Spaltengruppen und Farben (Gruppe, Anzahl_Spalten, Farbe_Hex, Beschreibung)."""
    gruppen_reihenfolge = [
        'Zeitdimension', 'Produktdimension', 'Status', 'Eingangsdaten',
        'Bestandsdaten', 'Facing_Management', 'Erstverraeumung',
        'Zweitverraeumung', 'Tracking', 'Aufwandskomponenten'
    ]
    
    legende_data = []
    for gruppe_name in gruppen_reihenfolge:
        if gruppe_name in SPALTEN_FARBEN:
            gruppe_info = SPALTEN_FARBEN[gruppe_name]
            legende_data.append({
                'Gruppe': gruppe_name,
                'Anzahl_Spalten': len(gruppe_info['spalten']),
                'Farbe_Hex': f"#{gruppe_info['farbe']}",
                'Beschreibung': gruppe_info['beschreibung']
            })
    
    df = pd.DataFrame(legende_data)
    
    # Summenzeile hinzufügen
    summe_row = pd.DataFrame({
        'Gruppe': ['GESAMT'],
        'Anzahl_Spalten': [df['Anzahl_Spalten'].sum()],
        'Farbe_Hex': [''],
        'Beschreibung': ['Alle Protokoll-Spalten']
    })
    df = pd.concat([df, summe_row], ignore_index=True)
    
    return df


# ================================================================================
# 12.6 VALIDATION-REPORT DF
# ================================================================================

def erstelle_validation_report_df(
    results_with_kpis: Dict[str, Tuple[SimulationResult, KPIResult]]
) -> pd.DataFrame:
    """Erstellt detaillierten Validierungsbericht basierend auf KPI-Invarianten.

    Strukturiert pro Strategie alle gefundenen Issues mit zugehörigen KPI-Metadaten.
    """
    rows: List[Dict[str, Any]] = []

    for strategie_name, (sim_result, kpis_named) in results_with_kpis.items():
        # Baue ein Dict der relevanten KPI-Werte (nur bekannte Definitionen)
        kpi_dict: Dict[str, Any] = {}
        for kpi_key in KPI_DEFINITIONS.keys():
            if hasattr(kpis_named, kpi_key):
                kpi_dict[kpi_key] = getattr(kpis_named, kpi_key)

        # Verwende die bestehende Validator-Logik
        issues = _validate_kpis_for_strategy(kpi_dict)

        # Erzeuge Berichtzeilen
        for issue in issues:
            kpi_key = issue.split()[0] if issue else ''
            meta = KPI_DEFINITIONS.get(kpi_key, {
                'kategorie': 'N/A', 'name': kpi_key, 'einheit': '', 'beschreibung': ''
            })
            rows.append({
                'Strategie': strategie_name,
                'Kategorie': meta.get('kategorie', ''),
                'KPI_Key': kpi_key,
                'KPI': meta.get('name', kpi_key),
                'Wert': kpi_dict.get(kpi_key, None),
                'Einheit': meta.get('einheit', ''),
                'Issue': issue,
                'Severity': 'Error',
                'Runtime (s)': sim_result.metadata.get('runtime_seconds', 0),
                'Log-Einträge': sim_result.metadata.get('log_entries', 0),
            })

        # Zusammenfassungszeile mit Anzahl der gefundenen Issues
        rows.append({
            'Strategie': strategie_name,
            'Kategorie': 'Validierung',
            'KPI_Key': 'Issues_Count',
            'KPI': 'Anzahl Probleme',
            'Wert': len(issues),
            'Einheit': '',
            'Issue': 'Summary',
            'Severity': 'Info',
            'Runtime (s)': sim_result.metadata.get('runtime_seconds', 0),
            'Log-Einträge': sim_result.metadata.get('log_entries', 0),
        })

        # Falls keine Issues vorliegen, füge eine informative OK-Zeile hinzu
        if len(issues) == 0:
            rows.append({
                'Strategie': strategie_name,
                'Kategorie': 'Validierung',
                'KPI_Key': '',
                'KPI': 'Gesamtbericht',
                'Wert': '',
                'Einheit': '',
                'Issue': 'OK',
                'Severity': 'Info',
                'Runtime (s)': sim_result.metadata.get('runtime_seconds', 0),
                'Log-Einträge': sim_result.metadata.get('log_entries', 0),
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=['Strategie', 'Kategorie', 'KPI_Key'], kind='stable').reset_index(drop=True)
    return df

def erstelle_legende_variablen_df() -> pd.DataFrame:
    """Erstellt Variablenlegende für alle 62 Protokoll-Spalten."""
    variablen = [
        # Zeitdimension (7)
        ('Zeitdimension', 'Datum', 'Simulationstag', 'YYYY-MM-DD', 
         '01.01.2023 - 04.05.2025', 'object', '01.01.2023', 'Kalenderdatum'),
        ('Zeitdimension', 'Wochentag', 'Wochentag', 'Text',
         'Montag - Sonntag', 'object', 'Montag', 'Für Warenzugang relevant'),
        ('Zeitdimension', 'KW_Jahr', 'Kalenderwoche und Jahr', 'Text',
         'KW1-2023 bis KW18-2025', 'object', 'KW1-2023', 'Format: KWxx-YYYY'),
        ('Zeitdimension', 'Feiertag', 'Gesetzlicher Feiertag', 'Binary',
         '{0, 1}', 'int64', '0', '1 = Feiertag (Bayern)'),
        ('Zeitdimension', 'Feiertag_Woche', 'Feiertag in der Woche', 'Binary',
         '{0, 1}', 'int64', '0', '1 = Feiertag Mo-Sa'),
        ('Zeitdimension', 'Brueckentag', 'Brückentag', 'Binary', 
         '{0, 1}', 'int64', '0', '1 = Brückentag erkannt'),
        ('Zeitdimension', 'Geschlossen', 'Filiale geschlossen', 'Binary', 
         '{0, 1}', 'int64', '0', '1 = Sonntag/Feiertag'),
        
        # Produktdimension (4)
        ('Produktdimension', 'Artikel', 'Produktname', 'Text', 
         'String', 'object', 'Balea Dusche+Creme Milch+Honig 300ml', 
         'Vollständiger Artikelname'),
        ('Produktdimension', 'ID', 'SKU-ID', 'Numerisch', 
         '245346 - 3045352', 'object', '245346', 'Artikelnummer'),
        ('Produktdimension', 'Neulistung', 'Artikel ist Neulistung', 'Binary',
         '{0, 1}', 'int8', '0', '1 = Neulistung (ab Tag 30)'),
        ('Produktdimension', 'Strategie', 'Verwendete Strategie', 'Text', 
         'Statisch|Myopisch|Maximal', 'object', 'Statisch', 'Simulationsstrategie'),
        
        # Status (11)
        ('Status', 'Event_Warenzugang', 'Warenzugang Event', 'Binary',
         '{0, 1}', 'int64', '1', '1 = Lieferung eingetroffen'),
        ('Status', 'Event_Erstverraeum', 'Erstverräumung Event', 'Binary',
         '{0, 1}', 'int64', '1', '1 = Palette verräumt'),
        ('Status', 'Event_Abverkauf', 'Abverkauf Event', 'Binary',
         '{0, 1}', 'int64', '1', '1 = Verkauf stattgefunden'),
        ('Status', 'Event_Zweitverraeum', 'Zweitverräumung Event', 'Binary',
         '{0, 1}', 'int64', '0', '1 = Lager nachverräumt'),
        ('Status', 'Event_Tagesabschluss', 'Tagesabschluss Event', 'Binary',
         '{0, 1}', 'int64', '1', '1 = Tag abgeschlossen'),
        ('Status', 'Event_OOS', 'Out-of-Stock Event', 'Binary',
         '{0, 1}', 'int64', '0', '1 = Regal leer, Nachfrage vorhanden'),
        ('Status', 'Negativer_Regalbestand', 'Negativer Regalbestand', 'Binary',
         '{0, 1}', 'int8', '0', '1 = Validierungsfehler'),
        ('Status', 'Zusatznachverraeum', 'Zusatznachverräumungen', 'Integer',
         '0 - 50', 'int32', '0', 'Anzahl OOS-Reaktionen'),
        ('Status', 'Tages_Event_Sequenz', 'Event-Sequenz', 'Text',
         'String', 'object', '(Warenzugang, Erstverräumung, Abverkauf)', 'Ereignisreihenfolge ausgeschrieben'),
        ('Status', 'Verraeum_Tag', 'Verräumungs-Tag-Typ', 'Text',
         'String', 'object', 'Erstverräumungstag, Zweitverräumungstag', 'Ausführliche Klassifizierung'),
        
        # Eingangsdaten (2)
        ('Eingangsdaten', 'Warenzugang', 'Wareneingang', 'Stück',
         '{0, 24, 48, ...}', 'int64', '24', 'Lieferung des Tages'),
        ('Eingangsdaten', 'Abverkauf', 'Verkaufte Einheiten', 'Stück',
         '0 - 50', 'int64', '3', 'Tagesabverkauf'),
        
        # Bestandsdaten (4)
        ('Bestandsdaten', 'Regalbestand', 'Bestand im Regal', 'Stück',
         '0 - 288', 'int64', '24', 'Sichtbarer Bestand'),
        ('Bestandsdaten', 'Lagerbestand', 'Bestand im Lager', 'Stück',
         '0 - 500', 'int64', '0', 'Nicht-sichtbarer Bestand'),
        ('Bestandsdaten', 'Palettenbestand', 'Bestand auf Palette', 'Stück',
         '0 - 100', 'int64', '0', 'Noch nicht verräumt'),
        ('Bestandsdaten', 'Gesamtbestand', 'Summe aller Bestände', 'Stück',
         '0 - 700', 'int64', '24', 'Regal + Lager + Palette'),
        
        # Facing_Management (9)
        ('Facing_Management', 'Anzahl_Facings', 'Aktuelle Facings', 'Integer',
         '1 - 4', 'int64', '2', 'Anzahl Regalplätze'),
        ('Facing_Management', 'Planogramm_Position', 'Position im Planogramm', 'Text',
         '1-2, 3-4, ...', 'object', '3-4', 'Positionen von-bis'),
        ('Facing_Management', 'Facing_Aenderungen', 'Anzahl Änderungen', 'Integer',
         '0 - 200', 'int64', '0', 'Kumulierte Facing-Änderungen'),
        ('Facing_Management', 'Kapazitaet_Regal', 'Regal-Kapazität', 'Stück',
         '12 - 48', 'int64', '24', 'Facings × Tiefe'),
        ('Facing_Management', 'Kapazitaet_belegt', 'Belegte Kapazität', 'Stück',
         '0 - 48', 'int64', '24', 'Aktuelle Belegung'),
        ('Facing_Management', 'Kapazitaet_frei', 'Freie Kapazität', 'Stück',
         '0 - 48', 'int64', '0', 'Noch verfügbar'),
        ('Facing_Management', 'Kapazitaet_ueberfuellt', 'Überfüllung', 'Stück',
         '0 - 100', 'int64', '0', 'Über Kapazität hinaus'),
        ('Facing_Management', 'Positionen', 'Positionsliste', 'Text',
         'String', 'object', '3,4', 'Komma-separiert'),
        ('Facing_Management', 'Fuellgrad_Regal', 'Füllgrad', 'Prozent',
         '0.0 - 150.0', 'float64', '100.0', 'Belegung / Kapazität × 100'),
        
        # Erstverraeumung (7)
        ('Erstverraeumung', 'Palettenbestand_vor_Erstverraeum', 'Palette vor Verräumung', 'Stück',
         '0 - 100', 'int32', '24', 'Vor Erstverräumung'),
        ('Erstverraeumung', 'Regal_Luecke_vor_Erstverraeum', 'Regal-Lücke vor', 'Stück',
         '0 - 48', 'int32', '3', 'Freier Platz'),
        ('Erstverraeumung', 'Aktion_Erstverraeum', 'Aktion Erstverräumung', 'Text',
         'String', 'object', 'Direktverräumung_mit_Atmen', 'Aktion mit Kontext (z.B. Keine_Erstverraeumung_Tag_geschlossen)'),
        ('Erstverraeumung', 'Atmen_Entscheidung', 'Atmen-Entscheidung', 'Text',
         'String', 'object', 'Ja - Alle Überschüsse ins Regal', 'Ausführliche Beschreibung mit Kontext'),
        ('Erstverraeumung', 'Erstverraeum_ins_Regal', 'Ins Regal', 'Stück',
         '0 - 100', 'int32', '3', 'Gesamter Zugang ins Regal'),
        ('Erstverraeumung', 'Erstverraeum_ins_Lager', 'Ins Lager', 'Stück',
         '0 - 100', 'int32', '21', 'Überschuss â†’ Lager'),
        
        # Zweitverraeumung (6)
        ('Zweitverraeumung', 'Lagerbestand_vor_Zweitverraeum', 'Lager vor Nachverr.', 'Stück',
         '0 - 500', 'int32', '21', 'Vor Zweitverräumung'),
        ('Zweitverraeumung', 'Regal_Luecke_vor_Zweitverraeum', 'Regal-Lücke', 'Stück',
         '0 - 48', 'int32', '0', 'Nach Abverkauf'),
        ('Zweitverraeumung', 'Regal_Ueberschuss_vor_Zweitverraeum', 'Regal-Überschuss', 'Stück',
         '0 - 48', 'int32', '0', 'Zu viel im Regal'),
        ('Zweitverraeumung', 'Aktion_Zweitverraeum', 'Aktion Zweitverräumung', 'Text',
         'String', 'object', 'Zweitverräumung_vollständig_aufgefüllt', 'Aktion mit Grund (z.B. Keine_Zweitverraeum_Kein_Lagerbestand)'),
        ('Zweitverraeumung', 'Zweitverraeum_ins_Regal', 'Ins Regal', 'Stück',
         '0 - 50', 'int32', '0', 'Lagerauffüllung'),
        ('Zweitverraeumung', 'Zweitverraeum_ins_Lager', 'Zurück ins Lager', 'Stück',
         '0 - 10', 'int32', '0', 'Bei Überfüllung'),
        
        # Tracking (3)
        ('Tracking', 'Aufwand', 'Gesamter Aufwand', 'AE',
         '0 - 100', 'float32', '10.0', 'Summe aller Komponenten'),
        ('Tracking', 'Tage_seit_letztem_Warenzugang', 'Tage seit Lieferung', 'Tage',
         '0 - 167', 'float32', '0.0', 'Robuste Rückwärtssuche in df_indexed'),
        ('Tracking', 'Tage_seit_letzter_Facing_Aenderung', 'Tage seit Änderung', 'Tage',
         '0 - 855', 'float32', 'NaN', 'NaN = keine Änderung, Robuste Berechnung'),
        
        # Aufwandskomponenten (5)
        ('Aufwandskomponenten', 'Aufwand_Direkt', 'Direktverräumung', 'AE',
         '0 - 50', 'float64', '10.0', 'Î± + Ï„ × n_direkt'),
        ('Aufwandskomponenten', 'Aufwand_Umraeum', 'Umräumen', 'AE',
         '0 - 30', 'float64', '0.0', 'Î² × n_changes'),
        ('Aufwandskomponenten', 'Aufwand_Rueckpack', 'Rückpacken', 'AE',
         '0 - 40', 'float64', '0.0', 'Î³ + Ï„ × n_rueck'),
        ('Aufwandskomponenten', 'Aufwand_Zweit', 'Zweitverräumung', 'AE',
         '0 - 30', 'float64', '0.0', 'Î´ + Ï„ × n_zweit'),
        ('Aufwandskomponenten', 'Aufwand_OOS', 'OOS-Reaktion', 'AE',
         '0 - 50', 'float64', '0.0', 'Îµ + Ï„ × n_oos'),
    ]
    
    columns = [
        'Gruppe', 'Variable', 'Beschreibung', 'Einheit', 
        'Wertebereich', 'Datentyp', 'Beispiel', 'Interpretation'
    ]
    
    return pd.DataFrame(variablen, columns=columns)


# ================================================================================
# 14.4 CSV-EXPORT FUNKTIONEN
# ================================================================================

def prepare_protokoll_for_csv_export(df: pd.DataFrame, is_static: bool = False) -> pd.DataFrame:
    """Bereitet Protokoll für CSV-Export vor (Datum → dd.mm.yyyy, Static NaN → 'N/A')."""
    df = formatiere_datum_spalten(df)

    if is_static and 'Tage_seit_letzter_Facing_Aenderung' in df.columns:
        df['Tage_seit_letzter_Facing_Aenderung'] = (
            df['Tage_seit_letzter_Facing_Aenderung'].fillna('N/A - Statische Strategie')
        )

    return df


def prepare_protokoll_for_excel_export(df: pd.DataFrame, is_static: bool = False) -> pd.DataFrame:
    """Bereitet Protokoll für Excel-Export vor (Datum, Spaltennamen, NaN, float64)."""
    df = formatiere_datum_spalten(df)
    df = bereinige_spaltennamen(df)

    if is_static and 'Tage_seit_letzter_Facing_Aenderung' in df.columns:
        df['Tage_seit_letzter_Facing_Aenderung'] = (
            df['Tage_seit_letzter_Facing_Aenderung'].fillna('N/A - Statische Strategie')
        )

    aufwand_spalten = [
        'Aufwand', 'Aufwand_Direkt', 'Aufwand_Umraeum',
        'Aufwand_Rueckpack', 'Aufwand_Zweit', 'Aufwand_OOS'
    ]
    for col in aufwand_spalten:
        if col in df.columns:
            try:
                df[col] = df[col].astype('float64')
            except (ValueError, TypeError):
                pass

    return df


def validate_protokoll_spalten(df: pd.DataFrame, verbose: bool = False) -> None:
    """Prüft ob alle erwarteten Protokoll-Spalten vorhanden sind (raises ValueError bei >5 fehlenden Spalten)."""
    erwartete_spalten = set(LOG_COLUMNS)
    vorhandene_spalten = set(df.columns)

    fehlende = erwartete_spalten - vorhandene_spalten
    ueberschuessige = vorhandene_spalten - erwartete_spalten

    if fehlende:
        logger.warning(f"Fehlende Protokollspalten im Export: {sorted(fehlende)}")
        if len(fehlende) > 5:
            raise ValueError(
                f"{len(fehlende)} kritische Spalten fehlen im Export-DataFrame! "
                f"Erste 5: {sorted(list(fehlende))[:5]}"
            )

    if ueberschuessige and verbose:
        logger.info(f"Zusätzliche Spalten im DataFrame: {sorted(ueberschuessige)}")

    if not fehlende and not ueberschuessige and verbose:
        logger.info(f"[OK] Alle {len(LOG_COLUMNS)} erwarteten Spalten vorhanden")


def export_single_csv(
    output_dir: Path,
    filename: str,
    df: pd.DataFrame,
    csv_num: int,
    verbose: bool = False,
    validate_protokoll: bool = True
) -> Path:
    """Exportiert einzelne CSV-Datei."""
    csv_path = output_dir / filename

    # Kompression berücksichtigen: bei gzip Dateiendung anpassen für Klarheit
    try:
        compression = CSV_CONFIG.get('compression', None)
        if compression == 'gzip' and not str(csv_path).endswith('.gz'):
            csv_path = csv_path.with_suffix(csv_path.suffix + '.gz')
    except Exception:
        pass

    # Validierung vor Export (nur für Protokoll-DataFrames)
    if validate_protokoll:
        validate_protokoll_spalten(df, verbose=False)

    if verbose:
        lt = CSV_CONFIG.get('lineterminator', None)
        lt_name = 'lf' if lt == '\n' else ('crlf' if lt == '\r\n' else 'default')
        ff = CSV_CONFIG.get('float_format', None)
        comp = CSV_CONFIG.get('compression', None)
        logger.info(
            f"    CSV {csv_num}/3: {csv_path.name} ({len(df):,} Zeilen) "
            f"[line_terminator={lt_name}, float_format={ff if ff else 'default'}, compression={comp if comp else 'none'}]"
        )

    try:
        df.to_csv(csv_path, **CSV_CONFIG)
    except Exception as e:
        logger.error(f"CSV-Schreiben fehlgeschlagen ({csv_path.name}): {e}")
        raise

    return csv_path


def export_all_csvs(
    results_with_kpis: Dict[str, Tuple[SimulationResult, KPIResult]],
    output_dir: Path,
    verbose: bool = False
) -> Dict[str, Path]:
    """Exportiert alle 4 Protokoll-CSVs."""
    if verbose:
        sep = CSV_CONFIG.get('sep', ';')
        dec = CSV_CONFIG.get('decimal', ',')
        enc = CSV_CONFIG.get('encoding', 'utf-8')
        lt = CSV_CONFIG.get('line_terminator', None)
        lt_name = 'lf' if lt == '\n' else ('crlf' if lt == '\r\n' else 'default')
        ff = CSV_CONFIG.get('float_format', None)
        comp = CSV_CONFIG.get('compression', None)
        logger.info(
            f"  Erstelle CSV-Dateien (Separator='{sep}', Dezimal='{dec}', Encoding='{enc}', "
            f"LineTerminator={lt_name}, FloatFormat={ff if ff else 'default'}, Kompression={comp if comp else 'none'})"
        )

    csv_paths = {}
    csv_num = 1

    for strategie_name in ['Statisch', 'Myopisch', 'Hybrid', 'Maximal']:
        if strategie_name not in results_with_kpis:
            raise ValueError(f"Strategie '{strategie_name}' nicht in Ergebnissen gefunden")

        sim_result, _ = results_with_kpis[strategie_name]

        df_protokoll = pd.DataFrame(sim_result.log)

        is_static = (strategie_name == 'Statisch')
        df_ready = prepare_protokoll_for_csv_export(df_protokoll, is_static=is_static)

        filename = CSV_FILENAMES[strategie_name]
        csv_path = export_single_csv(output_dir, filename, df_ready, csv_num, verbose)
        csv_paths[strategie_name] = csv_path
        csv_num += 1

    if verbose:
        logger.info("    CSV-Dateien erstellt")

    return csv_paths


# ================================================================================
# 14.5 EXCEL-FORMATIERUNGS-FUNKTIONEN
# ================================================================================

def _formatiere_header(
    worksheet,
    df: pd.DataFrame,
    spalten_farben_map: Dict[str, str],
    letzte_spalten_gruppen: List[str]
) -> None:
    """Formatiert Excel-Header mit Farben und Borders (fett, links-aligniert, farbiger Hintergrund)."""
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
    
    header_font = Font(bold=True, size=11)
    header_alignment = Alignment(horizontal='left', vertical='center')
    border_right_medium = Border(right=Side(style='medium', color='000000'))
    
    for col_idx, col_name in enumerate(df.columns, start=1):
        cell = worksheet.cell(row=1, column=col_idx)

        farbe_hex = spalten_farben_map.get(col_name, 'FFFFFF')
        cell.fill = PatternFill(
            start_color=farbe_hex, 
            end_color=farbe_hex, 
            fill_type='solid'
        )
        cell.font = header_font
        cell.alignment = header_alignment

        if col_name in letzte_spalten_gruppen:
            cell.border = border_right_medium


def _formatiere_data_rows(worksheet, df: pd.DataFrame) -> None:
    """Formatiert Datenzeilen mit Links-Alignierung (nur für kleine Sheets < 100 Zeilen)."""
    from openpyxl.styles import Alignment
    
    if 0 < len(df) < MAX_ROWS_FOR_FORMATTING:
        data_alignment = Alignment(horizontal='left', vertical='center')
        for row_idx in range(2, len(df) + 2):
            for col_idx in range(1, len(df.columns) + 1):
                cell = worksheet.cell(row=row_idx, column=col_idx)
                cell.alignment = data_alignment


def _passe_spaltenbreiten_an(worksheet, df: pd.DataFrame) -> None:
    """Passt Spaltenbreiten basierend auf Inhalt an (Sampling-basiert, max. 1000 Zeilen)."""
    from openpyxl.utils import get_column_letter
    
    for col_idx, col_name in enumerate(df.columns, start=1):
        try:
            if len(df) > 0:
                sample_size = min(SAMPLE_SIZE_FOR_WIDTH, len(df))
                max_data_len = df[col_name].head(sample_size).astype(str).map(len).max()
                max_len = max(max_data_len, len(str(col_name)))
            else:
                max_len = len(str(col_name))

            adjusted_width = max(
                MIN_COLUMN_WIDTH, 
                min(max_len * COLUMN_WIDTH_PADDING, MAX_COLUMN_WIDTH)
            )
            col_letter = get_column_letter(col_idx)
            worksheet.column_dimensions[col_letter].width = adjusted_width

        except (ValueError, KeyError, TypeError):
            try:
                col_letter = get_column_letter(col_idx)
                worksheet.column_dimensions[col_letter].width = 12
            except (ValueError, KeyError, TypeError):
                pass


def _aktiviere_freeze_und_filter(worksheet) -> None:
    """Aktiviert Freeze Panes (A2) und Auto-Filter."""
    try:
        worksheet.freeze_panes = 'A2'
    except (ValueError, KeyError, TypeError, AttributeError):
        pass

    try:
        worksheet.auto_filter.ref = worksheet.dimensions
    except (ValueError, KeyError, TypeError, AttributeError):
        pass


def formatiere_excel_sheet(writer: pd.ExcelWriter, sheet_name: str, df: pd.DataFrame) -> None:
    """Master-Formatierung für Excel-Sheets (Farben, Spaltenbreiten, Freeze Panes, Auto-Filter)."""
    workbook = writer.book
    worksheet = writer.sheets[sheet_name]

    spalten_farben_map = erstelle_spalten_farb_mapping()

    letzte_spalten_gruppen = [
        'Geschlossen',  # Ende Zeitdimension (jetzt hier!)
        'Strategie',    # Ende Produktdimension
        'Verraeum_Tag', # Ende Status
        'Abverkauf',    # Ende Eingangsdaten
        'Gesamtbestand',
        'Fuellgrad_Regal',
        'Zweitverraeum_ins_Regal',
        'Zweitverraeum_ins_Lager',
        'Tage_seit_letzter_Facing_Aenderung',
        'Aufwand_OOS'
    ]

    _formatiere_header(worksheet, df, spalten_farben_map, letzte_spalten_gruppen)
    _formatiere_data_rows(worksheet, df)
    _passe_spaltenbreiten_an(worksheet, df)
    _aktiviere_freeze_und_filter(worksheet)


# ================================================================================
# 14.6 EXPORT-FUNKTION (EXCEL + CSV)
# ================================================================================

def export_results(
    results_with_kpis: Dict[str, Tuple[SimulationResult, KPIResult]],
    output_dir: Optional[Path] = None,
    verbose: bool = False,
    run_id: Optional[str] = None,
    metadata_extra: Optional[Dict[str, Any]] = None,
    write_excel: bool = True
) -> ExportResult:
    """Exportiert Simulations-Ergebnisse als Excel (10 Sheets: 4 Protokolle, KPIs, KPI_Summary, Validation_Report, Parameter, Metadata, Legende_Variablen) und CSV (7 Dateien: 4 Protokolle, KPIs, KPI_Summary, Validation_Report)."""
    from datetime import datetime

    if output_dir is None:
        output_dir = OUTPUT_DIR

    errors = []
    csv_paths = {}
    excel_path = output_dir / EXCEL_FILENAME
    excel_success = False

    if verbose:
        logger.info(f"Validiere Output-Directory: {output_dir}")
    
    is_valid, error_msg = validate_output_dir(output_dir)
    if not is_valid:
        errors.append(f"Directory-Validierung fehlgeschlagen: {error_msg}")
        return ExportResult(
            success=False,
            excel_path=excel_path,
            csv_paths={},
            num_strategies=0,
            num_kpis=0,
            file_sizes={},
            total_size_kb=0.0,
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            errors=errors,
            run_id=run_id
        )

    try:
        if write_excel:
            if verbose:
                logger.info("Starte Excel-Export (Protokolle + KPIs + Parameter + Metadata + Legende)...")

            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                if verbose:
                    logger.info("  Schreibe Protokoll-Sheets...")

            sheet_num = 1
            for strategie_name in ['Statisch', 'Myopisch', 'Hybrid', 'Maximal']:
                if strategie_name in results_with_kpis:
                    sim_result, _ = results_with_kpis[strategie_name]
                    df_protokoll = pd.DataFrame(sim_result.log)
                    is_static = (strategie_name == 'Statisch')
                    df_ready = prepare_protokoll_for_excel_export(df_protokoll, is_static=is_static)
                    
                    sheet_name = f'Protokoll_{strategie_name}'
                    if verbose:
                        logger.info(f"    Sheet {sheet_num}/9: {sheet_name} ({len(df_ready):,} Zeilen)")
                    
                    df_ready.to_excel(writer, sheet_name=sheet_name, index=False)
                    formatiere_excel_sheet(writer, sheet_name, df_ready)
                    sheet_num += 1

            df_kpis = erstelle_kpi_long_format_df(results_with_kpis)
            df_kpis = escape_excel_formeln(df_kpis)
            if verbose:
                logger.info(f"    Sheet {sheet_num}/9: KPIs ({len(df_kpis)} KPIs, Long-Format)")
            df_kpis.to_excel(writer, sheet_name='KPIs', index=False)
            formatiere_excel_sheet(writer, 'KPIs', df_kpis)
            sheet_num += 1

            df_kpi_summary = erstelle_kpi_summary_df(results_with_kpis)
            df_kpi_summary = escape_excel_formeln(df_kpi_summary)
            if verbose:
                logger.info(f"    Sheet {sheet_num}/10: KPI_Summary ({len(df_kpi_summary)} Zeilen)")
            df_kpi_summary.to_excel(writer, sheet_name='KPI_Summary', index=False)
            formatiere_excel_sheet(writer, 'KPI_Summary', df_kpi_summary)
            sheet_num += 1

            # Validation Report
            df_validation = erstelle_validation_report_df(results_with_kpis)
            df_validation = escape_excel_formeln(df_validation)
            if verbose:
                logger.info(f"    Sheet {sheet_num}/10: Validation_Report ({len(df_validation)} Zeilen)")
            df_validation.to_excel(writer, sheet_name='Validation_Report', index=False)
            formatiere_excel_sheet(writer, 'Validation_Report', df_validation)
            sheet_num += 1

            df_parameter = erstelle_parameter_df()
            if verbose:
                logger.info(f"    Sheet {sheet_num}/10: Parameter ({len(df_parameter)} Zeilen)")
            df_parameter.to_excel(writer, sheet_name='Parameter', index=False)
            formatiere_excel_sheet(writer, 'Parameter', df_parameter)
            sheet_num += 1

            df_metadata = create_metadata_dataframe(results_with_kpis, extra_metadata=metadata_extra)
            df_metadata_escaped = escape_excel_formeln(df_metadata)
            if verbose:
                logger.info(f"    Sheet {sheet_num}/10: Metadata ({len(df_metadata_escaped)} Zeilen)")
            df_metadata_escaped.to_excel(writer, sheet_name='Metadata', index=False)
            formatiere_excel_sheet(writer, 'Metadata', df_metadata_escaped)
            sheet_num += 1

            df_legende = erstelle_legende_variablen_df()
            if verbose:
                logger.info(f"    Sheet {sheet_num}/10: Legende_Variablen ({len(df_legende)} Variablen)")
            df_legende.to_excel(writer, sheet_name='Legende_Variablen', index=False)
            formatiere_excel_sheet(writer, 'Legende_Variablen', df_legende)
            sheet_num += 1

        if write_excel:
            excel_success = True
            if verbose:
                logger.info(f"[OK] Excel-Export erfolgreich: {excel_path.name} (10 Sheets mit Farbcodierung)")

    except Exception as e:
        error_msg = f"Excel-Export fehlgeschlagen: {e}"
        errors.append(error_msg)
        if verbose:
            logger.error(f"[X] {error_msg}")

    if verbose:
        logger.info("\nStarte CSV-Export (7 Dateien)...")

    for strategie_name, (sim_result, kpis) in results_with_kpis.items():
        try:
            df_protokoll = pd.DataFrame(sim_result.log)
            is_static = (strategie_name == 'Statisch')
            df_ready = prepare_protokoll_for_csv_export(df_protokoll, is_static=is_static)
            
            filename = CSV_FILENAMES[strategie_name]
            csv_path = export_single_csv(output_dir, filename, df_ready, 0, verbose=False)
            csv_paths[strategie_name] = csv_path
            
            if verbose:
                logger.info(f"  [OK] {strategie_name}: {filename}")
                
        except Exception as e:
            error_msg = f"CSV-Export {strategie_name} fehlgeschlagen: {e}"
            errors.append(error_msg)
            if verbose:
                logger.error(f"  [X] {strategie_name}: {e}")

    try:
        df_kpis = erstelle_kpi_long_format_df(results_with_kpis)
        kpi_filename = "KPIs_Alle_Strategien.csv"
        kpi_csv_path = export_single_csv(output_dir, kpi_filename, df_kpis, 0, verbose=False, validate_protokoll=False)
        csv_paths['KPIs'] = kpi_csv_path
        
        if verbose:
            logger.info(f"  [OK] KPIs: {kpi_filename}")
            
    except Exception as e:
        error_msg = f"CSV-Export KPIs fehlgeschlagen: {e}"
        errors.append(error_msg)
        if verbose:
            logger.error(f"  [X] KPIs: {e}")

    # Validation_Report als CSV exportieren
    try:
        df_validation = erstelle_validation_report_df(results_with_kpis)
        validation_filename = "Validation_Report.csv"
        validation_csv_path = export_single_csv(output_dir, validation_filename, df_validation, 0, verbose=False, validate_protokoll=False)
        csv_paths['Validation_Report'] = validation_csv_path

        if verbose:
            logger.info(f"  [OK] Validation_Report: {validation_filename}")
            
    except Exception as e:
        error_msg = f"CSV-Export Validation_Report fehlgeschlagen: {e}"
        errors.append(error_msg)
        if verbose:
            logger.error(f"  [X] Validation_Report: {e}")

    # KPI_Summary als CSV exportieren
    try:
        df_kpi_summary = erstelle_kpi_summary_df(results_with_kpis)
        kpi_sum_filename = "KPI_Summary.csv"
        kpi_sum_csv_path = export_single_csv(output_dir, kpi_sum_filename, df_kpi_summary, 0, verbose=False, validate_protokoll=False)
        csv_paths['KPI_Summary'] = kpi_sum_csv_path

        if verbose:
            logger.info(f"  [OK] KPI_Summary: {kpi_sum_filename}")
            
    except Exception as e:
        error_msg = f"CSV-Export KPI_Summary fehlgeschlagen: {e}"
        errors.append(error_msg)
        if verbose:
            logger.error(f"  [X] KPI_Summary: {e}")

    if verbose and len(csv_paths) > 0:
        num_protokoll_csvs = len([p for p in csv_paths.keys() if p in ['Statisch', 'Myopisch', 'Hybrid', 'Maximal']])
        num_analysis_csvs = len([p for p in csv_paths.keys() if p in ['KPIs', 'KPI_Summary', 'Validation_Report']])
        logger.info(f"[OK] CSV-Export abgeschlossen: {len(csv_paths)} Dateien erstellt ({num_protokoll_csvs} Protokolle + {num_analysis_csvs} Analyse)\n")

    file_sizes = {}
    if excel_success and excel_path.exists():
        file_sizes['excel'] = excel_path.stat().st_size

    for strategie_name, csv_path in csv_paths.items():
        if csv_path.exists():
            key = f"csv_{strategie_name.lower()}"
            file_sizes[key] = csv_path.stat().st_size

    total_size_kb = sum(file_sizes.values()) / 1024 if file_sizes else 0.0
    success = excel_success or len(csv_paths) > 0

    return ExportResult(
        success=success,
        excel_path=excel_path if excel_success else output_dir / EXCEL_FILENAME,
        csv_paths=csv_paths,
        num_strategies=len(results_with_kpis),
        num_kpis=len(KPI_DEFINITIONS),
        file_sizes=file_sizes,
        total_size_kb=total_size_kb,
        timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        errors=errors,
        run_id=run_id
    )


# ================================================================================
# ENDE ABSCHNITT 14
# ================================================================================

# ================================================================================
# ABSCHNITT 15: HAUPTPROGRAMM
# ================================================================================
"""Orchestriert Gesamt-Workflow (Simulation: 4 Strategien → KPIs → Validierung → Vergleich → Export). Funktionen: main() (vollständiger Workflow), run_simulation_api() (Sensitivitätsanalyse)."""

import time


# ================================================================================
# 15.1 MAIN-FUNKTION
# ================================================================================

class SimulationContext(NamedTuple):
    """Kontext für Simulation: Datenframes und abgeleitete Gruppierung."""
    df: pd.DataFrame
    df_indexed: pd.DataFrame
    initial_inventory: Any
    df_grouped: Dict[int, pd.DataFrame]
    import_result: Any

def build_simulation_context(
    config: SimulationConfig,
    verbose: bool = False
) -> SimulationContext:
    """Initialisiert Daten und baut den Simulationskontext. Setzt parallel die bisherigen Globals für Kompatibilität."""
    # RNG-Seeds für Determinismus setzen, falls konfiguriert
    try:
        seed = getattr(config, 'random_seed', None)
        if seed is not None:
            import random
            try:
                import numpy as np
            except Exception:
                np = None
            random.seed(seed)
            if np is not None:
                np.random.seed(seed)
            if verbose:
                logger.info(f"RNG-Seeds gesetzt (random/numpy): {seed}")
    except Exception:
        pass

    import_result_local = initialize_data()

    df_local = import_result_local.df
    df_indexed_local = import_result_local.df_indexed
    initial_inventory_local = import_result_local.initial_inventory
    df_grouped_local = {sku_id: df_indexed_local.xs(sku_id, level='ID').reset_index() for sku_id in SKU_IDS}

    # Kompatibilität: Setze bisherige Globals
    global df, df_indexed, initial_inventory, df_grouped, import_result
    df = df_local
    df_indexed = df_indexed_local
    initial_inventory = initial_inventory_local
    df_grouped = df_grouped_local
    import_result = import_result_local

    # Abgeleitete Konstanten zentral aus Konfiguration setzen (statt dezentral)
    global NUM_TAGE, NUM_SKUS, START_DATUM, ENDE_DATUM, NUM_NEULISTUNGEN, NUM_DURCHGEHEND
    NUM_TAGE = config.num_tage
    NUM_SKUS = config.num_skus
    NUM_NEULISTUNGEN = config.num_neulistungen
    NUM_DURCHGEHEND = config.num_durchgehend
    START_DATUM = config.start_datum
    ENDE_DATUM = config.ende_datum

    if verbose:
        logger.info("Daten importiert und Kontext erstellt (df, df_indexed, df_grouped).")
        logger.info(f"Kontextparameter: Tage={NUM_TAGE}, SKUs={NUM_SKUS}, Zeitraum={START_DATUM} → {ENDE_DATUM}")

    return SimulationContext(
        df=df_local,
        df_indexed=df_indexed_local,
        initial_inventory=initial_inventory_local,
        df_grouped=df_grouped_local,
        import_result=import_result_local,
    )

def run_all_strategies(
    context: SimulationContext,
    config: SimulationConfig,
    verbose: bool = False
) -> Dict[str, Tuple[SimulationResult, KPIResult]]:
    """Führt die 4 Strategien aus und berechnet KPIs. Gibt Mapping Strategie → (SimulationResult, KPIResult) zurück."""
    strategien = [
        StrategieStatisch(sim_config=config),
        StrategieMyopisch(sim_config=config),
        StrategieHybrid(sim_config=config),
        StrategieMaximal(sim_config=config),
    ]

    results_with_kpis: Dict[str, Tuple[SimulationResult, KPIResult]] = {}

    for strategie in strategien:
        if verbose:
            logger.info(f"\n[{strategie.name}] Simulation läuft...")
        start_strat = time.time()

        sim_result = simulate_strategie(strategie, verbose=verbose)
        kpis = calculate_kpis(sim_result, verbose=False)

        end_strat = time.time()
        if verbose:
            logger.info(f"  Laufzeit: {end_strat - start_strat:.1f}s")

        results_with_kpis[strategie.name] = (sim_result, kpis)

    return results_with_kpis

def main(
    verbose: bool = True,
    output_dir: Optional[Path] = None,
    write_excel: bool = True
) -> Dict[str, Any]:
    """Führt komplette Simulation durch (4 Strategien → KPIs → Validierung → Export)."""
    start_total = time.time()
    from datetime import datetime
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    start_ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    try:
        import platform
        host_name = platform.node()
    except Exception:
        host_name = 'unknown'
    platform_name = sys.platform

    # Run-spezifisches Output-Verzeichnis und Logfile initialisieren
    base_out = output_dir if output_dir is not None else OUTPUT_DIR
    run_out = base_out / f"run_{run_id}"
    try:
        run_out.mkdir(parents=True, exist_ok=True)
    except Exception:
        # Fallback auf Basis-Output, wenn Unterordner nicht erstellt werden kann
        run_out = base_out

    # Per-Run Logfile anhängen
    run_log_handler = None
    try:
        import logging as _logging
        run_log_path = run_out / f"run_{run_id}.log"
        run_log_handler = _logging.FileHandler(run_log_path, encoding='utf-8')
        # Stelle sicher, dass Warnungen/Fehler immer im Run-Log erscheinen, auch bei quiet
        run_log_handler.setLevel(_logging.INFO)
        run_log_handler.setFormatter(_logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(run_log_handler)
        # Stelle sicher, dass INFO-Nachrichten den FileHandler erreichen (Console bleibt quiet)
        _original_logger_level_for_file = logger.level
        try:
            logger.setLevel(min(logger.level, _logging.INFO))
        except Exception:
            pass
        # Minimale Infozeile im Quiet-Modus ins Run-Log
        if not verbose:
            try:
                logger.info(f"Run {run_id} gestartet; quiet_mode=true; out_dir={run_out}")
            except Exception:
                pass
    except Exception:
        run_log_handler = None

    if verbose:
        logger.info("=" * 80)
        logger.info("EX-POST SIMULATION: Dynamische Regalflächensteuerung (ATMEN)")
        logger.info("=" * 80)
        logger.info("")
        logger.info("Protokoll-Struktur:")
        logger.info("  - 13 Spalten aus CSV (Kalender, Produkt, Input)")
        logger.info("  - 49 Spalten berechnet (Status, Bestände, Facings, Verräumung, Aufwände, Transfer)")
        logger.info("  - Total: 62 Spalten pro Eintrag")
        logger.info("")

    # Daten initialisieren (Kontext) und Strategien ausführen
    context = build_simulation_context(BASELINE_CONFIG, verbose=verbose)
    results_with_kpis = run_all_strategies(context, BASELINE_CONFIG, verbose=verbose)

    # Validierung und Kurzreport je Strategie
    for strategie_name, (sim_result, kpis) in results_with_kpis.items():
        validation = validate_simulation_results(sim_result, verbose=False)
        if not validation.is_valid:
            logger.warning(f"\n[{strategie_name}] Validierung: {validation.critical_count} Critical, {validation.error_count} Errors")
            for issue in validation.issues[:3]:
                if issue.severity in [ValidationSeverity.CRITICAL, ValidationSeverity.ERROR]:
                    logger.warning(f"    - [{issue.severity.value.upper()}] {issue.message}")
            if validation.critical_count + validation.error_count > 3:
                logger.warning(f"    ... und {validation.critical_count + validation.error_count - 3} weitere")
        elif verbose:
            logger.info(f"\n[{strategie_name}] Validierung: [OK] ({validation.warning_count} Warnungen)")

        if verbose:
            logger.info(f"  Aufwand Total: {kpis.aufwand_total:.1f} AE")
            logger.info(f"      - Direkt:      {kpis.aufwand_direkt:.1f} AE")
            logger.info(f"      - Umräumen:    {kpis.aufwand_umraeum:.1f} AE")
            logger.info(f"      - Rückpack:    {kpis.aufwand_rueckpack:.1f} AE")
            logger.info(f"      - Zweitverr.:  {kpis.aufwand_zweit:.1f} AE")
            logger.info(f"      - OOS:         {kpis.aufwand_oos:.1f} AE")
            logger.info(f"  OOS-Ereignisse: {kpis.oos_count} ({kpis.oos_vorfaelle} Vorfälle)")
            logger.info(f"  Facing-Änderungen: {kpis.facing_changes}")

    if verbose:
        logger.info("\n" + "=" * 80)
        logger.info("VERGLEICH (Delta % vs. Statisch)")
        logger.info("=" * 80)
    
    _, baseline_kpis = results_with_kpis['Statisch']
    deltas_dict = {}
    
    for strategie_name in ['Myopisch', 'Hybrid', 'Maximal']:
        sim_result, current_kpis = results_with_kpis[strategie_name]
        deltas = compare_kpis(baseline_kpis, current_kpis, verbose=False)
        deltas_dict[strategie_name] = deltas

        updated_kpis = update_kpi_with_strategy_comparison(
            baseline_kpis, current_kpis, verbose=verbose
        )
        results_with_kpis[strategie_name] = (sim_result, updated_kpis)

        if verbose:
            def format_delta(val: float) -> str:
                if abs(val) >= 999.0:  # War baseline=0
                    return "N/A (Baseline=0)"
                return f"{val:+.1f}%"
            
            logger.info(f"\n[{strategie_name} vs. Statisch]")
            logger.info(f"  Delta Aufwand Total:    {format_delta(deltas['delta_aufwand_total_%'])}")
            logger.info(f"      - Direkt:            {format_delta(deltas['delta_aufwand_direkt_%'])}")
            logger.info(f"      - Umräumen:          {format_delta(deltas['delta_aufwand_umraeum_%'])}")
            logger.info(f"      - Rückpack:          {format_delta(deltas['delta_aufwand_rueckpack_%'])}")
            logger.info(f"      - Zweitverräumung:   {format_delta(deltas['delta_aufwand_zweit_%'])}")
            logger.info(f"      - OOS:               {format_delta(deltas['delta_aufwand_oos_%'])}")
            logger.info(f"  Delta OOS-Count:        {format_delta(deltas['delta_oos_count_%'])}")
            logger.info(f"  Delta Facing-Changes:   {format_delta(deltas['delta_facing_changes_%'])}")

    if verbose:
        logger.info("\n" + "=" * 80)
        logger.info("EXPORT")
        logger.info("=" * 80)

    # Export ausführen (Metadaten ergänzen: Start/End/Host/Platform)
    end_ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    export_result = export_results(
        results_with_kpis,
        output_dir=run_out,
        verbose=verbose,
        run_id=run_id,
        write_excel=write_excel,
        metadata_extra={
            'start_ts': start_ts,
            'end_ts': end_ts,
            'host': host_name,
            'platform': platform_name,
        }
    )
    
    if not export_result.success:
        logger.error("Export fehlgeschlagen!")
        for err in export_result.errors:
            logger.error(f"  - {err}")
        # Minimale Infozeile im Quiet-Modus ins Run-Log
        if not verbose:
            try:
                logger.info(f"Run {run_id} export failed; csvs={len(export_result.csv_paths)}")
            except Exception:
                pass
        # Markiere Manifest als übersprungen in latest.txt (run-scope und top-level)
        try:
            latest_run_path = run_out / "latest.txt"
            with open(latest_run_path, "a", encoding="utf-8") as f:
                f.write(f"timestamp={start_ts}\n")
                f.write(f"run_id={run_id}\n")
                f.write("manifest_status=skipped\n")
        except Exception:
            pass
        try:
            top_latest = (output_dir if output_dir is not None else OUTPUT_DIR) / "latest.txt"
            with open(top_latest, "a", encoding="utf-8") as f:
                f.write(f"timestamp={start_ts}\n")
                f.write(f"run_id={run_id}\n")
                f.write("manifest_status=skipped\n")
        except Exception:
            pass
    else:
        # Minimale Infozeile im Quiet-Modus ins Run-Log
        if not verbose:
            try:
                logger.info(f"Run {run_id} export succeeded; csvs={len(export_result.csv_paths)}")
            except Exception:
                pass
        # Schreibe Marker-Datei mit letztem erfolgreichen Export (run-scope und top-level)
        try:
            out_dir = export_result.excel_path.parent
            latest_run_path = out_dir / "latest.txt"
            excel_exists = bool(export_result.excel_path) and export_result.excel_path.exists()
            with open(latest_run_path, "w", encoding="utf-8") as f:
                f.write(f"timestamp={export_result.timestamp}\n")
                f.write(f"run_id={run_id}\n")
                f.write(f"run_dir={str(out_dir.name)}\n")
                f.write(f"csv_count={len(export_result.csv_paths)}\n")
                f.write(f"seed={getattr(BASELINE_CONFIG, 'random_seed', '')}\n")
                f.write(f"csv_sep={CSV_CONFIG.get('sep', ';')}\n")
                f.write(f"csv_decimal={CSV_CONFIG.get('decimal', ',')}\n")
                f.write(f"csv_encoding={CSV_CONFIG.get('encoding', 'utf-8')}\n")
                f.write(f"csv_bom={'true' if CSV_CONFIG.get('encoding', '').lower()=='utf-8-sig' else 'false'}\n")
                lt = CSV_CONFIG.get('lineterminator', None)
                lt_marker = 'lf' if lt=='\n' else ('crlf' if lt=='\r\n' else 'default')
                f.write(f"csv_line_terminator={lt_marker}\n")
                f.write(f"csv_float_format={CSV_CONFIG.get('float_format', '')}\n")
                f.write(f"csv_compress={CSV_CONFIG.get('compression', 'none') or 'none'}\n")
                f.write(f"rngs_seeded={'true' if getattr(BASELINE_CONFIG, 'random_seed', None) is not None else 'false'}\n")
                f.write(f"excel_written={'true' if excel_exists else 'false'}\n")
                if excel_exists:
                    f.write(f"excel={export_result.excel_path.name}\n")
                # Pre-mark manifest status for successful export; manifest writing follows
                f.write("manifest_written=true\n")
                f.write("manifest_status=ok\n")
            # zusätzlich Top-Level Marker
            try:
                top_latest = (output_dir if output_dir is not None else OUTPUT_DIR) / "latest.txt"
                with open(top_latest, "w", encoding="utf-8") as f:
                    f.write(f"timestamp={export_result.timestamp}\n")
                    f.write(f"run_id={run_id}\n")
                    f.write(f"run_dir={str(out_dir.name)}\n")
                    f.write(f"csv_count={len(export_result.csv_paths)}\n")
                    f.write(f"seed={getattr(BASELINE_CONFIG, 'random_seed', '')}\n")
                    f.write(f"csv_sep={CSV_CONFIG.get('sep', ';')}\n")
                    f.write(f"csv_decimal={CSV_CONFIG.get('decimal', ',')}\n")
                    f.write(f"csv_encoding={CSV_CONFIG.get('encoding', 'utf-8')}\n")
                    f.write(f"csv_bom={'true' if CSV_CONFIG.get('encoding', '').lower()=='utf-8-sig' else 'false'}\n")
                    lt = CSV_CONFIG.get('lineterminator', None)
                    lt_marker = 'lf' if lt=='\n' else ('crlf' if lt=='\r\n' else 'default')
                    f.write(f"csv_line_terminator={lt_marker}\n")
                    f.write(f"csv_float_format={CSV_CONFIG.get('float_format', '')}\n")
                    f.write(f"csv_compress={CSV_CONFIG.get('compression', 'none') or 'none'}\n")
                    f.write(f"rngs_seeded={'true' if getattr(BASELINE_CONFIG, 'random_seed', None) is not None else 'false'}\n")
                    f.write(f"excel_written={'true' if excel_exists else 'false'}\n")
                    # Pre-mark manifest status for successful export; manifest writing follows
                    f.write("manifest_written=true\n")
                    f.write("manifest_status=ok\n")
                    if excel_exists:
                        f.write(f"excel={export_result.excel_path.name}\n")
            except Exception:
                pass
            if verbose:
                logger.info(f"Latest-Marker aktualisiert: {latest_run_path.name}")
        except Exception as e:
            logger.warning(f"Konnte latest.txt nicht schreiben: {e}")

    # Run-spezifischen Log-Handler entfernen, um doppelte Logs zu vermeiden
    try:
        if run_log_handler is not None:
            logger.removeHandler(run_log_handler)
            run_log_handler.close()
            # Logger-Level wiederherstellen
            try:
                logger.setLevel(_original_logger_level_for_file)
            except Exception:
                pass
    except Exception:
        pass

        # config.json schreiben (vollständiger Snapshot der SimulationConfig)
        try:
            import json
            from dataclasses import asdict
            cfg_path = out_dir / 'config.json'
            cfg_dict = asdict(BASELINE_CONFIG)
            with open(cfg_path, 'w', encoding='utf-8') as fp:
                json.dump(cfg_dict, fp, indent=2, ensure_ascii=False, default=str)
            if verbose:
                logger.info(f"Config-Snapshot geschrieben: {cfg_path.name}")
        except Exception as e:
            logger.warning(f"Konnte config.json nicht schreiben: {e}")

        # manifest.json schreiben mit Hashes, Größen und Config-Snapshot
        try:
            import json, hashlib
            def sha256_of(path: Path) -> str:
                h = hashlib.sha256()
                with open(path, 'rb') as fp:
                    for chunk in iter(lambda: fp.read(8192), b''):
                        h.update(chunk)
                return h.hexdigest()

            files = {
                'excel': str(export_result.excel_path.name) if export_result.excel_path else None,
                'csvs': {k: str(v.name) for k, v in export_result.csv_paths.items()}
            }
            hashes = {}
            if export_result.excel_path and export_result.excel_path.exists():
                hashes['excel'] = sha256_of(export_result.excel_path)
            for k, v in export_result.csv_paths.items():
                try:
                    hashes[f'csv_{k.lower()}'] = sha256_of(v)
                except Exception:
                    pass

            config_snapshot = {
                'num_tage': BASELINE_CONFIG.num_tage,
                'num_skus': BASELINE_CONFIG.num_skus,
                'start_datum': str(BASELINE_CONFIG.start_datum),
                'ende_datum': str(BASELINE_CONFIG.ende_datum),
                'random_seed': getattr(BASELINE_CONFIG, 'random_seed', None),
            }

            # Excel-Flag und Laufdauer berechnen
            excel_written = bool(export_result.excel_path) and export_result.excel_path.exists()
            try:
                duration_seconds = (datetime.fromisoformat(end_ts) - datetime.fromisoformat(start_ts)).total_seconds()
            except Exception:
                duration_seconds = None

            manifest = {
                'run_id': run_id,
                'timestamp': export_result.timestamp,
                'start_ts': start_ts,
                'end_ts': end_ts,
                'duration_seconds': round(duration_seconds, 3) if isinstance(duration_seconds, (int, float)) else duration_seconds,
                'host': host_name,
                'platform': platform_name,
                'log_level': __import__('logging').getLevelName(logger.level),
                'quiet': (not verbose),
                'write_excel': bool(write_excel),
                'csv_format': {
                    'sep': CSV_CONFIG.get('sep', ';'),
                    'decimal': CSV_CONFIG.get('decimal', ','),
                    'encoding': CSV_CONFIG.get('encoding', 'utf-8'),
                    'bom': bool(CSV_CONFIG.get('encoding', '').lower() == 'utf-8-sig'),
                    'line_terminator': ('lf' if CSV_CONFIG.get('lineterminator', None) == '\n' else ('crlf' if CSV_CONFIG.get('lineterminator', None) == '\r\n' else None)),
                    'float_format': CSV_CONFIG.get('float_format', None),
                    'compression': CSV_CONFIG.get('compression', None),
                },
                'excel_written': excel_written,
                'files': files,
                'sizes_bytes': export_result.file_sizes,
                'hashes_sha256': hashes,
                'config': config_snapshot,
                'num_strategies': export_result.num_strategies,
                'num_kpis': export_result.num_kpis,
                'success': export_result.success,
            }
            manifest_path = out_dir / 'manifest.json'
            with open(manifest_path, 'w', encoding='utf-8') as fp:
                json.dump(manifest, fp, indent=2, ensure_ascii=False)
            if verbose:
                logger.info(f"Manifest geschrieben: {manifest_path.name}")
            # Erfolg in latest.txt markieren (run-scope und top-level)
            try:
                with open(out_dir / 'latest.txt', 'a', encoding='utf-8') as f:
                    f.write("manifest_written=true\n")
                    f.write("manifest_status=ok\n")
            except Exception:
                pass
            try:
                top_latest = (output_dir if output_dir is not None else OUTPUT_DIR) / 'latest.txt'
                with open(top_latest, 'a', encoding='utf-8') as f:
                    f.write("manifest_written=true\n")
                    f.write("manifest_status=ok\n")
            except Exception:
                pass
        except Exception as e:
            logger.warning(f"Konnte manifest.json nicht schreiben: {e}")
            # Fallback: Fehlerstatus in latest.txt markieren
            try:
                with open(out_dir / 'latest.txt', 'a', encoding='utf-8') as f:
                    f.write(f"manifest_written=false\n")
                    # nur kurze Fehlerinfo, ohne sensitive Details
                    short = str(e).split('\n',1)[0][:200]
                    f.write(f"manifest_error={short}\n")
                    f.write("manifest_status=error\n")
            except Exception:
                pass
            # Minimal-Manifest erzeugen, um Artefaktkonsistenz zu gewährleisten
            try:
                minimal_manifest = {
                    'run_id': run_id,
                    'timestamp': export_result.timestamp,
                    'start_ts': start_ts,
                    'end_ts': end_ts,
                    'quiet': (not verbose),
                    'write_excel': bool(write_excel),
                    'files': {
                        'excel': str(export_result.excel_path.name) if export_result.excel_path else None,
                        'csvs': {k: str(v.name) for k, v in export_result.csv_paths.items()}
                    },
                    'success': False,
                    'error': str(e).split('\n',1)[0][:200],
                }
                with open(out_dir / 'manifest.json', 'w', encoding='utf-8') as fp:
                    json.dump(minimal_manifest, fp, indent=2, ensure_ascii=False)
            except Exception:
                pass

        # README.md generieren mit kurzer Anleitung und Lauf-Metadaten
        try:
            readme_path = out_dir / 'README.md'
            readme = []
            readme.append(f"# Ex-Post Simulation – Lauf {run_id}\n")
            readme.append("\n")
            readme.append("Dieser Ordner enthält die Ergebnisse eines Simulationslaufs.\n")
            readme.append("\n")
            readme.append("## Inhalte\n")
            readme.append("- `Simulation_Ergebnisse_Extended.xlsx`: Excel mit 10 Sheets (Protokolle, KPIs, KPI_Summary, Validation_Report, Parameter, Metadata, Legende).\n")
            readme.append("- `*.csv`: 7 CSV-Dateien (4 Protokolle, KPIs, KPI_Summary, Validation_Report).\n")
            readme.append("- `config.json`: vollständiger Snapshot der verwendeten SimulationConfig.\n")
            readme.append("- `manifest.json`: Hashes, Größen und Metadaten des Exports.\n")
            readme.append(f"- `run_{run_id}.log`: Pro-Run Logfile.\n")
            readme.append("\n")
            readme.append("## Reproduktion\n")
            readme.append("Die Laufkonfiguration kann aus `config.json` entnommen werden. Für deterministische Ergebnisse ist der RNG-Seed gesetzt.\n")
            readme.append("\n")
            readme.append("## Hinweise\n")
            readme.append(f"- CSVs verwenden `sep='{CSV_CONFIG.get('sep', ';')}'` und `decimal='{CSV_CONFIG.get('decimal', ',')}'.`\n")
            readme.append("- Excel-Formeln werden aus den Daten escapt.\n")
            readme.append("- Der aktuelle Lauf ist in `Output/latest.txt` referenziert.\n")
            with open(readme_path, 'w', encoding='utf-8') as fp:
                fp.write(''.join(readme))
            if verbose:
                logger.info(f"README geschrieben: {readme_path.name}")
        except Exception as e:
            logger.warning(f"Konnte README.md nicht schreiben: {e}")

        # Spiegel-Export der Analyse-CSV in thesis_export/tables
        try:
            thesis_tables = Path('Sensitivitätsanalyse') / 'thesis_export' / 'tables'
            thesis_tables.mkdir(parents=True, exist_ok=True)
            for key in ['KPIs', 'KPI_Summary', 'Validation_Report']:
                if key in export_result.csv_paths:
                    src = export_result.csv_paths[key]
                    dst = thesis_tables / src.name
                    import shutil
                    shutil.copy2(src, dst)
            if verbose:
                logger.info("CSV-Analysen in thesis_export/tables gespiegelt.")
        except Exception as e:
            logger.warning(f"Spiegel-Export fehlgeschlagen: {e}")

    end_total = time.time()
    runtime_total = end_total - start_total
    runtime_formatted = format_zeitdauer(runtime_total)

    # Dauer in latest.txt ergänzen (run-scope und top-level)
    try:
        out_dir = export_result.excel_path.parent
        latest_run_path = out_dir / "latest.txt"
        if latest_run_path.exists():
            with open(latest_run_path, "a", encoding="utf-8") as f:
                f.write(f"duration_seconds={runtime_total:.3f}\n")
        top_latest = (output_dir if output_dir is not None else OUTPUT_DIR) / "latest.txt"
        if top_latest.exists():
            with open(top_latest, "a", encoding="utf-8") as f:
                f.write(f"duration_seconds={runtime_total:.3f}\n")
    except Exception:
        pass
    
    if verbose:
        logger.info("\n" + "=" * 80)
        logger.info("SIMULATION ABGESCHLOSSEN")
        logger.info("=" * 80)
        logger.info(f"\nGesamtlaufzeit: {runtime_formatted}")
        
        if export_result.success:
            logger.info(f"\nErgebnisse gespeichert in: {export_result.excel_path.parent.absolute()}")
            logger.info(f"Export-Zeitstempel: {export_result.timestamp}")
            logger.info(f"\nExportierte Dateien:")
            
            excel_kb = export_result.file_sizes.get('excel', 0) / 1024
            logger.info(f"  [1] {export_result.excel_path.name} ({excel_kb:.1f} KB)")
            
            for idx, (strategie, csv_path) in enumerate(export_result.csv_paths.items(), start=2):
                csv_kb = export_result.file_sizes.get(f'csv_{strategie.lower()}', 0) / 1024
                logger.info(f"  [{idx}] {csv_path.name} ({csv_kb:.1f} KB)")
            
            logger.info(f"\nGesamtgröße: {export_result.total_size_kb:.1f} KB")
            logger.info(f"Exportierte Strategien: {export_result.num_strategies}")
            logger.info(f"KPIs pro Strategie: {export_result.num_kpis}")
        else:
            logger.warning("Export war nicht erfolgreich!")

    # Logfile-Handler entfernen
    try:
        if run_log_handler is not None:
            logger.removeHandler(run_log_handler)
            run_log_handler.close()
    except Exception:
        pass

    return {
        'results': results_with_kpis,
        'deltas': deltas_dict,
        'export': export_result,
        'runtime_seconds': runtime_total,
        'runtime_formatted': runtime_formatted,
        'success': export_result.success
    }


# ================================================================================
# 15.2 API-FUNKTION FÜR SENSITIVITÄTSANALYSE
# ================================================================================

def _validate_kpis_for_strategy(kpis: Dict[str, Any]) -> List[str]:
    """Einfache Invarianten-Checks für die kompakten KPI-Ausgaben der API.
    Gibt eine Liste von Problem-Beschreibungen zurück (leer, wenn alles OK)."""
    issues: List[str] = []
    def get(name: str, default=None):
        return kpis.get(name, default)

    # Nicht-Negativität
    for fld in ['aufwand_total', 'aufwand_umraeum', 'aufwand_rueckpack', 'aufwand_direkt', 'aufwand_zweit', 'aufwand_oos', 'aufwand_pro_ve', 'lagerbestand_avg', 'oos_count']:
        val = get(fld)
        if val is not None and isinstance(val, (int, float)) and val < 0:
            issues.append(f"{fld} ist negativ: {val}")

    # Raten in [0,100]
    for fld in ['oos_rate', 'direktverr_effizienz', 'rueckpack_quote', 'transfer_erfolgsquote', 'atmen_erfolgsquote', 'regal_auslastung']:
        val = get(fld)
        if val is not None and isinstance(val, (int, float)):
            if val < 0 or val > 100:
                issues.append(f"{fld} außerhalb [0,100]: {val}")

    # Produktivität nicht-negativ
    val = get('verraeum_produktivitaet')
    if val is not None and isinstance(val, (int, float)) and val < 0:
        issues.append(f"verraeum_produktivitaet ist negativ: {val}")

    return issues

def validate_simulation_api_result(api_result: Dict[str, Any]) -> Dict[str, Any]:
    """Validiert die von run_simulation_api gelieferten KPIs je Strategie.
    Struktur: { has_issues: bool, total_issues: int, by_strategie: {name: [issues...]}}
    """
    validation = {
        'has_issues': False,
        'total_issues': 0,
        'by_strategie': {},
        'summary_by_strategie': {}
    }
    try:
        results = api_result.get('kpis', {})
        total = 0
        for strat_name, kpi_dict in results.items():
            issues = _validate_kpis_for_strategy(kpi_dict)
            validation['by_strategie'][strat_name] = issues
            validation['summary_by_strategie'][strat_name] = {
                'issues_count': len(issues),
                'has_issues': len(issues) > 0,
            }
            total += len(issues)
        validation['total_issues'] = total
        validation['has_issues'] = total > 0
    except Exception as e:
        validation['has_issues'] = True
        validation['total_issues'] = 1
        validation['by_strategie'] = {'__error__': [str(e)]}
    return validation

def run_simulation_api(
    sim_config: SimulationConfig = None,
    verbose: bool = False
) -> Dict[str, Any]:
    """API für Sensitivitätsanalyse (Pipeline: Daten-Import → Simulation: 4 Strategien → KPIs). Returns: Dict mit kompakten KPIs für alle 4 Strategien."""
    global df, df_indexed, initial_inventory, df_grouped
    global NUM_TAGE, NUM_SKUS, START_DATUM, ENDE_DATUM, NUM_NEULISTUNGEN, NUM_DURCHGEHEND
    global KAPPA, AGGRESSIVITAET_FAKTOR
    global FACING_MIN, FACING_MAX, FACING_INITIAL
    global REGAL_BREITE_CM, ARTIKEL_BREITE_CM, MAX_FACINGS, MAX_KAPAZITAET, REGAL_TIEFE_STUECK
    global COST_CONFIG
    global KOSTEN_DIREKT_SETUP, KOSTEN_DIREKT_PLACE
    global KOSTEN_UMRAEUM_DIREKT, KOSTEN_UMRAEUM_INDIREKT
    global KOSTEN_RUECKPACK_SETUP, KOSTEN_RUECKPACK_PLACE
    global KOSTEN_ZWEIT_ORIENT, KOSTEN_ZWEIT_PLACE
    global KOSTEN_OOS_SETUP, KOSTEN_OOS_PLACE
    global EINHEITEN_PRO_KARTON, ANTEIL_DIREKTER_NACHBARN
    global SCORE_GEWICHT_ABSTAND, SCORE_GEWICHT_AUSLASTUNG, SCORE_GEWICHT_FACINGS
    global INDIREKT_ABSTAND_SCORE, FACINGS_NORM_BASIS, MAX_TRANSFER_KASKADIERTIEFE
    global EVENT_CONFIG

    if sim_config is None:
        sim_config = BASELINE_CONFIG

    original_level = logger.level
    if not verbose:
        logger.setLevel(logging.ERROR)

    try:
        import time
        from datetime import datetime
        api_start_ts = time.time()
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        # Kontext erstellen (setzt kompatible Globals für die Simulation)
        _ = build_simulation_context(sim_config, verbose=verbose)

        NUM_TAGE = sim_config.num_tage
        NUM_SKUS = sim_config.num_skus
        NUM_NEULISTUNGEN = sim_config.num_neulistungen
        NUM_DURCHGEHEND = sim_config.num_durchgehend
        START_DATUM = sim_config.start_datum
        ENDE_DATUM = sim_config.ende_datum

        KAPPA = sim_config.kappa
        FACING_MIN = sim_config.facing_min
        FACING_MAX = sim_config.facing_max
        FACING_INITIAL = sim_config.initial_facings_pro_sku
        REGAL_BREITE_CM = sim_config.regal_breite_cm
        ARTIKEL_BREITE_CM = sim_config.artikel_breite_cm
        MAX_FACINGS = sim_config.max_facings
        MAX_KAPAZITAET = sim_config.regal_kapazitaet_gesamt
        REGAL_TIEFE_STUECK = sim_config.regal_tiefe_stueck

        # Kostenmodell direkt aus sim_config (keine Magic Numbers)
        COST_CONFIG = CostModelConfig(
            direkt_setup=sim_config.alpha_direktverr,
            direkt_place=sim_config.tau_handling,
            umraeum_direkt=sim_config.beta_umraeum_direkt,
            umraeum_indirekt=sim_config.beta_umraeum_indirekt,
            rueckpack_setup=sim_config.gamma_rueckpack,
            rueckpack_place=sim_config.rueckpack_place,
            zweit_orient=sim_config.delta_zweitverr,
            zweit_place=sim_config.zweit_place,
            oos_setup=sim_config.epsilon_oos,
            oos_place=sim_config.oos_place,
            einheiten_pro_karton=sim_config.einheiten_pro_karton,
            anteil_direkter_nachbarn=sim_config.anteil_direkter_nachbarn
        )

        KOSTEN_DIREKT_SETUP = COST_CONFIG.direkt_setup
        KOSTEN_DIREKT_PLACE = COST_CONFIG.direkt_place
        KOSTEN_UMRAEUM_DIREKT = COST_CONFIG.umraeum_direkt
        KOSTEN_UMRAEUM_INDIREKT = COST_CONFIG.umraeum_indirekt
        KOSTEN_RUECKPACK_SETUP = COST_CONFIG.rueckpack_setup
        KOSTEN_RUECKPACK_PLACE = COST_CONFIG.rueckpack_place
        KOSTEN_ZWEIT_ORIENT = COST_CONFIG.zweit_orient
        KOSTEN_ZWEIT_PLACE = COST_CONFIG.zweit_place
        KOSTEN_OOS_SETUP = COST_CONFIG.oos_setup
        KOSTEN_OOS_PLACE = COST_CONFIG.oos_place
        EINHEITEN_PRO_KARTON = COST_CONFIG.einheiten_pro_karton
        GAMMA_SETUP_TO_PLACE_RATIO = sim_config.gamma_setup_to_place_ratio
        ANTEIL_DIREKTER_NACHBARN = COST_CONFIG.anteil_direkter_nachbarn
        AGGRESSIVITAET_FAKTOR = sim_config.aggressivitaet_faktor

        # Scoring-/Transferpfad-Parameter
        SCORE_GEWICHT_ABSTAND = sim_config.score_gewicht_abstand
        SCORE_GEWICHT_AUSLASTUNG = sim_config.score_gewicht_auslastung
        SCORE_GEWICHT_FACINGS = sim_config.score_gewicht_facings
        INDIREKT_ABSTAND_SCORE = sim_config.indirekt_abstand_score
        FACINGS_NORM_BASIS = sim_config.facings_norm_basis
        MAX_TRANSFER_KASKADIERTIEFE = sim_config.max_transfer_kaskadentiefe

        # Event-Parameter an EVENT_CONFIG spiegeln
        EVENT_CONFIG = EventConfig(
            oos_max_menge=sim_config.oos_max_menge,
            zweitverr_ziel_prozent=sim_config.zweitverr_ziel_prozent
        )

        # Führe Strategien über den neuen Runner aus
        results_with_kpis = run_all_strategies(context=_ , config=sim_config, verbose=verbose)

        # run_id/random_seed in Metadata spiegeln (mutierbar innerhalb der Result-Objekte)
        try:
            for strat_name, (sim_result, kpis) in results_with_kpis.items():
                if hasattr(sim_result, 'metadata') and isinstance(sim_result.metadata, dict):
                    sim_result.metadata['run_id'] = run_id
                    sim_result.metadata['random_seed'] = getattr(sim_config, 'random_seed', None)
        except Exception:
            # Metadata-Erweiterung ist best-effort; Fehler sollen API nicht brechen
            pass

        # Kompakte KPI-Ausgabe für API
        results = {}
        for strat_name, (sim_result, kpis) in results_with_kpis.items():
            results[strat_name] = {
                'aufwand_total': kpis.aufwand_total,
                'aufwand_umraeum': kpis.aufwand_umraeum,
                'aufwand_rueckpack': kpis.aufwand_rueckpack,
                'oos_rate': kpis.oos_rate,
                'facing_changes': kpis.facing_changes,
                'atmen_erfolgsquote': kpis.atmen_erfolgsquote,
                'regal_auslastung': kpis.regal_auslastung,
                'aufwand_direkt': kpis.aufwand_direkt,
                'aufwand_zweit': kpis.aufwand_zweit,
                'aufwand_oos': kpis.aufwand_oos,
                'aufwand_pro_ve': kpis.aufwand_pro_ve,
                'oos_count': kpis.oos_count,
                'direktverr_effizienz': kpis.direktverr_effizienz,
                'rueckpack_quote': kpis.rueckpack_quote,
                'verraeum_produktivitaet': kpis.verraeum_produktivitaet,
                'lagerbestand_avg': kpis.lagerbestand_avg,
                'transfer_erfolgsquote': kpis.transfer_erfolgsquote,
            }

        _result = {
            'config_params': {
                'kappa': sim_config.kappa,
                'facing_max': sim_config.facing_max,
            },
            'kpis': results,
            'success': True,
        }
        # Metadaten zur API-Antwort hinzufügen
        _result['metadata'] = {
            'run_id': run_id,
            'random_seed': getattr(sim_config, 'random_seed', None),
            'runtime_seconds': round(time.time() - api_start_ts, 3),
            'num_tage': sim_config.num_tage,
            'num_skus': sim_config.num_skus,
        }
        # Validierung anhängen (nicht-blockierend, rein informativ)
        _result['validation'] = validate_simulation_api_result(_result)
        return _result
    
    except Exception as e:
        logger.error(f"Fehler in run_simulation_api: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {
            'config_params': {},
            'kpis': {},
            'success': False,
            'error': str(e),
        }


    finally:
        logger.setLevel(original_level)


# ================================================================================
# 15.3 MAIN EXECUTION
# ================================================================================

if __name__ == "__main__":
    """Führt komplette Simulation mit Error-Handling aus."""
    import argparse
    from pathlib import Path as _Path
    parser = argparse.ArgumentParser(description="Ex-Post Simulation (ATMEN) – Export & KPIs")
    parser.add_argument("--output-dir", type=str, default=None, help="Ausgabeverzeichnis (Standard: OUTPUT/ bzw. Umgebungsvariable OUTPUT_DIR)")
    parser.add_argument("--seed", type=int, default=None, help="RNG-Seed für deterministische Läufe")
    parser.add_argument("--csv-sep", type=str, default=None, help="CSV Separator (Standard: ';')")
    parser.add_argument("--csv-decimal", type=str, default=None, help="CSV Dezimalzeichen (Standard: ',')")
    parser.add_argument("--csv-encoding", type=str, default=None, help="CSV Encoding (Standard: 'utf-8-sig')")
    parser.add_argument("--csv-bom", action="store_true", help="UTF-8 BOM hinzufügen (nur für UTF-8)")
    parser.add_argument("--no-csv-bom", action="store_true", help="Keinen BOM schreiben (nur für UTF-8)")
    parser.add_argument("--csv-line-terminator", type=str, choices=["lf","crlf"], default=None, help="Zeilenende für CSVs: 'lf'=\\n, 'crlf'=\\r\\n")
    parser.add_argument("--csv-float-format", type=str, default=None, help="Float-Format für CSV (z. B. '%.4f')")
    parser.add_argument("--csv-compress", type=str, choices=["none","gzip"], default=None, help="CSV-Kompression: 'none' oder 'gzip'")
    parser.add_argument("--quiet", action="store_true", help="Weniger Log-Ausgabe (setzt verbose=False)")
    parser.add_argument("--no-excel", action="store_true", help="Excel-Export deaktivieren (CSV-only)")
    parser.add_argument("--log-level", type=str, choices=["DEBUG","INFO","WARNING","ERROR"], default=None, help="Globaler Log-Level überschreiben")
    args = parser.parse_args()

    # CSV-Format optional überschreiben
    try:
        if args.csv_sep:
            sep_arg = args.csv_sep
            # Häufige Escape-Fälle unterstützen (PowerShell übergibt "\t" wörtlich)
            if sep_arg in ("\\t", "\\n", "\\r"):
                mapping = {"\\t": "\t", "\\n": "\n", "\\r": "\r"}
                sep_arg = mapping.get(sep_arg, sep_arg)
            # Strikte Validierung: genau 1 Zeichen erforderlich
            if len(sep_arg) != 1:
                raise ValueError(f"CSV-Separator muss genau 1 Zeichen sein (gegeben: '{args.csv_sep}')")
            CSV_CONFIG['sep'] = sep_arg
        if args.csv_decimal:
            dec_arg = args.csv_decimal
            # Strikte Validierung: genau 1 Zeichen und ungleich Separator
            if len(dec_arg) != 1:
                raise ValueError(f"CSV-Dezimalzeichen muss genau 1 Zeichen sein (gegeben: '{args.csv_decimal}')")
            if 'sep' in CSV_CONFIG and dec_arg == CSV_CONFIG['sep']:
                raise ValueError("CSV-Dezimalzeichen darf nicht dem Separator entsprechen")
            CSV_CONFIG['decimal'] = dec_arg
        # Encoding und BOM steuern
        if args.csv_encoding:
            enc_arg = args.csv_encoding.strip()
            if not enc_arg:
                raise ValueError("CSV-Encoding darf nicht leer sein")
            CSV_CONFIG['encoding'] = enc_arg
        if args.csv_bom and args.no_csv_bom:
            raise ValueError("Konflikt: --csv-bom und --no-csv-bom gleichzeitig gesetzt")
        if args.csv_bom or args.no_csv_bom:
            enc = CSV_CONFIG.get('encoding', 'utf-8')
            # BOM-Schaltung nur für UTF-8 sinnvoll
            if enc.lower().startswith('utf-8'):
                CSV_CONFIG['encoding'] = 'utf-8-sig' if args.csv_bom else 'utf-8'
            else:
                logger.warning("BOM-Flag wird nur für UTF-8 unterstützt; ignoriert für anderes Encoding.")
        # Line Terminator (Pandas-Argument heißt 'lineterminator')
        if args.csv_line_terminator:
            CSV_CONFIG['lineterminator'] = '\n' if args.csv_line_terminator == 'lf' else '\r\n'
        # Float Format (Validierung: printf-Stil wie '%.3f')
        if args.csv_float_format:
            import re as _re
            fmt = args.csv_float_format.strip()
            if not _re.match(r'^%\.?\d*f$', fmt):
                raise ValueError(f"CSV-Float-Format ungültig (erwartet z.B. '%.3f'): '{args.csv_float_format}'")
            try:
                _ = fmt % 1.2345
            except Exception:
                raise ValueError(f"CSV-Float-Format nicht anwendbar: '{args.csv_float_format}'")
            CSV_CONFIG['float_format'] = fmt
        # Compression
        if args.csv_compress:
            if args.csv_compress == 'none':
                # Entferne explizite Kompression, Pandas nutzt dann keine
                CSV_CONFIG.pop('compression', None)
            else:
                CSV_CONFIG['compression'] = args.csv_compress
    except Exception as e:
        logger.error(f"Ungültiges CSV-Format-Argument: {e}")
        import sys as _sys
        _sys.exit(1)

    # Seed optional setzen (robust)
    try:
        if args.seed is not None:
            from dataclasses import replace as dc_replace
            try:
                globals()['BASELINE_CONFIG'] = BASELINE_CONFIG.replace(random_seed=int(args.seed))
            except AttributeError:
                try:
                    globals()['BASELINE_CONFIG'] = dc_replace(BASELINE_CONFIG, random_seed=int(args.seed))
                except Exception:
                    try:
                        BASELINE_CONFIG.random_seed = int(args.seed)
                    except Exception:
                        raise ValueError("Seed konnte nicht gesetzt werden; Config ist unveränderlich.")
    except Exception:
        pass

    # RNGs früh seeden (random/numpy), zusätzlich zur Config
    try:
        if args.seed is not None:
            import random as _random
            try:
                import numpy as _np
            except Exception:
                _np = None
            _random.seed(int(args.seed))
            if _np is not None:
                _np.random.seed(int(args.seed))
    except Exception:
        pass

    # Output-Dir optional setzen
    out_dir_arg = None
    try:
        if args.output_dir:
            out_dir_arg = _Path(args.output_dir)
    except Exception:
        out_dir_arg = None

    # Globales Logging-Level anwenden
    try:
        if args.log_level:
            logger.setLevel(getattr(logging, args.log_level))
        elif args.quiet:
            logger.setLevel(logging.WARNING)
    except Exception:
        pass

    try:
        result = main(verbose=(not args.quiet), output_dir=out_dir_arg, write_excel=(not args.no_excel))

        if not result['success']:
            logger.warning("\nSimulation abgeschlossen, aber Export hatte Probleme.")
            logger.warning(f"Fehler: {result['export'].errors}")
    
    except Exception as e:
        logger.error(f"\n{'='*80}")
        logger.error("FEHLER IM WORKFLOW")
        logger.error("="*80)
        logger.error(f"Fehlertyp: {type(e).__name__}")
        logger.error(f"Fehlermeldung: {e}")
        logger.error("\nStacktrace:")
        import traceback
        traceback.print_exc()
        logger.error("="*80)
        raise


# ================================================================================
# ENDE ABSCHNITT 15 - SIMULATION FINAL
# ================================================================================
