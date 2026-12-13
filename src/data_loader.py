"""
Chargement des fichiers sources (Excel HCP / RGPH, Excel générique, PDF)
et transformation en documents textuels prêts à être indexés.
"""

import logging
import math
import os
import re
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".xlsx", ".xls", ".pdf")
LINES_PER_CHUNK = 25


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and value.strip() == ""


def _clean(value: Any) -> str:
    """Normalise un libellé (espaces insécables, retours à la ligne...)."""
    return re.sub(r"\s+", " ", str(value).replace("\xa0", " ")).strip()


def _format_value(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return f"{int(value):,}".replace(",", " ")
    if isinstance(value, int):
        return f"{value:,}".replace(",", " ")
    return _clean(value)


def _safe_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Garde uniquement des valeurs simples et sérialisables."""
    safe = {}
    for k, v in meta.items():
        if _is_empty(v):
            continue
        if isinstance(v, (str, int, float, bool)):
            safe[str(k)] = v
        else:
            safe[str(k)] = str(v)
    return safe


def _unit_type(name: str) -> str:
    lowered = name.lower()
    for prefix, label in (
        ("ensemble du territoire", "national"),
        ("région", "région"),
        ("préfecture", "préfecture"),
        ("province", "province"),
        ("cercle", "cercle"),
        ("arrondissement", "arrondissement"),
        ("commune", "commune"),
        ("dont le centre", "centre urbain"),
    ):
        if lowered.startswith(prefix):
            return label
    return "autre"


class DataLoader:
    """Chargeur de données pour différents formats"""

    def __init__(self, data_dir: str = "data/raw", region: Optional[str] = "Souss-Massa"):
        self.data_dir = data_dir
        self.region = region
        os.makedirs(data_dir, exist_ok=True)

    # ------------------------------------------------------------------ Excel
    def load_excel(self, filepath: str) -> List[Dict[str, Any]]:
        """Charge toutes les feuilles d'un classeur Excel."""
        try:
            sheets = pd.read_excel(filepath, sheet_name=None, header=None)
        except Exception as e:
            logger.error(f"Erreur lors du chargement Excel {filepath}: {e}")
            return []

        filename = os.path.basename(filepath)
        documents: List[Dict[str, Any]] = []
        for sheet_name, raw in sheets.items():
            raw = raw.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
            if raw.empty:
                continue
            header_row = self._find_territorial_header(raw)
            try:
                if header_row is not None:
                    docs = self._load_territorial_sheet(raw, header_row, filename, sheet_name)
                elif raw.shape[1] <= 2 and not self._has_numbers(raw):
                    docs = self._load_text_sheet(raw, filename, sheet_name)
                else:
                    docs = self._load_generic_sheet(raw, filename, sheet_name)
            except Exception as e:
                logger.error(f"Feuille '{sheet_name}' ignorée ({filename}): {e}")
                docs = []
            documents.extend(docs)

        logger.info(f"{len(documents)} documents créés depuis {filename}")
        return documents

    @staticmethod
    def _has_numbers(raw: pd.DataFrame) -> bool:
        return any(
            isinstance(v, (int, float)) and not _is_empty(v)
            for v in raw.to_numpy().ravel()
        )

    @staticmethod
    def _find_territorial_header(raw: pd.DataFrame) -> Optional[int]:
        """Repère la ligne d'en-tête 'Code géographique' des tableaux du RGPH."""
        first_col = raw.iloc[:10, 0].map(lambda v: str(v).lower())
        for i, v in first_col.items():
            if "code géographique" in v or "code geographique" in v:
                return int(i)
        return None

    def _build_column_labels(self, raw: pd.DataFrame, header_row: int):
        """Construit (groupe, libellé) pour chaque colonne à partir d'en-têtes multi-lignes."""
        levels = [raw.iloc[r].tolist() for r in range(header_row + 1)]
        ncols = raw.shape[1]
        labels = {}
        if header_row >= 2:
            # Niveau 0 = groupe (ex. 'Sexe : Ensemble'), niveau 1 = indicateur, niveau 2 = modalité
            group, indicator = None, None
            for c in range(2, ncols):
                g, ind, sub = levels[0][c], levels[1][c], levels[2][c]
                if not _is_empty(g):
                    group, indicator = _clean(g), None
                if not _is_empty(ind):
                    indicator = _clean(ind)
                elif _is_empty(sub):
                    indicator = None
                if indicator is None:
                    continue
                label = indicator if _is_empty(sub) else f"{indicator} - {_clean(sub)}"
                labels[c] = (group, label)
        else:
            # Niveau 0 = indicateur, niveau 1 = modalité (ou alias pour une colonne seule)
            top = levels[0]
            sub_row = levels[header_row]
            indicator = None
            for c in range(2, ncols):
                if not _is_empty(top[c]):
                    indicator = _clean(top[c])
                    single = c + 1 >= ncols or not _is_empty(top[c + 1])
                    if single or _is_empty(sub_row[c]):
                        labels[c] = (None, indicator)
                        continue
                if indicator is None or _is_empty(sub_row[c]):
                    continue
                labels[c] = (None, f"{indicator} - {_clean(sub_row[c])}")
        return labels

    def _select_rows(self, data: pd.DataFrame) -> List[int]:
        """Garde le total national, les totaux régionaux et tout le détail de la région ciblée."""
        names = data.iloc[:, 1].map(_clean)
        if not self.region:
            return list(data.index)
        keep, in_region = [], False
        for idx, name in names.items():
            low = name.lower()
            if low.startswith("région"):
                in_region = self.region.lower() in low
                keep.append(idx)
            elif low.startswith("ensemble du territoire") or in_region:
                keep.append(idx)
        return keep

    def _load_territorial_sheet(self, raw, header_row, filename, sheet_name):
        context = _clean(raw.iloc[0, 0]) if not _is_empty(raw.iloc[0, 0]) else ""
        theme = "Ménages et habitat" if "nage" in sheet_name.lower() else "Population"
        labels = self._build_column_labels(raw, header_row)
        data = raw.iloc[header_row + 1:]
        data = data[~data.iloc[:, 1].map(_is_empty)]

        source = "RGPH 2024" if "rgph" in filename.lower() else filename
        documents = []
        region_name, parent = None, None
        selected = set(self._select_rows(data))
        for idx, row in data.iterrows():
            name = _clean(row.iloc[1])
            utype = _unit_type(name)
            if utype == "région":
                region_name, parent = name, None
            elif utype in ("préfecture", "province"):
                parent = name
            elif utype == "national":
                region_name, parent = None, None
            if idx not in selected:
                continue

            code = "" if _is_empty(row.iloc[0]) else _format_value(row.iloc[0]).replace(" ", "")
            location = name
            if utype in ("national", "région"):
                hierarchy = []
            elif utype in ("préfecture", "province"):
                hierarchy = [region_name]
            else:
                hierarchy = [parent, region_name]
            hierarchy = [p for p in hierarchy if p]
            if hierarchy:
                location += " (" + ", ".join(hierarchy) + ")"

            # Regrouper les valeurs par groupe (ex. sexe)
            grouped: Dict[Optional[str], List[str]] = {}
            for c, (group, label) in labels.items():
                value = row.iloc[c]
                if _is_empty(value):
                    continue
                grouped.setdefault(group, []).append(f"- {label} : {_format_value(value)}")

            for group, lines in grouped.items():
                for start in range(0, len(lines), LINES_PER_CHUNK):
                    chunk = lines[start:start + LINES_PER_CHUNK]
                    title_parts = [source, theme, context, group]
                    title = " | ".join(p for p in title_parts if p)
                    text = f"{title}\nTerritoire : {location}"
                    if code:
                        text += f" [code géographique {code}]"
                    text += "\n" + "\n".join(chunk)
                    documents.append({
                        "text": text,
                        "metadata": _safe_metadata({
                            "filename": filename,
                            "sheet": sheet_name,
                            "type": "excel_rgph",
                            "territoire": name,
                            "niveau": utype,
                            "province": parent,
                            "region": region_name,
                            "code": code,
                            "groupe": group,
                            "year": 2024 if "2024" in filename else None,
                        }),
                    })
        return documents

    def _load_text_sheet(self, raw, filename, sheet_name):
        """Feuilles de texte (définitions, avis, signes conventionnels)."""
        lines = []
        for _, row in raw.iterrows():
            cells = [_clean(v) for v in row.tolist() if not _is_empty(v)]
            if cells:
                lines.append(" : ".join(cells) if len(cells) == 2 else " ".join(cells))
        if not lines:
            return []

        title = sheet_name.replace("_", " ")
        # Découpe en sections : une ligne courte se terminant par ':' ouvre une nouvelle section
        sections, current = [], []
        for line in lines:
            if line.endswith(":") and len(line) < 150 and current:
                sections.append(current)
                current = []
            current.append(line)
        if current:
            sections.append(current)

        documents = []
        for i, section in enumerate(sections):
            documents.append({
                "text": f"{title} ({filename})\n" + "\n".join(section),
                "metadata": _safe_metadata({
                    "filename": filename, "sheet": sheet_name, "type": "excel_texte", "section": i,
                }),
            })
        return documents

    def _load_generic_sheet(self, raw, filename, sheet_name):
        """Tableau simple : première ligne = en-têtes, une ligne = un document."""
        headers = [
            _clean(h) if not _is_empty(h) else f"Colonne {i + 1}"
            for i, h in enumerate(raw.iloc[0].tolist())
        ]
        documents = []
        for idx, row in raw.iloc[1:].iterrows():
            pairs = [
                f"{headers[i]} : {_format_value(v)}"
                for i, v in enumerate(row.tolist())
                if not _is_empty(v)
            ]
            if not pairs:
                continue
            documents.append({
                "text": f"{filename} | feuille {sheet_name}\n" + "\n".join(pairs),
                "metadata": _safe_metadata({
                    "filename": filename, "sheet": sheet_name, "row": int(idx), "type": "excel",
                }),
            })
        return documents

    # -------------------------------------------------------------------- PDF
    def load_pdf(self, filepath: str) -> List[Dict[str, Any]]:
        try:
            import pdfplumber
        except ImportError:
            logger.error("pdfplumber n'est pas installé")
            return []

        filename = os.path.basename(filepath)
        documents = []
        try:
            with pdfplumber.open(filepath) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    text = page.extract_text() or ""
                    text = " ".join(text.split())
                    if text:
                        documents.append({
                            "text": f"{filename} (page {page_num})\n{text}",
                            "metadata": {"filename": filename, "page": page_num, "type": "pdf"},
                        })
                    for table in page.extract_tables() or []:
                        table_text = self._format_table(table)
                        if table_text:
                            documents.append({
                                "text": f"{filename} (page {page_num}, tableau)\n{table_text}",
                                "metadata": {"filename": filename, "page": page_num, "type": "pdf_table"},
                            })
        except Exception as e:
            logger.error(f"Erreur lors du chargement PDF {filepath}: {e}")
            return []
        logger.info(f"{len(documents)} documents créés depuis {filename}")
        return documents

    @staticmethod
    def _format_table(table: List[List[Any]]) -> str:
        rows = [" | ".join(_clean(c) if c else "" for c in row) for row in table if row]
        return "\n".join(r for r in rows if r.strip(" |"))

    # ------------------------------------------------------------------- Tout
    def load_file(self, filepath: str) -> List[Dict[str, Any]]:
        ext = os.path.splitext(filepath)[1].lower()
        if os.path.getsize(filepath) == 0:
            logger.warning(f"Fichier vide ignoré: {filepath}")
            return []
        if ext in (".xlsx", ".xls"):
            return self.load_excel(filepath)
        if ext == ".pdf":
            return self.load_pdf(filepath)
        return []

    def list_files(self) -> List[str]:
        return sorted(
            os.path.join(self.data_dir, f)
            for f in os.listdir(self.data_dir)
            if f.lower().endswith(SUPPORTED_EXTENSIONS)
            and os.path.isfile(os.path.join(self.data_dir, f))
        )

    def load_all(self) -> List[Dict[str, Any]]:
        documents = []
        for path in self.list_files():
            documents.extend(self.load_file(path))
        logger.info(f"Total: {len(documents)} documents chargés")
        return documents
