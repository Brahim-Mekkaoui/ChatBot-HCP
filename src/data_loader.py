import pandas as pd
import os
from typing import List, Dict, Any, Optional
import PyPDF2
import pdfplumber
import json
import logging

logger = logging.getLogger(__name__)

class DataLoader:
    """Chargeur de données pour différents formats"""
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
    
    def load_excel(self, filepath: str) -> List[Dict[str, Any]]:
        """
        Charge un fichier Excel et retourne les données structurées
        
        Args:
            filepath: Chemin vers le fichier Excel
            
        Returns:
            Liste de documents avec métadonnées
        """
        try:
            # Lire toutes les feuilles
            excel_data = pd.read_excel(filepath, sheet_name=None)
            documents = []
            
            for sheet_name, df in excel_data.items():
                # Nettoyer le DataFrame
                df = df.replace({pd.NA: None, 'NaN': None})
                
                # Convertir en dictionnaire
                records = df.to_dict('records')
                
                # Créer un document par ligne
                for idx, record in enumerate(records):
                    if any(v is not None for v in record.values()):
                        # Filtrer les valeurs None
                        clean_record = {k: v for k, v in record.items() if v is not None}
                        
                        # Créer un texte à partir des données
                        text = f"Feuille {sheet_name}: "
                        text += " ".join([f"{k}: {v}" for k, v in clean_record.items()])
                        
                        documents.append({
                            'text': text,
                            'metadata': {
                                'filename': os.path.basename(filepath),
                                'sheet': sheet_name,
                                'row': idx,
                                'type': 'excel',
                                **clean_record
                            }
                        })
            
            logger.info(f"Chargé {len(documents)} lignes depuis {filepath}")
            return documents
            
        except Exception as e:
            logger.error(f"Erreur lors du chargement Excel {filepath}: {e}")
            return []
    
    def load_pdf(self, filepath: str) -> List[Dict[str, Any]]:
        """
        Charge un fichier PDF et retourne les données structurées
        
        Args:
            filepath: Chemin vers le fichier PDF
            
        Returns:
            Liste de documents avec métadonnées
        """
        try:
            documents = []
            
            with pdfplumber.open(filepath) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    text = page.extract_text()
                    
                    if text:
                        # Nettoyer le texte
                        text = ' '.join(text.split())
                        
                        # Essayer d'extraire les tableaux
                        tables = page.extract_tables()
                        
                        # Ajouter le texte de la page
                        documents.append({
                            'text': text,
                            'metadata': {
                                'filename': os.path.basename(filepath),
                                'page': page_num,
                                'type': 'pdf',
                                'has_tables': bool(tables)
                            }
                        })
                        
                        # Ajouter les tableaux comme documents séparés
                        if tables:
                            for table in tables:
                                table_text = self._format_table(table)
                                if table_text:
                                    documents.append({
                                        'text': table_text,
                                        'metadata': {
                                            'filename': os.path.basename(filepath),
                                            'page': page_num,
                                            'type': 'pdf_table'
                                        }
                                    })
            
            logger.info(f"Chargé {len(documents)} pages depuis {filepath}")
            return documents
            
        except Exception as e:
            logger.error(f"Erreur lors du chargement PDF {filepath}: {e}")
            return []
    
    def _format_table(self, table: List[List[str]]) -> str:
        """
        Formate un tableau en texte
        
        Args:
            table: Tableau extrait du PDF
            
        Returns:
            Texte formaté
        """
        if not table:
            return ""
        
        text = "Tableau: "
        for row in table:
            row_text = " | ".join([str(cell) if cell else "" for cell in row])
            text += row_text + " "
        
        return text.strip()
    
    def load_all(self, extensions: List[str] = None) -> List[Dict[str, Any]]:
        """
        Charge tous les fichiers du dossier data/raw
        
        Args:
            extensions: Liste des extensions à charger
            
        Returns:
            Liste de tous les documents
        """
        if extensions is None:
            extensions = ['.xlsx', '.xls', '.pdf']
        
        all_documents = []
        
        for file in os.listdir(self.data_dir):
            filepath = os.path.join(self.data_dir, file)
            
            if not os.path.isfile(filepath):
                continue
            
            extension = os.path.splitext(file)[1].lower()
            
            if extension in extensions:
                if extension in ['.xlsx', '.xls']:
                    docs = self.load_excel(filepath)
                elif extension == '.pdf':
                    docs = self.load_pdf(filepath)
                else:
                    continue
                
                all_documents.extend(docs)
        
        logger.info(f"Total: {len(all_documents)} documents chargés")
        return all_documents
    
    def create_sample_data(self):
        """
        Crée un fichier Excel d'exemple si aucun fichier n'existe
        """
        sample_file = os.path.join(self.data_dir, "indicateurs_hcp.xlsx")
        
        if os.path.exists(sample_file):
            logger.info("Les données d'exemple existent déjà")
            return
        
        # Créer des données d'exemple
        data = {
            'Année': [2020, 2021, 2022, 2023, 2024],
            'Population': [2500000, 2550000, 2600000, 2650000, 2700000],
            'Taux_Chomage': [12.5, 11.8, 11.2, 10.5, 9.8],
            'PIB_Croissance': [3.2, 4.5, 6.1, 5.2, 4.8],
            'Alphabétisation': [85.2, 86.1, 87.0, 88.2, 89.1],
            'Urbain': [62.5, 63.0, 63.8, 64.5, 65.2],
            'Rural': [37.5, 37.0, 36.2, 35.5, 34.8],
        }
        
        df = pd.DataFrame(data)
        
        # Ajouter des données par province
        provinces_data = {
            'Province': ['Agadir', 'Taroudant', 'Tiznit', 'Sidi Ifni'],
            'Population_2023': [500000, 250000, 150000, 120000],
            'Taux_Chomage_2023': [10.5, 12.3, 11.8, 13.2],
            'Agricole_PIB': [15, 45, 40, 35],
            'Industrie_PIB': [35, 20, 22, 18],
            'Services_PIB': [50, 35, 38, 47],
        }
        
        df_provinces = pd.DataFrame(provinces_data)
        
        # Écrire dans Excel
        with pd.ExcelWriter(sample_file, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Indicateurs_Regionaux', index=False)
            df_provinces.to_excel(writer, sheet_name='Indicateurs_Provinces', index=False)
            
            # Ajouter une feuille avec des métadonnées
            meta = pd.DataFrame({
                'Indicateur': ['Population', 'Taux_Chomage', 'PIB_Croissance', 'Alphabétisation'],
                'Unité': ['Personnes', 'Pourcentage', 'Pourcentage', 'Pourcentage'],
                'Source': ['HCP 2023', 'HCP 2023', 'HCP 2023', 'HCP 2023'],
                'Dernière_MAJ': ['2023-12-31', '2023-12-31', '2023-12-31', '2023-12-31']
            })
            meta.to_excel(writer, sheet_name='Metadonnees', index=False)
        
        logger.info(f"Données d'exemple créées: {sample_file}")