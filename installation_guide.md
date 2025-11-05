# 📦 Guide d'Installation Complet

## Configuration Système Requise

### Minimum
- **CPU**: 4 cœurs (Intel i5 ou équivalent)
- **RAM**: 8 GB
- **Stockage**: 10 GB disponible
- **OS**: Ubuntu 20.04+, macOS 10.15+, Windows 10+
- **Python**: 3.9+

### Recommandé
- **CPU**: 8 cœurs (Intel i7/i9 ou Ryzen 7/9)
- **RAM**: 16 GB
- **Stockage**: 20 GB SSD
- **GPU**: Optionnel (améliore vitesse)

---

## Installation Étape par Étape

### 1. Installation Python

#### Linux (Ubuntu/Debian)
```bash
sudo apt update
sudo apt install python3.9 python3.9-venv python3-pip
```

#### macOS
```bash
# Avec Homebrew
brew install python@3.9
```

#### Windows
Téléchargez Python depuis [python.org](https://www.python.org/downloads/)

### 2. Cloner le Repository

```bash
git clone https://github.com/votre-username/rag-genie-civil.git
cd rag-genie-civil
```

### 3. Créer un Environnement Virtuel

```bash
# Créer l'environnement
python3 -m venv venv

# Activer l'environnement
# Linux/macOS:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

Vous devriez voir `(venv)` dans votre terminal.

### 4. Installer les Dépendances Python

```bash
# Mise à jour pip
pip install --upgrade pip

# Installation des dépendances
pip install -r requirements.txt
```

Cette étape peut prendre 5-10 minutes selon votre connexion.

### 5. Installation d'Ollama (LLM Local)

#### Linux
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

#### macOS
```bash
# Méthode 1: Homebrew
brew install ollama

# Méthode 2: Installeur officiel
# Téléchargez depuis https://ollama.ai/download
```

#### Windows
1. Téléchargez l'installeur depuis [ollama.ai/download](https://ollama.ai/download)
2. Exécutez l'installeur
3. Redémarrez votre ordinateur

### 6. Démarrer Ollama

```bash
# Démarrer le service Ollama
ollama serve
```

Laissez ce terminal ouvert. Ollama doit tourner en arrière-plan.

### 7. Télécharger le Modèle Mistral

Dans un **nouveau terminal** (avec venv activé):

```bash
# Télécharger Mistral-7B (environ 4 GB)
ollama pull mistral

# Vérifier l'installation
ollama list
```

Vous devriez voir `mistral:latest` dans la liste.

### 8. Préparer la Structure de Données

```bash
# Créer les dossiers nécessaires
mkdir -p data/pdfs
mkdir -p data/chroma_db
mkdir -p evaluation
```

### 9. Ajouter Vos Documents PDF

Placez vos PDFs de génie civil dans `data/pdfs/`:

```bash
# Exemple de sources à collecter:
# - Eurocodes (EC0, EC1, EC2, EC3, EC7, EC8)
# - DTU (Documents Techniques Unifiés)
# - BAEL (Béton Armé aux États Limites)
# - Cours universitaires
# - Guides techniques
```

**Minimum requis**: 500 documents (viser 1000+ pour meilleure performance)

### 10. Indexer les Documents

```bash
# Lancer l'indexation
python src/rag_system.py
```

Cette étape peut prendre 30-60 minutes selon le nombre de PDFs.

Sortie attendue:
```
📄 Traitement de X PDFs...
✅ Y chunks créés depuis X PDFs
🔄 Chargement du modèle d'embeddings...
✅ Modèle chargé
🔄 Indexation de Y documents...
✅ Indexation terminée: Y documents
```

---

## Lancement du Système

### Option 1: Interface Gradio (Recommandé)

```bash
# Terminal 1: Ollama (si pas déjà lancé)
ollama serve

# Terminal 2: Interface Gradio
python src/gradio_interface.py
```

Accédez à: **http://localhost:7860**

### Option 2: API REST

```bash
# Terminal 1: Ollama
ollama serve

# Terminal 2: API FastAPI
python src/api.py
```

API accessible sur: **http://localhost:8000**

Documentation API: **http://localhost:8000/docs**

---

## Vérification de l'Installation

### Test 1: Vérifier Python et Dépendances

```bash
python -c "import sentence_transformers, chromadb, gradio; print('✅ Toutes les dépendances installées')"
```

### Test 2: Vérifier Ollama

```bash
curl http://localhost:11434/api/tags
```

Devrait retourner la liste des modèles.

### Test 3: Test Complet du Système

```bash
python -c "
from src.rag_system import RAGSystem, Config
config = Config()
rag = RAGSystem(config)
print('✅ Système RAG opérationnel')
"
```

---

## Dépannage

### Problème: "ModuleNotFoundError"

**Solution**:
```bash
# Vérifier que venv est activé
which python  # Devrait pointer vers venv/bin/python

# Réinstaller les dépendances
pip install -r requirements.txt --force-reinstall
```

### Problème: Ollama ne démarre pas

**Linux/macOS**:
```bash
# Vérifier le statut
systemctl status ollama

# Redémarrer
systemctl restart ollama
```

**Windows**:
- Vérifiez dans le Gestionnaire des tâches
- Redémarrez le service "Ollama"

### Problème: "Connection refused" à Ollama

**Solution**:
```bash
# Vérifier qu'Ollama tourne
curl http://localhost:11434

# Si erreur, démarrer Ollama
ollama serve
```

### Problème: Mémoire insuffisante

**Solution**:
- Utilisez un modèle plus léger:
  ```bash
  ollama pull mistral:7b-instruct-q4_0  # Version quantifiée
  ```
- Réduire le nombre de documents indexés simultanément
- Fermer les applications gourmandes

### Problème: Indexation lente

**Solutions**:
1. Réduire `CHUNK_SIZE` dans `src/rag_system.py`
2. Utiliser un SSD plutôt qu'un HDD
3. Augmenter le batch_size d'indexation

---

## Optimisations Performance

### Pour CPU Faible (< 8 GB RAM)

```python
# Dans src/rag_system.py, modifier:
class Config:
    CHUNK_SIZE = 300  # Au lieu de 500
    TOP_K_RETRIEVAL = 3  # Au lieu de 5
```

### Pour Accélérer l'Inférence

```bash
# Utiliser un modèle quantifié (plus léger)
ollama pull mistral:7b-instruct-q4_0
```

Dans `src/ollama_integration.py`:
```python
llm = OllamaLLM(model="mistral:7b-instruct-q4_0")
```

### Pour Réduire l'Usage Disque

```python
# Activer la compression dans ChromaDB
import chromadb
client = chromadb.PersistentClient(
    path="./data/chroma_db",
    settings=chromadb.Settings(
        anonymized_telemetry=False,
        allow_reset=True
    )
)
```

---

## Mise à Jour

```bash
# Récupérer les dernières modifications
git pull origin main

# Mettre à jour les dépendances
pip install -r requirements.txt --upgrade

# Mettre à jour Ollama
ollama pull mistral
```

---

## Désinstallation

```bash
# Supprimer l'environnement virtuel
rm -rf venv/

# Supprimer les données
rm -rf data/

# Désinstaller Ollama
# Linux:
sudo systemctl stop ollama
sudo systemctl disable ollama
sudo rm /usr/local/bin/ollama

# macOS:
brew uninstall ollama

# Windows: Utiliser "Ajout/Suppression de programmes"
```

---

## Support

Si vous rencontrez des problèmes:

1. **Documentation Ollama**: https://github.com/ollama/ollama/blob/main/docs/troubleshooting.md
2. **Issues GitHub**: Ouvrez une issue sur le repo
3. **Discord Communauté**: [Lien vers Discord]

---

## Prochaines Étapes

Une fois l'installation terminée:

1. ✅ Lisez le [README.md](README.md) pour comprendre l'architecture
2. ✅ Consultez le [guide de collecte de données](docs/data_collection.md)
3. ✅ Testez le système avec les questions d'exemple
4. ✅ Lancez l'évaluation: `python evaluation/evaluate.py`
5. ✅ Personnalisez selon vos besoins

**Bon courage pour le hackathon! 🚀**
