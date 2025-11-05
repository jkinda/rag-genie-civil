#!/bin/bash

# Script de Démarrage Rapide - Système RAG Génie Civil
# License: MIT
# Usage: ./quick_start.sh

set -e  # Arrêt en cas d'erreur

# Couleurs pour l'output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Fonctions utilitaires
print_header() {
    echo -e "${BLUE}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${BLUE}║  🏗️  SYSTÈME RAG GÉNIE CIVIL - DÉMARRAGE RAPIDE            ║${NC}"
    echo -e "${BLUE}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo ""
}

print_step() {
    echo -e "${GREEN}▶ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ Erreur: $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ Attention: $1${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

# Vérifications des prérequis
check_prerequisites() {
    print_step "Vérification des prérequis..."
    
    # Vérifier Python
    if ! command -v python3 &> /dev/null; then
        print_error "Python 3 n'est pas installé"
        echo "Installez Python 3.9+ depuis https://www.python.org/"
        exit 1
    fi
    
    PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
    print_success "Python $PYTHON_VERSION détecté"
    
    # Vérifier pip
    if ! command -v pip3 &> /dev/null; then
        print_error "pip n'est pas installé"
        exit 1
    fi
    
    print_success "pip détecté"
    
    # Vérifier Ollama
    if ! command -v ollama &> /dev/null; then
        print_warning "Ollama n'est pas installé"
        echo ""
        echo "Installation d'Ollama:"
        echo "  Linux/macOS: curl -fsSL https://ollama.ai/install.sh | sh"
        echo "  Windows: https://ollama.ai/download"
        echo ""
        read -p "Voulez-vous continuer sans Ollama? (y/n) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    else
        print_success "Ollama détecté"
    fi
    
    echo ""
}

# Créer l'environnement virtuel
setup_venv() {
    print_step "Configuration de l'environnement virtuel..."
    
    if [ -d "venv" ]; then
        print_warning "L'environnement virtuel existe déjà"
        read -p "Voulez-vous le recréer? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            rm -rf venv
        else
            print_success "Utilisation de l'environnement existant"
            return
        fi
    fi
    
    python3 -m venv venv
    print_success "Environnement virtuel créé"
    echo ""
}

# Activer l'environnement virtuel
activate_venv() {
    print_step "Activation de l'environnement virtuel..."
    
    if [ -f "venv/bin/activate" ]; then
        source venv/bin/activate
        print_success "Environnement virtuel activé"
    elif [ -f "venv/Scripts/activate" ]; then
        source venv/Scripts/activate
        print_success "Environnement virtuel activé"
    else
        print_error "Impossible d'activer l'environnement virtuel"
        exit 1
    fi
    echo ""
}

# Installer les dépendances
install_dependencies() {
    print_step "Installation des dépendances Python..."
    echo "Cela peut prendre 5-10 minutes..."
    echo ""
    
    pip install --upgrade pip --quiet
    pip install -r requirements.txt --quiet
    
    print_success "Dépendances installées"
    echo ""
}

# Créer la structure de dossiers
create_structure() {
    print_step "Création de la structure de dossiers..."
    
    mkdir -p data/pdfs
    mkdir -p data/chroma_db
    mkdir -p evaluation
    mkdir -p src
    mkdir -p frontend
    
    print_success "Structure créée"
    echo ""
}

# Vérifier les PDFs
check_pdfs() {
    print_step "Vérification des documents PDF..."
    
    PDF_COUNT=$(find data/pdfs -name "*.pdf" 2>/dev/null | wc -l)
    
    if [ "$PDF_COUNT" -eq 0 ]; then
        print_warning "Aucun PDF trouvé dans data/pdfs/"
        echo ""
        echo "Ajoutez vos PDFs de génie civil dans le dossier data/pdfs/"
        echo "Minimum recommandé: 500 documents"
        echo ""
        read -p "Continuer quand même? (y/n) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    else
        print_success "$PDF_COUNT PDFs trouvés"
    fi
    echo ""
}

# Démarrer Ollama
start_ollama() {
    print_step "Vérification d'Ollama..."
    
    if ! command -v ollama &> /dev/null; then
        print_warning "Ollama n'est pas installé, cette étape sera ignorée"
        return
    fi
    
    # Vérifier si Ollama tourne déjà
    if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
        print_success "Ollama est déjà en cours d'exécution"
    else
        print_warning "Ollama n'est pas démarré"
        echo "Démarrez Ollama dans un autre terminal avec: ollama serve"
        read -p "Appuyez sur Entrée quand Ollama est démarré..." 
    fi
    
    # Vérifier si Mistral est téléchargé
    if ! ollama list | grep -q mistral; then
        print_warning "Le modèle Mistral n'est pas téléchargé"
        echo "Téléchargement de Mistral (environ 4 GB)..."
        ollama pull mistral
        print_success "Mistral téléchargé"
    else
        print_success "Modèle Mistral disponible"
    fi
    echo ""
}

# Indexer les documents
index_documents() {
    print_step "Indexation des documents..."
    
    if [ ! -f "src/rag_system.py" ]; then
        print_error "Le fichier src/rag_system.py n'existe pas"
        echo "Assurez-vous d'avoir tous les fichiers du projet"
        exit 1
    fi
    
    echo "Cette étape peut prendre 30-60 minutes selon le nombre de PDFs..."
    echo ""
    
    python src/rag_system.py
    
    print_success "Indexation terminée"
    echo ""
}

# Lancer l'interface
launch_interface() {
    print_step "Lancement de l'interface Gradio..."
    
    if [ ! -f "src/gradio_interface.py" ]; then
        print_error "Le fichier src/gradio_interface.py n'existe pas"
        exit 1
    fi
    
    echo ""
    echo -e "${GREEN}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${GREEN}║  Interface accessible sur: http://localhost:7860            ║${NC}"
    echo -e "${GREEN}║  Appuyez sur Ctrl+C pour arrêter                           ║${NC}"
    echo -e "${GREEN}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo ""
    
    python src/gradio_interface.py
}

# Menu principal
show_menu() {
    echo ""
    echo "Que voulez-vous faire?"
    echo "  1) Installation complète (première utilisation)"
    echo "  2) Indexer les documents uniquement"
    echo "  3) Lancer l'interface uniquement"
    echo "  4) Exécuter l'évaluation"
    echo "  5) Tout réinitialiser"
    echo "  6) Quitter"
    echo ""
    read -p "Votre choix (1-6): " choice
    
    case $choice in
        1)
            print_header
            check_prerequisites
            setup_venv
            activate_venv
            install_dependencies
            create_structure
            check_pdfs
            start_ollama
            index_documents
            launch_interface
            ;;
        2)
            print_header
            activate_venv
            check_pdfs
            index_documents
            ;;
        3)
            print_header
            activate_venv
            start_ollama
            launch_interface
            ;;
        4)
            print_header
            activate_venv
            if [ -f "evaluation/evaluate.py" ]; then
                python evaluation/evaluate.py
            else
                print_error "Le fichier evaluation/evaluate.py n'existe pas"
            fi
            ;;
        5)
            print_warning "Cette action supprimera:"
            echo "  - L'environnement virtuel (venv/)"
            echo "  - Les données indexées (data/chroma_db/)"
            echo ""
            read -p "Êtes-vous sûr? (y/n) " -n 1 -r
            echo
            if [[ $REPLY =~ ^[Yy]$ ]]; then
                rm -rf venv/
                rm -rf data/chroma_db/
                print_success "Réinitialisation terminée"
            fi
            ;;
        6)
            echo "Au revoir!"
            exit 0
            ;;
        *)
            print_error "Choix invalide"
            show_menu
            ;;
    esac
}

# Point d'entrée principal
main() {
    print_header
    show_menu
}

# Exécution
main
