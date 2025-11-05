"""
Intégration Ollama/Mistral pour génération de réponses
100% Open Source - Fonctionne en local sur CPU
License: MIT
"""

import requests
import json
from typing import Dict, List

class OllamaLLM:
    """Interface avec Ollama pour génération locale"""
    
    def __init__(self, model: str = "mistral", base_url: str = "http://localhost:11434"):
        """
        Args:
            model: Nom du modèle Ollama (mistral, llama2, zephyr, etc.)
            base_url: URL du serveur Ollama
        """
        self.model = model
        self.base_url = base_url
        self.api_url = f"{base_url}/api/generate"
    
    def check_availability(self) -> bool:
        """Vérifie si Ollama est disponible"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=2)
            return response.status_code == 200
        except:
            return False
    
    def generate(self, prompt: str, max_tokens: int = 1000, temperature: float = 0.3) -> str:
        """
        Génère une réponse avec Ollama
        
        Args:
            prompt: Texte d'entrée
            max_tokens: Nombre maximum de tokens
            temperature: Créativité (0.0 = déterministe, 1.0 = créatif)
        
        Returns:
            Réponse générée
        """
        if not self.check_availability():
            raise ConnectionError(
                "❌ Ollama n'est pas accessible. "
                "Installez-le avec: curl https://ollama.ai/install.sh | sh\n"
                f"Puis lancez le modèle: ollama run {self.model}"
            )
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": 0.9
            }
        }
        
        try:
            response = requests.post(self.api_url, json=payload, timeout=120)
            response.raise_for_status()
            
            result = response.json()
            return result.get("response", "")
            
        except requests.exceptions.Timeout:
            return "⏱️ Timeout: La génération a pris trop de temps"
        except Exception as e:
            return f"❌ Erreur de génération: {str(e)}"
    
    def generate_stream(self, prompt: str, max_tokens: int = 1000, temperature: float = 0.3):
        """Génération en streaming (pour interface utilisateur)"""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature
            }
        }
        
        try:
            response = requests.post(self.api_url, json=payload, stream=True, timeout=120)
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    chunk = json.loads(line)
                    if "response" in chunk:
                        yield chunk["response"]
                        
        except Exception as e:
            yield f"❌ Erreur: {str(e)}"


class EnhancedRAGSystem:
    """Système RAG avec génération de réponses complètes"""
    
    def __init__(self, rag_system, llm: OllamaLLM):
        """
        Args:
            rag_system: Instance de RAGSystem (du code précédent)
            llm: Instance de OllamaLLM
        """
        self.rag = rag_system
        self.llm = llm
    
    def answer_with_generation(self, query: str, verbose: bool = True) -> Dict:
        """
        Pipeline complet: retrieve + generate avec réponse finale
        
        Args:
            query: Question de l'utilisateur
            verbose: Afficher les étapes
            
        Returns:
            Dict contenant la réponse, sources et métadonnées
        """
        if verbose:
            print(f"\n🔍 Question: {query}")
            print("📚 Recherche de documents pertinents...")
        
        # 1. Récupération documents
        retrieved_docs = self.rag.retrieve(query)
        
        if verbose:
            print(f"✅ {len(retrieved_docs)} documents trouvés")
            print("\n📝 Génération de la réponse...")
        
        # 2. Génération prompt
        prompt = self.rag.generate_prompt(query, retrieved_docs)
        
        # 3. Génération réponse avec LLM
        answer = self.llm.generate(prompt, max_tokens=1000, temperature=0.3)
        
        # 4. Extraction des sources uniques
        sources = list(set([doc['source'] for doc in retrieved_docs]))
        
        if verbose:
            print("✅ Réponse générée\n")
        
        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "retrieved_documents": retrieved_docs,
            "num_sources": len(sources)
        }
    
    def batch_answer(self, questions: List[str]) -> List[Dict]:
        """Répond à plusieurs questions"""
        results = []
        
        for i, question in enumerate(questions, 1):
            print(f"\n{'='*80}")
            print(f"Question {i}/{len(questions)}")
            print('='*80)
            
            result = self.answer_with_generation(question, verbose=True)
            results.append(result)
        
        return results


# Exemple d'utilisation complète
if __name__ == "__main__":
    # Importez votre RAGSystem du code précédent
    # from rag_system import RAGSystem, Config
    
    # Configuration
    # config = Config()
    # rag_system = RAGSystem(config)
    
    # Initialisation LLM
    llm = OllamaLLM(model="mistral")  # ou "llama2", "zephyr", etc.
    
    # Vérification disponibilité
    if llm.check_availability():
        print("✅ Ollama est accessible")
    else:
        print("❌ Ollama n'est pas accessible")
        print("\n📦 Installation Ollama:")
        print("   1. Téléchargez depuis: https://ollama.ai")
        print("   2. Installez le package")
        print("   3. Lancez: ollama run mistral")
        exit(1)
    
    # Système RAG complet
    # enhanced_rag = EnhancedRAGSystem(rag_system, llm)
    
    # Test de génération simple
    print("\n" + "="*80)
    print("TEST DE GÉNÉRATION")
    print("="*80)
    
    test_prompt = """Tu es un expert en génie civil. Réponds de manière concise et technique.

Question: Quelle est la résistance caractéristique minimale du béton pour des ouvrages courants?

Réponse:"""
    
    response = llm.generate(test_prompt, max_tokens=200, temperature=0.3)
    print(f"\n{response}")
    
    # Exemple avec questions
    questions_test = [
        "Quelles sont les charges permanentes à considérer dans le calcul d'une dalle?",
        "Comment dimensionner une poutre en béton armé selon l'Eurocode 2?",
        "Quels sont les critères de choix d'une fondation superficielle?"
    ]
    
    print("\n" + "="*80)
    print("EXEMPLE DE BATCH DE QUESTIONS")
    print("="*80)
    
    for q in questions_test:
        print(f"  • {q}")
    
    # Pour exécuter:
    # results = enhanced_rag.batch_answer(questions_test)
