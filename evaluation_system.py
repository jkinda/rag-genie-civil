"""
Système d'Évaluation pour le RAG Génie Civil
Mesure la précision du retrieval et la pertinence des réponses
License: MIT
"""

import json
from pathlib import Path
from typing import List, Dict
import numpy as np
from datetime import datetime
import time

class RAGEvaluator:
    """Évaluateur complet du système RAG"""
    
    def __init__(self, enhanced_rag_system):
        """
        Args:
            enhanced_rag_system: Instance de EnhancedRAGSystem
        """
        self.rag = enhanced_rag_system
        self.results = []
    
    def load_test_questions(self, filepath: str) -> List[Dict]:
        """Charge les questions de test depuis JSON"""
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def evaluate_retrieval_precision(self, retrieved_sources: List[str], 
                                     expected_sources: List[str]) -> float:
        """
        Calcule la précision du retrieval
        Précision = Nombre de sources pertinentes / Nombre total de sources récupérées
        """
        if not retrieved_sources:
            return 0.0
        
        relevant = len(set(retrieved_sources) & set(expected_sources))
        return relevant / len(retrieved_sources)
    
    def evaluate_retrieval_recall(self, retrieved_sources: List[str],
                                  expected_sources: List[str]) -> float:
        """
        Calcule le recall du retrieval
        Recall = Nombre de sources pertinentes trouvées / Total sources attendues
        """
        if not expected_sources:
            return 0.0
        
        relevant = len(set(retrieved_sources) & set(expected_sources))
        return relevant / len(expected_sources)
    
    def evaluate_single_question(self, test_case: Dict, verbose: bool = True) -> Dict:
        """Évalue une question unique"""
        
        question = test_case['question']
        expected_sources = test_case.get('expected_sources', [])
        expected_concepts = test_case.get('expected_concepts', [])
        
        if verbose:
            print(f"\n{'='*80}")
            print(f"Question: {question}")
            print(f"Sources attendues: {expected_sources}")
        
        # Mesure du temps
        start_time = time.time()
        
        # Exécution de la requête
        result = self.rag.answer_with_generation(question, verbose=False)
        
        retrieval_time = time.time() - start_time
        
        # Calcul des métriques
        retrieved_sources = result['sources']
        
        precision = self.evaluate_retrieval_precision(retrieved_sources, expected_sources)
        recall = self.evaluate_retrieval_recall(retrieved_sources, expected_sources)
        
        # F1-Score
        if precision + recall > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0.0
        
        # Vérification des concepts dans la réponse
        answer_lower = result['answer'].lower()
        concepts_found = [c for c in expected_concepts 
                         if c.lower() in answer_lower]
        concept_coverage = len(concepts_found) / len(expected_concepts) if expected_concepts else None
        
        evaluation = {
            "question": question,
            "expected_sources": expected_sources,
            "retrieved_sources": retrieved_sources,
            "answer": result['answer'],
            "metrics": {
                "retrieval_precision": precision,
                "retrieval_recall": recall,
                "f1_score": f1_score,
                "concept_coverage": concept_coverage,
                "response_time_seconds": retrieval_time,
                "num_documents_retrieved": len(result['retrieved_documents'])
            }
        }
        
        if verbose:
            print(f"\nMétriques:")
            print(f"  Précision: {precision:.2%}")
            print(f"  Recall: {recall:.2%}")
            print(f"  F1-Score: {f1_score:.2%}")
            if concept_coverage is not None:
                print(f"  Couverture concepts: {concept_coverage:.2%}")
            print(f"  Temps réponse: {retrieval_time:.2f}s")
            print(f"\nSources récupérées: {retrieved_sources}")
            print(f"\nRéponse (premiers 200 caractères):")
            print(f"  {result['answer'][:200]}...")
        
        return evaluation
    
    def evaluate_all(self, test_questions: List[Dict], save_results: bool = True) -> Dict:
        """Évalue toutes les questions de test"""
        
        print(f"\n{'='*80}")
        print(f"ÉVALUATION COMPLÈTE DU SYSTÈME RAG")
        print(f"{'='*80}")
        print(f"\nNombre de questions: {len(test_questions)}")
        print(f"Début: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        all_results = []
        
        for i, test_case in enumerate(test_questions, 1):
            print(f"\n[{i}/{len(test_questions)}]", end=" ")
            
            result = self.evaluate_single_question(test_case, verbose=True)
            all_results.append(result)
            
            # Pause entre requêtes pour éviter surcharge
            time.sleep(0.5)
        
        # Calcul des statistiques globales
        metrics = [r['metrics'] for r in all_results]
        
        avg_precision = np.mean([m['retrieval_precision'] for m in metrics])
        avg_recall = np.mean([m['retrieval_recall'] for m in metrics])
        avg_f1 = np.mean([m['f1_score'] for m in metrics])
        avg_time = np.mean([m['response_time_seconds'] for m in metrics])
        
        concept_coverages = [m['concept_coverage'] for m in metrics if m['concept_coverage'] is not None]
        avg_concept_coverage = np.mean(concept_coverages) if concept_coverages else None
        
        summary = {
            "evaluation_date": datetime.now().isoformat(),
            "total_questions": len(test_questions),
            "global_metrics": {
                "average_precision": avg_precision,
                "average_recall": avg_recall,
                "average_f1_score": avg_f1,
                "average_concept_coverage": avg_concept_coverage,
                "average_response_time": avg_time,
                "min_response_time": min([m['response_time_seconds'] for m in metrics]),
                "max_response_time": max([m['response_time_seconds'] for m in metrics])
            },
            "detailed_results": all_results
        }
        
        # Affichage du résumé
        print(f"\n{'='*80}")
        print(f"RÉSUMÉ DES RÉSULTATS")
        print(f"{'='*80}")
        print(f"\n📊 Métriques Globales:")
        print(f"  Précision moyenne:        {avg_precision:.2%} {'✅' if avg_precision >= 0.95 else '⚠️'}")
        print(f"  Recall moyen:             {avg_recall:.2%}")
        print(f"  F1-Score moyen:           {avg_f1:.2%}")
        if avg_concept_coverage:
            print(f"  Couverture concepts:      {avg_concept_coverage:.2%}")
        print(f"\n⏱️  Temps de Réponse:")
        print(f"  Moyenne:                  {avg_time:.2f}s {'✅' if avg_time < 10 else '⚠️'}")
        print(f"  Minimum:                  {summary['global_metrics']['min_response_time']:.2f}s")
        print(f"  Maximum:                  {summary['global_metrics']['max_response_time']:.2f}s")
        
        # Objectifs du hackathon
        print(f"\n🎯 Objectifs Hackathon:")
        precision_status = "✅ ATTEINT" if avg_precision >= 0.95 else "❌ NON ATTEINT"
        time_status = "✅ ATTEINT" if avg_time < 10 else "⚠️  LIMITE"
        print(f"  Précision >= 95%:         {precision_status}")
        print(f"  Temps < 10s:              {time_status}")
        
        # Sauvegarde des résultats
        if save_results:
            results_path = Path("evaluation/results.json")
            results_path.parent.mkdir(exist_ok=True)
            
            with open(results_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            
            print(f"\n💾 Résultats sauvegardés: {results_path}")
        
        return summary
    
    def generate_report(self, summary: Dict, output_path: str = "evaluation/report.md"):
        """Génère un rapport markdown détaillé"""
        
        report = f"""# Rapport d'Évaluation - Système RAG Génie Civil

**Date**: {summary['evaluation_date']}  
**Questions évaluées**: {summary['total_questions']}

## 📊 Métriques Globales

| Métrique | Valeur | Objectif | Status |
|----------|--------|----------|--------|
| Précision Retrieval | {summary['global_metrics']['average_precision']:.2%} | 95% | {'✅' if summary['global_metrics']['average_precision'] >= 0.95 else '❌'} |
| Recall Retrieval | {summary['global_metrics']['average_recall']:.2%} | - | - |
| F1-Score | {summary['global_metrics']['average_f1_score']:.2%} | - | - |
| Couverture Concepts | {summary['global_metrics']['average_concept_coverage']:.2%} | - | - |
| Temps Réponse Moyen | {summary['global_metrics']['average_response_time']:.2f}s | <10s | {'✅' if summary['global_metrics']['average_response_time'] < 10 else '⚠️'} |

## 🎯 Performance Détaillée

### Distribution des Précisions

"""
        
        # Répartition par tranche de précision
        precisions = [r['metrics']['retrieval_precision'] for r in summary['detailed_results']]
        
        ranges = [(0.9, 1.0), (0.8, 0.9), (0.7, 0.8), (0.6, 0.7), (0.0, 0.6)]
        for low, high in ranges:
            count = len([p for p in precisions if low <= p < high])
            percentage = count / len(precisions) * 100
            bar = '█' * int(percentage / 2)
            report += f"- {low:.0%}-{high:.0%}: {count:2d} questions ({percentage:5.1f}%) {bar}\n"
        
        # Meilleures et pires performances
        sorted_results = sorted(summary['detailed_results'], 
                              key=lambda x: x['metrics']['retrieval_precision'],
                              reverse=True)
        
        report += f"\n### 🏆 Top 3 Meilleures Questions\n\n"
        for i, r in enumerate(sorted_results[:3], 1):
            report += f"{i}. **Précision: {r['metrics']['retrieval_precision']:.2%}**\n"
            report += f"   - Question: {r['question']}\n"
            report += f"   - Temps: {r['metrics']['response_time_seconds']:.2f}s\n\n"
        
        report += f"### ⚠️ Top 3 Questions à Améliorer\n\n"
        for i, r in enumerate(sorted_results[-3:], 1):
            report += f"{i}. **Précision: {r['metrics']['retrieval_precision']:.2%}**\n"
            report += f"   - Question: {r['question']}\n"
            report += f"   - Temps: {r['metrics']['response_time_seconds']:.2f}s\n\n"
        
        # Sauvegarde
        output_path = Path(output_path)
        output_path.parent.mkdir(exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"\n📄 Rapport généré: {output_path}")


# Questions de test d'exemple
EXAMPLE_TEST_QUESTIONS = [
    {
        "question": "Quelles sont les charges permanentes à considérer dans le calcul d'une dalle?",
        "expected_sources": ["eurocode_1.pdf", "guide_calcul_dalles.pdf"],
        "expected_concepts": ["poids propre", "revêtements", "cloisons", "charges d'exploitation"]
    },
    {
        "question": "Comment dimensionner une poutre en béton armé selon l'Eurocode 2?",
        "expected_sources": ["eurocode_2.pdf", "bael.pdf"],
        "expected_concepts": ["moment fléchissant", "section d'acier", "ELU", "ELS"]
    },
    {
        "question": "Quels sont les critères de choix d'une fondation superficielle?",
        "expected_sources": ["eurocode_7.pdf", "fondations.pdf"],
        "expected_concepts": ["capacité portante", "tassement", "profondeur hors gel"]
    }
]


# Exemple d'utilisation
if __name__ == "__main__":
    # Importez vos modules
    # from rag_system import RAGSystem, Config
    # from ollama_integration import OllamaLLM, EnhancedRAGSystem
    
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║  📊 SYSTÈME D'ÉVALUATION RAG GÉNIE CIVIL                    ║
    ╠══════════════════════════════════════════════════════════════╣
    ║                                                              ║
    ║  Ce module évalue:                                          ║
    ║  • Précision du retrieval (>95% objectif)                   ║
    ║  • Recall et F1-Score                                       ║
    ║  • Temps de réponse (<10s objectif)                         ║
    ║  • Couverture des concepts attendus                         ║
    ║                                                              ║
    ║  Utilisation:                                               ║
    ║  1. Préparez test_questions.json                            ║
    ║  2. Initialisez votre système RAG                           ║
    ║  3. Lancez l'évaluation                                     ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Exemple de structure pour test_questions.json
    example_structure = {
        "test_questions": EXAMPLE_TEST_QUESTIONS
    }
    
    print("\n📝 Structure attendue pour test_questions.json:")
    print(json.dumps(example_structure, indent=2, ensure_ascii=False))
    
    # Pour exécuter l'évaluation:
    # evaluator = RAGEvaluator(enhanced_rag_system)
    # test_questions = evaluator.load_test_questions("evaluation/test_questions.json")
    # summary = evaluator.evaluate_all(test_questions)
    # evaluator.generate_report(summary)
