"""
Interface Gradio pour le Système RAG Génie Civil
Interface utilisateur moderne et intuitive
License: MIT
"""

import gradio as gr
from datetime import datetime
import json

class RAGInterface:
    """Interface Gradio pour le système RAG"""
    
    def __init__(self, enhanced_rag_system):
        """
        Args:
            enhanced_rag_system: Instance de EnhancedRAGSystem
        """
        self.rag = enhanced_rag_system
        self.query_history = []
    
    def format_answer(self, result: dict) -> tuple:
        """Formate la réponse pour l'affichage"""
        answer_html = f"""
        <div style="background: #f8f9fa; padding: 20px; border-radius: 10px; margin: 10px 0;">
            <h3 style="color: #2c3e50; margin-top: 0;">💡 Réponse</h3>
            <p style="line-height: 1.6; color: #34495e;">{result['answer']}</p>
        </div>
        """
        
        sources_html = f"""
        <div style="background: #e8f4f8; padding: 15px; border-radius: 10px; margin: 10px 0;">
            <h4 style="color: #2980b9; margin-top: 0;">📚 Sources consultées ({result['num_sources']})</h4>
            <ul style="margin: 10px 0;">
                {"".join([f"<li>{source}</li>" for source in result['sources']])}
            </ul>
        </div>
        """
        
        # Détails des documents récupérés
        docs_html = """
        <div style="background: #fff3cd; padding: 15px; border-radius: 10px; margin: 10px 0;">
            <h4 style="color: #856404; margin-top: 0;">🔍 Extraits pertinents</h4>
        """
        
        for i, doc in enumerate(result['retrieved_documents'][:3], 1):
            docs_html += f"""
            <div style="background: white; padding: 10px; margin: 10px 0; border-left: 3px solid #ffc107;">
                <strong>Document {i}: {doc['source']}</strong>
                <p style="font-size: 0.9em; color: #666; margin: 5px 0;">
                    {doc['text'][:300]}...
                </p>
            </div>
            """
        
        docs_html += "</div>"
        
        full_response = answer_html + sources_html + docs_html
        
        return full_response
    
    def process_question(self, question: str, show_sources: bool, show_extracts: bool) -> tuple:
        """Traite une question et retourne la réponse formatée"""
        if not question.strip():
            return "⚠️ Veuillez poser une question", ""
        
        try:
            # Appel au système RAG
            result = self.rag.answer_with_generation(question, verbose=False)
            
            # Sauvegarde historique
            self.query_history.append({
                "timestamp": datetime.now().isoformat(),
                "question": question,
                "answer": result['answer'],
                "sources": result['sources']
            })
            
            # Formatage de la réponse
            formatted_response = self.format_answer(result)
            
            # Statistiques
            stats = f"""
            ⏱️ Traité à {datetime.now().strftime('%H:%M:%S')}
            📊 {result['num_sources']} sources consultées
            📄 {len(result['retrieved_documents'])} extraits analysés
            """
            
            return formatted_response, stats
            
        except Exception as e:
            error_msg = f"""
            <div style="background: #f8d7da; padding: 15px; border-radius: 10px; color: #721c24;">
                <h4>❌ Erreur lors du traitement</h4>
                <p>{str(e)}</p>
            </div>
            """
            return error_msg, ""
    
    def get_example_questions(self) -> list:
        """Retourne des questions d'exemple"""
        return [
            "Quelles sont les charges permanentes à considérer dans le calcul d'une dalle?",
            "Comment dimensionner une poutre en béton armé selon l'Eurocode 2?",
            "Quels sont les critères de choix d'une fondation superficielle?",
            "Quelle est la résistance caractéristique du béton C25/30?",
            "Comment calculer le ferraillage d'une section en flexion simple?",
            "Quelles sont les vérifications à effectuer pour les poteaux en compression?"
        ]
    
    def create_interface(self):
        """Crée l'interface Gradio"""
        
        with gr.Blocks(
            title="Assistant IA Génie Civil",
            theme=gr.themes.Soft(),
            css="""
            .gradio-container {font-family: 'Segoe UI', Arial, sans-serif;}
            .title {text-align: center; color: #2c3e50; margin: 20px 0;}
            """
        ) as interface:
            
            # En-tête
            gr.HTML("""
            <div class="title">
                <h1>🏗️ Assistant IA pour Ingénieurs en Génie Civil</h1>
                <p style="font-size: 1.1em; color: #7f8c8d;">
                    Système RAG 100% Open Source - Formation professionnelle
                </p>
            </div>
            """)
            
            with gr.Row():
                with gr.Column(scale=2):
                    # Zone de question
                    question_input = gr.Textbox(
                        label="💬 Posez votre question",
                        placeholder="Ex: Comment dimensionner une poutre en béton armé?",
                        lines=3
                    )
                    
                    with gr.Row():
                        submit_btn = gr.Button("🔍 Rechercher", variant="primary", scale=2)
                        clear_btn = gr.Button("🗑️ Effacer", scale=1)
                    
                    # Options
                    with gr.Accordion("⚙️ Options avancées", open=False):
                        show_sources = gr.Checkbox(
                            label="Afficher les sources",
                            value=True
                        )
                        show_extracts = gr.Checkbox(
                            label="Afficher les extraits",
                            value=True
                        )
                
                with gr.Column(scale=1):
                    # Statistiques
                    stats_box = gr.Textbox(
                        label="📊 Statistiques",
                        lines=5,
                        interactive=False
                    )
            
            # Zone de réponse
            answer_output = gr.HTML(label="Réponse")
            
            # Exemples de questions
            gr.Examples(
                examples=self.get_example_questions(),
                inputs=question_input,
                label="💡 Questions d'exemple"
            )
            
            # Historique
            with gr.Accordion("📜 Historique des requêtes", open=False):
                history_box = gr.JSON(label="Historique")
                refresh_history_btn = gr.Button("🔄 Actualiser l'historique")
            
            # Actions des boutons
            submit_btn.click(
                fn=self.process_question,
                inputs=[question_input, show_sources, show_extracts],
                outputs=[answer_output, stats_box]
            )
            
            clear_btn.click(
                fn=lambda: ("", "", ""),
                outputs=[question_input, answer_output, stats_box]
            )
            
            refresh_history_btn.click(
                fn=lambda: self.query_history,
                outputs=history_box
            )
            
            # Informations système
            gr.HTML("""
            <div style="text-align: center; margin-top: 30px; padding: 20px; background: #ecf0f1; border-radius: 10px;">
                <h3>🔧 Technologies Open Source</h3>
                <p>
                    <strong>Embeddings:</strong> sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2<br>
                    <strong>Base Vectorielle:</strong> ChromaDB<br>
                    <strong>LLM:</strong> Mistral-7B via Ollama<br>
                    <strong>Interface:</strong> Gradio<br>
                    <strong>License:</strong> MIT / Apache 2.0
                </p>
            </div>
            """)
        
        return interface


# Exemple d'utilisation
if __name__ == "__main__":
    # Importez vos modules
    # from rag_system import RAGSystem, Config
    # from ollama_integration import OllamaLLM, EnhancedRAGSystem
    
    # Initialisation (remplacez par vos instances réelles)
    # config = Config()
    # rag_system = RAGSystem(config)
    # llm = OllamaLLM(model="mistral")
    # enhanced_rag = EnhancedRAGSystem(rag_system, llm)
    
    # Création interface
    # interface_manager = RAGInterface(enhanced_rag)
    # interface = interface_manager.create_interface()
    
    # Lancement
    # interface.launch(
    #     server_name="0.0.0.0",  # Accessible depuis le réseau
    #     server_port=7860,
    #     share=False,  # Mettre True pour URL publique
    #     debug=True
    # )
    
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║  🏗️  SYSTÈME RAG GÉNIE CIVIL - INTERFACE GRADIO             ║
    ╠══════════════════════════════════════════════════════════════╣
    ║                                                              ║
    ║  Pour lancer l'interface:                                   ║
    ║  1. Assurez-vous que tous les modules sont importés         ║
    ║  2. Initialisez le système RAG avec vos PDFs                ║
    ║  3. Lancez Ollama avec: ollama run mistral                  ║
    ║  4. Exécutez ce script                                      ║
    ║                                                              ║
    ║  L'interface sera accessible sur:                           ║
    ║  http://localhost:7860                                      ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
