# 🎯 Guide d'Optimisation - Atteindre 95%+ de Précision

## Stratégies Prouvées pour Maximiser la Performance

---

## 1. 📚 Qualité des Données (Impact: ⭐⭐⭐⭐⭐)

### A. Sélection des Documents

**✅ Documents de Haute Qualité**
- Normes officielles (Eurocodes, DTU, BAEL)
- Publications universitaires reconnues
- Guides techniques professionnels
- Documentation gouvernementale

**❌ À Éviter**
- Forums non vérifiés
- Blogs personnels sans références
- Documents mal numérisés (OCR défaillant)
- Contenus contradictoires

### B. Nettoyage des Données

```python
def advanced_cleaning(text: str) -> str:
    """Nettoyage avancé du texte"""
    
    # 1. Supprimer headers/footers récurrents
    text = re.sub(r'Page \d+ sur \d+', '', text)
    
    # 2. Normaliser les espaces
    text = re.sub(r'\s+', ' ', text)
    
    # 3. Corriger encodage
    text = text.encode('utf-8', errors='ignore').decode('utf-8')
    
    # 4. Supprimer références bibliographiques mal formatées
    text = re.sub(r'\[\d+\](?=[A-Z])', '', text)
    
    # 5. Normaliser les formules mathématiques
    text = text.replace('≤', '<=').replace('≥', '>=')
    
    return text.strip()
```

### C. Métadonnées Enrichies

```python
# Ajoutez des métadonnées riches pour chaque chunk
metadata = {
    "source": pdf_name,
    "chapter": extract_chapter(text),
    "section": extract_section(text),
    "document_type": "eurocode",  # eurocode, dtu, guide, cours
    "topic": "beton_arme",  # classification thématique
    "page_number": page_num,
    "language": "fr",
    "technical_level": "advanced"  # basic, intermediate, advanced
}
```

---

## 2. 🔪 Stratégie de Chunking Optimale (Impact: ⭐⭐⭐⭐)

### A. Chunking Sémantique vs Fixe

**❌ Chunking Fixe (naïf)**
```python
# Coupe au milieu des phrases
chunks = [text[i:i+500] for i in range(0, len(text), 500)]
```

**✅ Chunking Sémantique (optimal)**
```python
def semantic_chunking(text: str, target_size: int = 500) -> List[str]:
    """Découpe en respectant la structure du document"""
    
    # 1. Découper par sections/paragraphes
    sections = split_by_sections(text)
    
    chunks = []
    current_chunk = ""
    
    for section in sections:
        # Si ajouter la section dépasse target_size
        if len(current_chunk) + len(section) > target_size:
            # Sauvegarder le chunk actuel
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = section
        else:
            # Ajouter à chunk actuel
            current_chunk += "\n" + section
    
    # Dernier chunk
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks
```

### B. Overlap Intelligent

```python
def chunking_with_overlap(text: str, chunk_size: int = 500, 
                         overlap: int = 100) -> List[Dict]:
    """Chunking avec contexte partagé"""
    
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = []
    current_size = 0
    
    for sentence in sentences:
        sentence_size = len(sentence.split())
        
        if current_size + sentence_size > chunk_size:
            # Créer le chunk
            chunk_text = " ".join(current_chunk)
            chunks.append({
                "text": chunk_text,
                "size": current_size
            })
            
            # Garder les dernières phrases pour overlap
            overlap_sentences = []
            overlap_size = 0
            for s in reversed(current_chunk):
                overlap_size += len(s.split())
                if overlap_size > overlap:
                    break
                overlap_sentences.insert(0, s)
            
            current_chunk = overlap_sentences + [sentence]
            current_size = sum(len(s.split()) for s in current_chunk)
        else:
            current_chunk.append(sentence)
            current_size += sentence_size
    
    return chunks
```

### C. Tailles Optimales par Type

| Type de Document | Chunk Size | Overlap | Raison |
|------------------|------------|---------|--------|
| Normes (Eurocodes) | 400-500 | 100 | Sections denses |
| Guides pratiques | 600-800 | 150 | Explications longues |
| Formules/Calculs | 300-400 | 50 | Contexte précis |
| Tableaux | 200-300 | 30 | Données structurées |

---

## 3. 🧮 Embeddings Optimisés (Impact: ⭐⭐⭐⭐)

### A. Modèle Multilingue Français

**Top 3 Modèles Recommandés**

1. **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`**
   - ✅ Excellent en français
   - ✅ Léger (470 MB)
   - ✅ Rapide sur CPU
   - Dimensions: 384

2. **`intfloat/multilingual-e5-base`**
   - ✅ Performance supérieure
   - ⚠️ Plus lourd (1.1 GB)
   - Dimensions: 768

3. **`dangvantuan/sentence-camembert-large`**
   - ✅ Spécialisé français
   - ⚠️ Lourd (1.4 GB)
   - Dimensions: 1024

### B. Fine-tuning (Bonus Performance)

```python
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

# Créer des paires question-passage pertinent
train_examples = [
    InputExample(texts=[
        "Comment dimensionner une poutre?",
        "Le dimensionnement d'une poutre en béton armé..."
    ]),
    # ... plus d'exemples
]

# Fine-tuner
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
train_loss = losses.MultipleNegativesRankingLoss(model)

model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=3,
    warmup_steps=100
)

model.save("./models/fine_tuned_embeddings")
```

---

## 4. 🔍 Amélioration du Retrieval (Impact: ⭐⭐⭐⭐⭐)

### A. Hybrid Search (BM25 + Vector)

```python
from rank_bm25 import BM25Okapi

class HybridRetriever:
    """Combine recherche lexicale (BM25) et vectorielle"""
    
    def __init__(self, vector_store, documents):
        self.vector_store = vector_store
        
        # Indexer pour BM25
        tokenized_docs = [doc.split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)
        self.documents = documents
    
    def retrieve(self, query: str, top_k: int = 5, 
                alpha: float = 0.5) -> List[Dict]:
        """
        alpha: poids vector (0.5 = 50% vector, 50% BM25)
        """
        # Recherche vectorielle
        vector_results = self.vector_store.query(query, n_results=top_k*2)
        
        # Recherche BM25
        bm25_scores = self.bm25.get_scores(query.split())
        
        # Normaliser les scores
        vector_scores = {doc['id']: 1 - doc['distance'] 
                        for doc in vector_results}
        bm25_scores_norm = bm25_scores / (bm25_scores.max() + 1e-6)
        
        # Combiner (weighted average)
        combined_scores = {}
        for doc_id in vector_scores:
            idx = int(doc_id.split('_')[-1])
            combined_scores[doc_id] = (
                alpha * vector_scores[doc_id] + 
                (1-alpha) * bm25_scores_norm[idx]
            )
        
        # Trier et retourner top-k
        sorted_docs = sorted(combined_scores.items(), 
                           key=lambda x: x[1], reverse=True)
        
        return sorted_docs[:top_k]
```

**Gain attendu**: +5-10% de précision

### B. Re-ranking avec Cross-Encoder

```python
from sentence_transformers import CrossEncoder

class ReRanker:
    """Re-classe les résultats avec un modèle de scoring précis"""
    
    def __init__(self):
        # Modèle cross-encoder (plus précis mais plus lent)
        self.model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-12-v2')
    
    def rerank(self, query: str, documents: List[Dict], 
              top_k: int = 5) -> List[Dict]:
        """Re-classe les documents"""
        
        # Préparer paires (query, document)
        pairs = [[query, doc['text']] for doc in documents]
        
        # Scorer avec cross-encoder
        scores = self.model.predict(pairs)
        
        # Associer scores aux documents
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        # Trier par score
        reranked = sorted(documents, 
                         key=lambda x: x['rerank_score'], 
                         reverse=True)
        
        return reranked[:top_k]
```

**Pipeline complet**:
```
Query → Retrieval (top-20) → Re-ranking → Top-5 final
```

**Gain attendu**: +10-15% de précision

### C. Query Expansion

```python
def expand_query(query: str, llm) -> List[str]:
    """Génère des variantes de la question"""
    
    prompt = f"""Génère 3 reformulations différentes de cette question technique:
Question: {query}

Reformulations:
1."""
    
    response = llm.generate(prompt)
    variants = [query] + parse_variants(response)
    
    return variants

# Utilisation
def retrieve_with_expansion(query: str, retriever, top_k: int = 5):
    """Recherche avec expansion de requête"""
    
    variants = expand_query(query)
    all_results = []
    
    for variant in variants:
        results = retriever.retrieve(variant, top_k=top_k)
        all_results.extend(results)
    
    # Dédupliquer et garder les meilleurs
    unique_results = deduplicate_by_id(all_results)
    return unique_results[:top_k]
```

**Gain attendu**: +3-7% de précision

---

## 5. 🤖 Optimisation de la Génération (Impact: ⭐⭐⭐)

### A. Prompt Engineering

**❌ Prompt Basique**
```python
prompt = f"Contexte: {context}\nQuestion: {query}\nRéponse:"
```

**✅ Prompt Optimisé**
```python
def create_optimized_prompt(query: str, documents: List[Dict]) -> str:
    """Prompt structuré et guidé"""
    
    # Construire contexte avec sources numérotées
    context_parts = []
    for i, doc in enumerate(documents, 1):
        context_parts.append(f"[Document {i} - {doc['source']}]")
        context_parts.append(doc['text'])
        context_parts.append("")
    
    context = "\n".join(context_parts)
    
    prompt = f"""Tu es un expert en génie civil spécialisé dans les normes de construction.

INSTRUCTIONS:
1. Réponds UNIQUEMENT basé sur les documents fournis
2. Cite les sources entre crochets [Document X]
3. Si l'information n'est pas dans les documents, dis "L'information n'est pas disponible dans les documents fournis"
4. Sois précis et technique
5. Structure ta réponse clairement

DOCUMENTS DE RÉFÉRENCE:
{context}

QUESTION: {query}

RÉPONSE (avec citations):"""
    
    return prompt
```

### B. Paramètres LLM Optimaux

```python
# Pour réponses techniques précises
generation_params = {
    "temperature": 0.1,      # Peu de créativité = plus précis
    "top_p": 0.9,            # Nucleus sampling
    "top_k": 40,             # Limitation vocabulaire
    "max_tokens": 800,       # Réponses complètes
    "repeat_penalty": 1.1,   # Évite répétitions
    "stop": ["\nQUESTION:", "\n---"]  # Stop tokens
}
```

### C. Post-Processing

```python
def post_process_answer(answer: str, sources: List[str]) -> Dict:
    """Améliore la réponse générée"""
    
    # 1. Vérifier présence de citations
    has_citations = bool(re.search(r'\[Document \d+\]', answer))
    
    # 2. Ajouter sources si manquantes
    if not has_citations and sources:
        answer += f"\n\nSources: {', '.join(sources)}"
    
    # 3. Formatter les formules mathématiques
    answer = format_math_equations(answer)
    
    # 4. Structurer avec markdown
    answer = add_markdown_structure(answer)
    
    # 5. Score de confiance basé sur présence d'info
    confidence = calculate_confidence(answer)
    
    return {
        "answer": answer,
        "confidence": confidence,
        "has_citations": has_citations
    }
```

---

## 6. 📊 Monitoring et Itération (Impact: ⭐⭐⭐⭐)

### A. Logging Détaillé

```python
import logging

def log_query(query: str, result: Dict, metrics: Dict):
    """Log chaque requête pour analyse"""
    
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "num_docs_retrieved": len(result['retrieved_documents']),
        "sources": result['sources'],
        "response_time": metrics['response_time'],
        "retrieval_scores": [doc['distance'] for doc in result['retrieved_documents']]
    }
    
    # Sauvegarder dans fichier
    with open("logs/queries.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")
```

### B. A/B Testing

```python
class ABTester:
    """Test différentes configurations"""
    
    def __init__(self):
        self.configs = {
            "A": {"chunk_size": 400, "top_k": 5, "temperature": 0.1},
            "B": {"chunk_size": 500, "top_k": 7, "temperature": 0.2},
        }
        self.results = {"A": [], "B": []}
    
    def test_config(self, query: str, config_name: str):
        """Teste une configuration"""
        config = self.configs[config_name]
        
        # Appliquer config et mesurer
        result = run_rag_with_config(query, config)
        self.results[config_name].append(result['metrics'])
    
    def analyze(self):
        """Analyse quelle config est meilleure"""
        for name, results in self.results.items():
            avg_precision = np.mean([r['precision'] for r in results])
            print(f"Config {name}: Précision = {avg_precision:.2%}")
```

### C. Amélioration Continue

**Cycle d'itération**:
```
1. Mesurer performance actuelle (baseline)
   ↓
2. Identifier points faibles (questions avec faible précision)
   ↓
3. Hypothèse d'amélioration (ex: chunking différent)
   ↓
4. Implémenter changement
   ↓
5. Mesurer nouvelle performance
   ↓
6. Comparer vs baseline
   ↓
7. Garder si amélioration, sinon rollback
   ↓
8. Répéter
```

---

## 7. 🎯 Checklist pour 95%+ Précision

### Phase 1: Données (Jours 1-2)
- [ ] Collecter 500+ documents de qualité
- [ ] Nettoyer et normaliser le texte
- [ ] Ajouter métadonnées riches
- [ ] Vérifier absence de doublons

### Phase 2: Indexation (Jour 3)
- [ ] Implémenter chunking sémantique
- [ ] Optimiser taille chunks (tester 300, 400, 500)
- [ ] Configurer overlap intelligent (15-20%)
- [ ] Indexer avec embeddings multilingues

### Phase 3: Retrieval (Jours 4-5)
- [ ] Implémenter hybrid search (BM25 + Vector)
- [ ] Ajouter re-ranking
- [ ] Tester query expansion
- [ ] Optimiser top_k (tester 5, 7, 10)

### Phase 4: Génération (Jour 6)
- [ ] Optimiser prompts
- [ ] Régler paramètres LLM
- [ ] Implémenter post-processing
- [ ] Ajouter vérification citations

### Phase 5: Évaluation (Jour 7)
- [ ] Créer dataset de test (20+ questions)
- [ ] Mesurer précision baseline
- [ ] Identifier questions problématiques
- [ ] Itérer sur optimisations

### Phase 6: Fine-tuning (Jour 8-9)
- [ ] Analyser logs
- [ ] A/B test configurations
- [ ] Optimiser paramètres finaux
- [ ] Valider 95%+ précision

---

## 8. 💡 Astuces Finales

### Gains Rapides (Quick Wins)
1. **Nettoyage données**: +5-8% précision
2. **Hybrid search**: +5-10% précision
3. **Re-ranking**: +10-15% précision
4. **Prompt engineering**: +3-5% précision

### Pièges à Éviter
- ❌ Chunks trop petits (< 200 tokens) → perte de contexte
- ❌ Trop de documents récupérés (>10) → bruit
- ❌ Temperature trop haute (>0.3) → réponses hors sujet
- ❌ Pas de validation des citations → hallucinations

### Ressources Utiles
- [Sentence Transformers Docs](https://www.sbert.net/)
- [ChromaDB Best Practices](https://docs.trychroma.com/)
- [Ollama Performance Tips](https://github.com/ollama/ollama/blob/main/docs/faq.md#how-can-i-optimize-ollama-for-performance)

---

**Avec ces techniques, atteindre 95%+ de précision est tout à fait réalisable! 🚀**
