"""
LABORATÓRIO 09: Arquitetura RAG Avançada (HNSW, HyDE e Cross-Encoders)
Implementação de um pipeline RAG de nível de produção

Partes deste laboratório foram geradas/complementadas com IA, revisadas e validadas por André Belarmino Rodrigues da Rocha.
"""

import numpy as np
import os
from typing import List, Tuple
from dotenv import load_dotenv

# Importações de embedding e busca
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss

# Importação OpenAI para HyDE
from openai import OpenAI

# Carrega variáveis de ambiente
load_dotenv()

# DATASET E EMBEDDINGS 

class MedicalDataset:
    """Conjunto de dados simulado com fragmentos de manuais técnicos médicos"""
    
    @staticmethod
    def get_documents():
        """Retorna 20 fragmentos técnicos de manuais médicos"""
        return [
            "Cefaleia pulsátil caracterizada por dor unilateral, frequentemente acompanhada de fotofobia e fonofobia. Recomenda-se repouso em ambiente escuro e hidratação adequada.",
            "Enxaqueca com aura: fenômeno visual precedendo a cefaleia em 15-30 minutos. Paciente pode relatar escotomas, visão turva ou linhas em zigue-zague.",
            "Sinusite aguda: inflamação dos seios paranasais com congestão nasal, rinorreia e febre. Tratamento inclui descongestionantes e antitérmicos.",
            "Fotofobia: sensibilidade anormal à luz causada por inflamação ocular ou doenças neurológicas. Comum em meningite e enxaqueca.",
            "Meningite bacteriana: inflamação das meninges com febre alta, rigidez de nuca e cefaleia intensa. Emergência médica requerendo antibióticos imediatos.",
            "Inflamação das vias aéreas superiores com faringite, laringite e tosse seca. Pode progredir para bronquite se não tratada.",
            "Neuropatia periférica: lesão de nervos periféricos causando dormência, formigamento e fraqueza nas extremidades.",
            "Hipotensão ortostática: queda brusca da pressão arterial ao ficar de pé, causando tontura e desmaio. Aumenta risco de quedas em idosos.",
            "Arritmia cardíaca: batimento cardíaco irregular diagnosticado por ECG. Pode ser assintomática ou causar palpitações e sincope.",
            "Hepatite viral: inflamação do fígado com icterícia, fadiga e dor abdominal superior. Transmissão por via fecal-oral ou hematogênica.",
            "Gastroenterite aguda: inflamação do trato gastrointestinal com diarreia, vômitos e cólicas abdominais. Comumente viral, autolimitada.",
            "Insuficiência renal crônica: deterioração progressiva da função renal com proteinúria, hipertensão e anemia. Estadiamento de 1-5 conforme TFG.",
            "Diabetes mellitus tipo 2: resistência à insulina com hiperglicemia crônica. Complicações incluem nefropatia, retinopatia e neuropatia.",
            "Hipertensão arterial sistêmica: pressão sistólica ≥140 mmHg. Requer abordagem escalonada com inibidores de ACE ou betabloqueadores.",
            "Aterosclerose: acúmulo de placa nos vasos sanguíneos reduzindo fluxo. Risco aumentado com tabagismo, dislipidemia e sedentarismo.",
            "Síndrome de apneia obstrutiva do sono: colapso repetido das vias aéreas durante sono com microdespertares. Causa sonolência diurna e hipoxemia.",
            "Artrite reumatoide: doença autoimune com inflamação simétrica de articulações. Marcadores: fator reumatoide positivo e anti-CCP elevado.",
            "Osteoporose: redução de densidade mineral óssea aumentando risco de fraturas. Screening recomendado em mulheres >50 anos com fatores de risco.",
            "Depressão maior: transtorno do humor com anedonia, insônia e ideação suicida persistindo >2 semanas. Terapia cognitiva e ISRS são first-line.",
            "Transtorno de ansiedade generalizada: preocupação excessiva persistente com sintomas somáticos incluindo tremor e palpitações.",
        ]


# ==================== PASSO 2: INICIALIZAR EMBEDDER E ÍNDICE HNSW ====================

class RAGPipeline:
    """Pipeline completo de RAG com HNSW, HyDE e Cross-Encoder"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Inicializa o pipeline RAG.
        
        Args:
            model_name: Nome do modelo SentenceTransformer para embeddings
        """
        print("[INFO] Carregando modelo de embedding...")
        self.embedding_model = SentenceTransformer(model_name)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        # Carrega dados
        self.documents = MedicalDataset.get_documents()
        print(f"[INFO] Carregado {len(self.documents)} documentos")
        
        # Inicializa índice HNSW via FAISS
        self._build_hnsw_index()
        
        # Carrega Cross-Encoder para re-ranking
        print("[INFO] Carregando modelo Cross-Encoder...")
        self.cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
        # Cliente OpenAI para HyDE (com fallback se chave não estiver configurada)
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            try:
                self.client = OpenAI(api_key=api_key)
                self.use_hyde = True
                print("[INFO] Cliente OpenAI inicializado com sucesso")
            except Exception as e:
                print(f"[AVISO] Não foi possível inicializar OpenAI: {e}")
                self.client = None
                self.use_hyde = False
        else:
            print("[AVISO] OPENAI_API_KEY não configurada. HyDE funcionará em modo fallback.")
            self.client = None
            self.use_hyde = False
    
    def _build_hnsw_index(self):
        """
        Constrói índice HNSW (Hierarchical Navigable Small World).
        
        Hiperparâmetros HNSW:
        - M: número máximo de conexões por nó (padrão=16)
        - ef_construction: tamanho da lista de candidatos durante construção (padrão=200)
        
        Impacto em RAM:
        - Memória ≈ O(n * M * 2 * sizeof(float32)) = O(n * M * 8 bytes)
        - M=16, n=1000 → ~128KB por camada
        - Em comparação: KNN exato requer O(n * d * sizeof(float32)) = O(n * d * 4 bytes)
        """
        print("Construindo índice HNSW...")
        
        # Gera embeddings para todos os documentos
        embeddings = self.embedding_model.encode(self.documents, convert_to_numpy=True)
        embeddings = embeddings.astype('float32')
        
        # Normaliza embeddings
        faiss.normalize_L2(embeddings)
        
        # Cria índice HNSW com hiperparâmetros
        M = 16  # conexões bidirecionais por nó
        ef_construction = 200  
        
        self.index = faiss.IndexHNSWFlat(self.embedding_dim, M)
        self.index.hnsw.ef_construction = ef_construction
        self.index.hnsw.ef = 50  # ef para queries (pode ser <ef_construction)
        
        # Adiciona embeddings ao índice
        self.index.add(embeddings)
        self.embeddings = embeddings
        
        print(f"[INFO] Índice HNSW construído com {self.index.ntotal} documentos")
        print(f"[INFO] Hiperparâmetros: M={M}, ef_construction={ef_construction}")
    
    # ==================== PASSO 2: HYDE - QUERY TRANSFORMATION ====================
    
    def hyde_transform(self, query: str) -> str:
        """
        HyDE: Hypothetical Document Embeddings
        Transforma query coloquial em documento hipotético técnico.
        
        Args:
            query: pergunta coloquial do usuário (ex: "dor de cabeça latejante")
        
        Returns:
            Documento hipotético gerado pelo LLM
        """
        print(f"\n[PASSO 2 - HyDE] Query original: '{query}'")
        
        prompt = f"""Você é um especialista médico. O paciente fez a seguinte pergunta coloquial:
        
"{query}"

Gere um documento técnico BREVE (2-3 linhas) que um manual médico profissional teria sobre este assunto.
Use terminologia médica precisa. Exemplo: "dor de cabeça latejante" → "Cefaleia pulsátil com padrão...".

Responda APENAS com o documento técnico, sem explicações adicionais."""
        
        # Se OpenAI não estiver configurado, usa fallback
        if not self.use_hyde or not self.client:
            print("[HyDE] ⚠️ Modo FALLBACK (OpenAI não configurado): mantendo query original")
            return query
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=150
            )
            hyde_doc = response.choices[0].message.content.strip()
            print(f"[HyDE] ✅ Documento hipotético gerado: '{hyde_doc}'")
            return hyde_doc
        except Exception as e:
            print(f"[ERRO] Falha ao chamar OpenAI: {e}")
            print(f"[HyDE] ⚠️ Usando fallback: mantendo query original")
            return query
    
    # ==================== PASSO 3: BUSCA RÁPIDA COM BI-ENCODER ====================
    
    def retrieve_top_k(self, query: str, k: int = 10) -> Tuple[List[str], List[float]]:
        """
        Busca rápida usando Similaridade de Cosseno no índice HNSW.
        
        Args:
            query: query (coloquial ou HyDE-transformada)
            k: número de documentos a recuperar
        
        Returns:
            Tupla (documentos_top_k, scores)
        """
        print(f"\n[PASSO 3 - Bi-Encoder] Buscando Top-{k} documentos...")
        
        # Gera embedding da query
        query_embedding = self.embedding_model.encode(query, convert_to_numpy=True).astype('float32')
        faiss.normalize_L2(query_embedding.reshape(1, -1))
        
        # Busca no HNSW
        distances, indices = self.index.search(query_embedding.reshape(1, -1), k)
        
        # Converte distâncias para similaridade (FAISS retorna distância, não similaridade)
        scores = 1 / (1 + distances[0])  # Conversão aproximada
        
        retrieved_docs = [self.documents[i] for i in indices[0]]
        
        print(f"[Bi-Encoder] Recuperados {len(retrieved_docs)} documentos:")
        for i, (doc, score) in enumerate(zip(retrieved_docs, scores), 1):
            print(f"  {i}. [Score: {score:.4f}] {doc[:80]}...")
        
        return retrieved_docs, scores
    
    # ==================== PASSO 4: RE-RANKING COM CROSS-ENCODER ====================
    
    def rerank_documents(self, query: str, documents: List[str], top_n: int = 3) -> List[Tuple[str, float]]:
        """
        Re-ranking fino usando Cross-Encoder.
        Passa pares [CLS] Query [SEP] Documento através de modelo de atenção profunda.
        
        Args:
            query: query original
            documents: documentos recuperados
            top_n: número de documentos finais a retornar
        
        Returns:
            Lista de (documento, score) ordenada por relevância
        """
        print(f"\n[PASSO 4 - Cross-Encoder] Re-ranking dos {len(documents)} documentos...")
        
        # Prepara pares [CLS] Query [SEP] Doc para Cross-Encoder
        pairs = [[query, doc] for doc in documents]
        
        # Obtém scores de relevância
        scores = self.cross_encoder.predict(pairs)
        
        # Ordena por score decrescente
        ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        
        # Retorna Top-N
        final_results = ranked[:top_n]
        
        print(f"[Cross-Encoder] Top-{top_n} documentos finais:")
        for i, (doc, score) in enumerate(final_results, 1):
            print(f"\n  {i}. [Relevância: {score:.4f}]")
            print(f"     {doc}")
        
        return final_results
    
    # ==================== PIPELINE COMPLETO ====================
    
    def full_pipeline(self, user_query: str) -> List[Tuple[str, float]]:
        """
        Executa o pipeline completo RAG.
        
        Fluxo:
        1. Transforma query coloquial em documento técnico (HyDE)
        2. Busca rápida no HNSW (Top-10)
        3. Re-ranking com Cross-Encoder (Top-3 final)
        
        Args:
            user_query: pergunta coloquial do usuário
        
        Returns:
            Top-3 documentos mais relevantes com scores
        """
        print("\n" + "="*70)
        print("INICIANDO PIPELINE RAG AVANÇADO")
        print("="*70)
        
        # Passo 2: HyDE
        hyde_doc = self.hyde_transform(user_query)
        
        # Passo 3: Bi-Encoder (busca rápida)
        retrieved_docs, _ = self.retrieve_top_k(hyde_doc, k=10)
        
        # Passo 4: Cross-Encoder (re-ranking fino)
        final_results = self.rerank_documents(user_query, retrieved_docs, top_n=3)
        
        print("\n" + "="*70)
        print("PIPELINE CONCLUÍDO")
        print("="*70)
        
        return final_results


# ==================== MAIN ====================

if __name__ == "__main__":
    import sys
    
    # Inicializa pipeline
    pipeline = RAGPipeline()
    
    # Query de exemplo (coloquial)
    test_queries = [
        "dor de cabeça latejante e luz incomodando",
        "tosse seca e garganta inflamada",
        "dificuldade para respirar durante o sono"
    ]
    
    # Executa pipeline para cada query
    for query in test_queries:
        results = pipeline.full_pipeline(query)
        print()
