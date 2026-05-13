# LABORATÓRIO 09: Arquitetura RAG Avançada (HNSW, HyDE e Cross-Encoders)

## Declaração de Uso de IA

**Partes deste laboratório foram geradas/complementadas com IA, revisadas e validadas por André Belarmino Rodrigues da Rocha.**

## Objetivo

Implementar um pipeline de Retrieval-Augmented Generation (RAG) de nível de produção que:
1. Transforma queries coloquiais em documentos técnicos hipotéticos (HyDE)
2. Busca rapidamente em índice HNSW (Hierarchical Navigable Small World)
3. Re-ranking fino com Cross-Encoder para máxima precisão

## Estrutura do Projeto

```
Lab_P2_09/
├── requirements.txt          # Dependências Python
├── rag_pipeline.py           # Código principal do pipeline
├── .env                      # Variáveis de ambiente (OPENAI_API_KEY)
└── README.md                 # Este arquivo
```

## Como Executar

### 1. Instalar Dependências

```bash
pip install -r requirements.txt
```

### 2. Configurar Chave OpenAI

Crie um arquivo `.env` na raiz do projeto:

```
OPENAI_API_KEY=sua_chave_aqui
```

### 3. Executar o Pipeline

```bash
python rag_pipeline.py
```

## Análise Técnica: HNSW vs KNN Exato

### O Problema: Escalabilidade em Busca Vetorial

Quando trabalhamos com bases de dados vetoriais grandes (milhões de documentos), a busca **K-Nearest Neighbors (KNN) exata** torna-se prohibitivamente cara:

**KNN Exato:**
- Complexidade: $O(n \cdot d)$ por query
- Memória: $O(n \cdot d \cdot 4 \text{ bytes})$
- Exemplo: 1 milhão de vetores × 768 dimensões = 2.9 GB apenas para armazenar embeddings
- A cada query, computa distância com TODOS os $n$ vetores

### A Solução: HNSW (Hierarchical Navigable Small World)

**HNSW** é um algoritmo de aproximação que organiza vetores em um grafo hierárquico:

```
Estrutura hierárquica:
Layer 2:    o---o
           /     \
Layer 1:  o---o---o---o
         /   / \ / \   \
Layer 0: o-o-o-o-o-o-o-o  (todos os nós)
```

#### Hiperparâmetros Críticos

| Parâmetro | Significado | Impacto em RAM | Recomendação |
|-----------|-------------|----------------|--------------|
| **M** | Máximo de conexões bidirecionais por nó | RAM ∝ M | 16-32 (default: 16) |
| **ef_construction** | Tamanho da lista de candidatos durante construção | Maior = melhor qualidade, mais lento | 200-400 |
| **ef** (query) | Tamanho da lista de candidatos durante query | Maior = mais preciso, mais lento | 50-100 |

#### Cálculo de Consumo de RAM

**HNSW com M=16:**
$$\text{RAM} \approx n \times M \times 2 \times \text{sizeof(float32)} = n \times 16 \times 8 \text{ bytes}$$

**Para 1 milhão de vetores com M=16:**
$$1{,}000{,}000 \times 128 \text{ bytes} = 128 \text{ MB (conexões apenas)}$$

**Comparação com KNN exato (768 dimensões):**
$$1{,}000{,}000 \times 768 \times 4 \text{ bytes} = 2{,}9 \text{ GB}$$

**REDUÇÃO: 128 MB vs 2.9 GB = ~22.6× menos RAM!**

#### Complexidade Assintótica

| Operação | KNN Exato | HNSW |
|----------|-----------|------|
| Construção | $O(n \log n)$ | $O(n \log n)$ (amortizado) |
| Query | $O(n \cdot d)$ | $O(\log n \cdot M \cdot ef)$ |
| Espaço | $O(n \cdot d)$ | $O(n \cdot M)$ |

**Para 1M vetores e busca de Top-10:**
- KNN: ~768 milhões de operações de multiplicação
- HNSW (M=16, ef=50): ~800K operações (~960× mais rápido!)

#### Tradeoff: Accuracy vs Speed

```
Accuracy
   ↑
100%│                    KNN Exato
   │                   /
95% │                /
   │              /
90% │            /  HNSW (ef=50, M=16)
   │          /
85% │        /
   │      /
80% │    /
   └────────────────────────────────────→ Latência (ms)
     0.1      1        10       100     1000
```

HNSW sacrifica ~0.5-2% de accuracy para ganhar ~50-100× em velocidade.

### Por que HyDE + HNSW?

**HyDE (Hypothetical Document Embeddings)** resolve um problema crítico:

**Cenário 1: Sem HyDE**
- Query: "dor de cabeça latejante" (linguagem coloquial)
- Embedding vive em espaço semântico diferente
- Busca no HNSW falha porque não encontra "cefaleia pulsátil"

**Cenário 2: Com HyDE**
```
Query: "dor de cabeça latejante"
         ↓ [LLM hallucina documento técnico]
       "Cefaleia pulsátil unilateral com fotofobia e fonofobia..."
         ↓ [Embedding técnico está no espaço certo]
       HNSW encontra documentos MUITO mais relevantes!
```

### Por que Cross-Encoder no Final?

1. **Bi-Encoder (HNSW)**: Rápido, mas menos preciso ($\text{Recall} \approx 95\%$)
2. **Cross-Encoder**: Lento, mas muito preciso ($\text{Precision} \approx 98\%$)

**Pipeline RAG:**
```
1. Bi-Encoder: 1M documentos → Top-10 (tempo: 1-5ms)
2. Cross-Encoder: 10 documentos → Top-3 (tempo: 20-50ms)
Total: ~50ms para resultado de altíssima qualidade
```

Se usássemos Cross-Encoder em 1M documentos: **20 segundos** ❌
Fazemos em **50ms** ✅

---

## Resultados Esperados

Ao executar `python rag_pipeline.py`, você verá:

1. **Índice HNSW construído** com 20 documentos
2. **3 queries de teste** processadas através do pipeline:
   - "dor de cabeça latejante e luz incomodando"
   - "tosse seca e garganta inflamada"
   - "dificuldade para respirar durante o sono"
3. **Para cada query:**
   - Documento hipotético gerado por LLM (HyDE)
   - Top-10 documentos recuperados por HNSW
   - Top-3 final após re-ranking com Cross-Encoder

## Referências Bibliográficas

1. **HNSW**: Malkov, Y., & Yashunin, D. A. (2018). "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs"
2. **HyDE**: Gao, L., et al. (2022). "Precise Zero-shot Dense Retrieval without Relevance Labels"
3. **Cross-Encoders**: Sentence-Transformers Docs: https://www.sbert.net/docs/pretrained_cross-encoders/mmarco.html

---

**Data de Conclusão:** [Data de entrega]  
**Versão:** 1.0
