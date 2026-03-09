# Transformer Encoder From Scratch

Este repositório contém a implementacao de um bloco **Encoder** da arquitetura Transformer

## Funcionalidades Implementadas

### 1. Preparacao de Dados

- Criacao de vocabulario a partir da frase de entrada.
- Conversao de palavras para IDs inteiros.
- Inicializacao de tabela de embeddings com `d_model = 64`.
- Criacao do tensor de entrada no formato `(batch_size, sequence_length, d_model)`.

### 2. Motor Matematico

- **Self-Attention** (Scaled Dot-Product) com matrizes `WQ`, `WK` e `WV`.
- **Softmax** customizado para normalizacao dos scores de atencao.
- **LayerNorm** no ultimo eixo (features).
- **Feed-Forward Network (FFN)** com ativacao ReLU.

### 3. Encoder em Pilha

- Aplicacao de `N = 6` camadas de encoder.
- Fluxo por camada:

`Self-Attention -> Add & Norm -> FFN -> Add & Norm`

## Como Executar

1. Instale as dependencias:

```bash
pip install numpy pandas
```

2. Execute o script principal:

```bash
python transformer_encoder.py
```

3. Digite uma frase no terminal para observar:

- vocabulario gerado;
- frase convertida em IDs;
- shape final do tensor processado pelo encoder.

Saida esperada para o formato final: `(1, tokens, 64)`.

## Estrutura do Repositorio

- `transformer_encoder.py`: implementacao completa do encoder.
- `README.md`: documentacao do projeto.

## Creditos e Integridade

- Instituicao: ICEV - Instituto de Ensino Superior
- Disciplina: Topicos em Inteligencia Artificial - 2026.1
- Professor: Prof. Dimmy Magalhaes

Uso de IA generativa foi limitado a apoio de sintaxe e organizacao da documentacao, respeitando os criterios de integridade academica da disciplina.

v1.0