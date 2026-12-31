# Detecção de Anomalias em Transações com Cartão de Crédito

## 1. Problema e Desbalanceamento
Em bases de fraude em cartão de crédito, as transações fraudulentas representam uma fração mínima do total. Por isso, a acurácia global engana (um modelo que chuta "legítima" em tudo acerta quase sempre). Aqui o foco recai sobre **recall**, **precisão** e **F1 da classe de fraude**, equilibrando fraudes perdidas (falsos negativos) e bloqueios indevidos (falsos positivos).

## 2. Preparação dos Dados
- Base `creditcard.csv` acessada via URL (sem subir o arquivo de 143 MB ao repositório, protegido por `.gitignore`).
- Transformações aplicadas no pipeline: `np.log1p`, `StandardScaler` e divisão estratificada entre treino e teste.

## 3. Comparação entre Modelos
Avaliação comparativa entre Regressão Logística, Random Forest (`class_weight="balanced"`) e XGBoost:

| Modelo | Precisão (Fraude) | Recall (Fraude) | F1 (Fraude) |
| :--- | :---: | :---: | :---: |
| Regressão Logística | [preencher] | [preencher] | [preencher] |
| Random Forest (balanced) | [preencher] | [preencher] | [preencher] |
| XGBoost | [preencher] | [preencher] | [preencher] |

Evidências geradas em `project.py`:
- `Figura_1.png` — [descrever]
- `Figura_2.png` — [descrever]
- `Figura_3.png` — [descrever]
- `Figura_4.png` — [descrever]

## 4. Limiar de Decisão e SHAP
- Limiar de decisão escolhido: `[preencher]` (justificar o trade-off entre recall e precisão).
- Principais achados do SHAP: [quais variáveis/features mais puxaram o risco de fraude].

## 5. Ajustes em Relação à Aula
- Estruturação do fluxo em script Python (`project.py`) com exportação direta das figuras (`Figura_1.png` a `Figura_4.png`) e `.gitignore` configurado para evitar arquivos pesados e temporários.
