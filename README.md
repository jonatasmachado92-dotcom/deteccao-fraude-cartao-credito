# deteccao-fraude-cartao-credito
Detecção de fraude em transações reais de cartão de crédito com Python, scikit-learn, XGBoost e explicabilidade com SHAP.

# Detecção de Fraude em Cartão de Crédito

Projeto de Machine Learning desenvolvido para detectar fraudes em transações reais de cartão de crédito, lidando com **desbalanceamento extremo de classes** e priorizando métricas alinhadas ao negócio e explicabilidade do modelo.

---

## 1. O Problema e Por que o Desbalanceamento Muda a Avaliação

A base de dados contém **284.807 transações**, das quais apenas **492 (0,17%)** são fraudes. Em cenários assim, a **acurácia engana**: um modelo que classifique todas as transações como normais atinge **99,83% de acurácia**, mas deixa passar 100% das fraudes.

Por isso, a avaliação foi direcionada para a classe minoritária (fraude):
- **Recall:** mede quantas fraudes reais o modelo conseguiu identificar (foco em reduzir prejuízo financeiro).
- **Precisão (Precision):** mede quantos dos alertas disparados eram realmente fraude (evita bloquear cartões de clientes legítimos).
- **F1-Score e Curva Precision-Recall (PR-AUC):** equilibram Recall e Precisão, sendo a PR-AUC mais informativa que a curva ROC em bases desbalanceadas.

---

## 2. Preparação dos Dados

- **Coleta direta:** a base é lida diretamente do link público oficial (`creditcard.csv`) via `pandas.read_csv`, sem subir o arquivo no repositório.
- **Transformação de valor:** aplicação de `np.log1p` na variável `Amount` (`Amount_log`) para reduzir a assimetria de valores extremos.
- **Separação estratificada:** divisão em 80% treino e 20% teste com `stratify=y`, preservando a proporção exata de 0,17% de fraudes em ambos os conjuntos.
- **Prevenção de vazamento (*data leakage*):** a padronização com `StandardScaler` foi encapsulada dentro de `Pipeline`, ajustando-se apenas aos dados de treino.

---

## 3. Comparação entre Modelos

Foram treinados e comparados três modelos usando `Pipeline` com `StandardScaler`:
1. **Regressão Logística** (baseline).
2. **Random Forest** com `class_weight='balanced'` para penalizar mais os erros na classe de fraude.
3. **XGBoost** com `scale_pos_weight` calibrado pela razão entre transações normais e fraudes.

Os relatórios completos (`classification_report`), tabela comparativa de **Recall, Precisão, F1 e PR-AUC**, além das curvas **ROC** e **Precision-Recall**, estão salvos com todas as saídas executadas no notebook [`deteccao_fraude_cartao.ipynb`](deteccao_fraude_cartao.ipynb).

---

## 4. Limiar de Decisão e Explicabilidade com SHAP

- **Ajuste de limiar:** a redução do limiar padrão de `0.5` para `0.3` no XGBoost aumentou o **Recall** da classe de fraude, capturando mais transações suspeitas em troca de um aumento controlado de falsos alarmes.
- **Otimização com GridSearchCV:** busca de hiperparâmetros no `Pipeline` do Random Forest otimizando diretamente `scoring='recall'`.
- **Explicabilidade (SHAP):** a análise global (`summary_plot`) e individual (`waterfall`) destacou os componentes PCA mais determinantes (como `V14`, `V17`, `V12` e `V10`) e mostrou exatamente quais variáveis empurraram uma transação específica para a classificação de fraude.

---

## 5. O que foi Alterado em Relação à Aula

Além do fluxo proposto pela Expert, foram adicionadas as seguintes melhorias:
- **Encapsulamento completo em `Pipeline`** desde a comparação inicial dos três modelos, garantindo zero vazamento de dados na padronização.
- **Experimento comparativo de balanceamento:** teste prático comparando **Undersampling (`RandomUnderSampler`)** e **Oversampling (`SMOTE`)** com `imblearn.pipeline`, medindo o impacto direto no Recall, Precisão e F1 da classe de fraude.
- **Tabela consolidada de métricas e matriz de confusão por limiar**, facilitando a leitura executiva de fraudes barradas (TP), fraudes perdidas (FN) e falsos alarmes (FP).

---

## Como Executar

1. Abra o arquivo [`deteccao_fraude_cartao.ipynb`](deteccao_fraude_cartao.ipynb) no **Google Colab**.
2. Execute todas as células (**Ambiente de execução > Executar tudo**).
