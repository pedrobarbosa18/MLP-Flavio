
# MLP — DIAGNÓSTICO DE DIABETES (Pima Indians Dataset)

# ── Instalar dependências ─────────
# !pip install scikit-learn matplotlib numpy pandas  # já vem no Colab

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc, ConfusionMatrixDisplay
)

np.random.seed(42)

# ============================================================
# 1. BASE DE DADOS — Pima Indians Diabetes (achei muito interessante)
#    Fonte: UCI Machine Learning Repository (público)
#    Variáveis:
#      - Gestações       : número de gestações
#      - Glicose         : concentração de glicose no plasma
#      - Pressão Art.    : pressão arterial diastólica (mmHg)
#      - Espessura Pele  : espessura da dobra tricipital (mm)
#      - Insulina        : nível de insulina sérica (µU/ml)
#      - IMC             : índice de massa corporal
#      - Hist. Familiar  : função de histórico familiar de diabetes
#      - Idade           : idade em anos
#    Rótulo: 0 = saudável | 1 = diabetes
# ============================================================

# Carregando direto do UCI 
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

colunas = ['Gestações','Glicose','Pressão Art.','Espessura Pele',
           'Insulina','IMC','Hist. Familiar','Idade','Diabetes']

try:
    df = pd.read_csv(url, header=None, names=colunas)
    print("✓ Base carregada da internet (UCI via GitHub).")
except Exception:
    print("⚠ Sem internet — usando dados embutidos (subconjunto).")
    raw = np.array([
    [6,148,72,35,0,33.6,0.627,50,1],[1,85,66,29,0,26.6,0.351,31,0],
    [8,183,64,0,0,23.3,0.672,32,1],[1,89,66,23,94,28.1,0.167,21,0],
    [0,137,40,35,168,43.1,2.288,33,1],[5,116,74,0,0,25.6,0.201,30,0],
    [3,78,50,32,88,31.0,0.248,26,1],[10,115,0,0,0,35.3,0.134,29,0],
    [2,197,70,45,543,30.5,0.158,53,1],[8,125,96,0,0,0.0,0.232,54,1],
    [4,110,92,0,0,37.6,0.191,30,0],[10,168,74,0,0,38.0,0.537,34,1],
    [10,139,80,0,0,27.1,1.441,57,0],[1,189,60,23,846,30.1,0.398,59,1],
    [5,166,72,19,175,25.8,0.587,51,1],[7,100,0,0,0,30.0,0.484,32,1],
    [0,180,66,39,0,42.0,1.893,25,1],[7,107,74,0,0,29.6,0.254,31,1],
    [1,103,30,38,83,43.3,0.183,33,0],[1,115,70,30,96,34.6,0.529,32,1],
    [3,126,88,41,235,39.3,0.704,27,0],[8,99,84,0,0,35.4,0.388,50,0],
    [7,196,90,0,0,39.8,0.451,41,1],[9,119,80,35,0,29.0,0.263,29,1],
    [11,143,94,33,146,36.6,0.254,51,1],[10,125,70,26,115,31.1,0.205,41,1],
    [7,147,76,0,0,39.4,0.257,43,1],[1,97,66,15,140,23.2,0.487,22,0],
    [13,145,82,19,110,22.2,0.245,57,0],[5,117,92,0,0,34.1,0.337,38,0],
    [5,109,75,26,0,36.0,0.546,60,0],[3,158,76,36,245,31.6,0.851,28,1],
    [3,88,58,11,54,24.8,0.267,22,0],[6,92,92,0,0,19.9,0.188,28,0],
    [10,122,78,31,0,27.6,0.512,45,0],[4,103,60,33,192,24.0,0.966,33,0],
    [11,138,76,0,0,33.2,0.420,35,0],[9,102,76,37,0,32.9,0.665,46,1],
    [2,90,68,42,0,38.2,0.503,27,1],[4,111,72,47,207,37.1,1.390,56,1],
    [3,180,64,25,70,34.0,0.271,26,0],[7,133,84,0,0,40.2,0.696,37,0],
    [7,106,92,18,0,22.7,0.235,48,0],[9,171,110,24,240,45.4,0.721,54,1],
    [7,159,64,0,0,27.4,0.294,40,0],[0,180,66,39,0,42.0,1.893,25,1],
    [1,146,56,0,0,29.7,0.564,29,0],[2,71,70,27,0,28.0,0.586,22,0],
    [7,103,66,32,0,39.1,0.344,31,1],[7,105,0,0,0,0.0,0.305,24,0],
    [1,103,80,11,82,19.4,0.491,22,0],[1,101,50,15,36,24.2,0.526,26,0],
    [5,88,66,21,23,24.4,0.342,30,0],[8,176,90,34,300,33.7,0.467,58,1],
    [7,150,66,42,342,34.7,0.718,42,0],[1,73,50,10,0,23.0,0.248,21,0],
    [7,187,68,39,304,37.7,0.254,41,1],[0,100,88,60,110,46.8,0.962,31,0],
    [0,146,82,0,0,40.5,1.781,44,0],[0,105,64,41,142,41.5,0.173,22,0],
    [2,84,0,0,0,0.0,0.304,21,0],[8,133,72,0,0,32.9,0.270,39,1],
    [5,44,62,0,0,25.0,0.587,36,0],[2,141,58,34,128,25.4,0.699,24,0],
    [7,114,66,0,0,32.8,0.258,42,1],[5,99,74,27,0,29.0,0.203,32,0],
    [0,109,88,30,0,32.5,0.855,38,1],[2,109,92,0,0,42.7,0.845,54,0],
    [1,95,66,13,38,19.6,0.334,25,0],[4,146,85,27,100,28.9,0.189,27,0],
    [2,100,66,20,90,32.9,0.867,28,1],[5,139,64,35,140,28.6,0.411,26,0],
    [13,126,90,0,0,43.4,0.583,42,1],[4,129,86,20,270,35.1,0.231,23,0],
    [1,79,75,30,0,32.0,0.396,22,0],[1,0,48,20,0,24.7,0.140,22,0],
    [7,62,78,0,0,32.6,0.391,41,0],[5,95,72,33,0,37.7,0.370,27,0],
    [0,131,0,0,0,43.2,0.270,26,1],[2,112,75,32,0,35.7,0.148,21,0],
    [3,128,78,0,0,21.1,0.268,55,0],[0,161,50,0,0,21.9,0.254,65,0],
    [6,154,74,32,193,29.3,0.839,39,0],[2,99,52,15,94,24.6,0.637,21,0],
    [1,109,56,21,135,25.2,0.833,23,0],[3,182,74,0,0,30.5,0.345,29,1],
    [3,115,66,39,140,38.1,0.150,28,0],[4,129,60,12,231,27.5,0.527,31,0],
    [4,114,64,0,0,28.9,0.126,24,0],[3,99,54,19,86,25.6,0.154,24,0],
    [0,161,50,0,0,21.9,0.254,65,0],[4,184,78,39,277,37.0,0.264,31,1],
    [0,165,76,43,255,47.9,0.259,26,0],[5,155,84,44,545,38.7,0.619,34,0],
    [1,111,94,0,0,32.8,0.265,45,0],[0,102,86,17,105,29.3,0.695,27,0],
    [7,100,0,0,0,30.0,0.484,32,1],[0,106,70,37,148,39.4,0.605,22,0],
    [2,90,70,17,0,27.3,0.085,22,0],[1,136,74,50,204,37.4,0.399,24,0],
    [5,121,72,23,112,26.2,0.245,30,0],[1,80,74,11,60,30.0,0.527,22,0],
    [4,134,72,0,0,23.8,0.277,60,1],[8,0,0,0,0,0.0,0.702,31,0],
    [0,74,52,10,36,27.8,0.269,22,0],[1,76,66,28,135,29.0,0.428,22,0],
    [10,0,0,0,0,34.3,0.231,45,1],[0,107,76,0,0,45.3,0.686,24,0],
    ], dtype=float)
    np.random.seed(0)
    copies = [raw] + [
        np.column_stack([
            raw[:, :8] + np.random.normal(0, 0.05, raw[:, :8].shape) * raw[:, :8],
            raw[:, 8]
        ]) for _ in range(4)
    ]
    data_full = np.vstack(copies)
    np.random.shuffle(data_full)
    df = pd.DataFrame(data_full, columns=colunas)

X = df.drop('Diabetes', axis=1).values
y = df['Diabetes'].astype(int).values
feature_names = list(df.columns[:-1])

print(f"\n{'='*55}")
print(f"  Base: {X.shape[0]} amostras | {X.shape[1]} features")
print(f"  Positivos (diabetes): {y.sum()} ({y.mean()*100:.1f}%)")
print(f"  Negativos (saudável): {(y==0).sum()} ({(y==0).mean()*100:.1f}%)")
print(f"{'='*55}")

# 2. PRÉ-PROCESSAMENTO

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y          
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)   
X_test_sc  = scaler.transform(X_test)        

print(f"\nTreino : {len(X_train)} amostras")
print(f"Teste  : {len(X_test)} amostras")

# 3. CRIAR E TREINAR A MLP

mlp = MLPClassifier(
    hidden_layer_sizes=(100, 50, 25), # 3 camadas ocultas: 100, 50 e 25 neurônios
    activation='relu',                # função de ativação ReLU
    solver='adam',                    # otimizador Adam
    max_iter=600,                     # máximo de épocas
    random_state=42,
    early_stopping=True,              # para automaticamente se não melhorar
    validation_fraction=0.15,         # 15% do treino usado como validação
    verbose=False
)

mlp.fit(X_train_sc, y_train)

print(f"\nMLP treinada em {mlp.n_iter_} épocas.")
print(f"Camadas: Entrada(8) → {mlp.hidden_layer_sizes} → Saída(1)")

# 4. AVALIAÇÃO

y_pred  = mlp.predict(X_test_sc)
y_proba = mlp.predict_proba(X_test_sc)[:, 1]

acc     = accuracy_score(y_test, y_pred)
cm      = confusion_matrix(y_test, y_pred)
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
tn, fp, fn, tp = cm.ravel()

print(f"\n{'='*55}")
print(f"  RESULTADOS")
print(f"{'='*55}")
print(f"  Acurácia       : {acc*100:.2f}%")
print(f"  AUC-ROC        : {roc_auc:.4f}")
print(f"  Sensibilidade  : {tp/(tp+fn):.4f}  (recall da classe positiva)")
print(f"  Especificidade : {tn/(tn+fp):.4f}  (recall da classe negativa)")
print(f"\n{classification_report(y_test, y_pred, target_names=['Saudável','Diabetes'])}")

# 5. VISUALIZAÇÃO COMPLETA

DARK  = '#0d1117'; CARD  = '#161b22'; BORDER = '#30363d'
BLUE  = '#58a6ff'; GREEN = '#3fb950'; RED    = '#f85149'
YELL  = '#d29922'; TEXT  = '#e6edf3'; MUTED  = '#8b949e'

fig = plt.figure(figsize=(18, 11))
fig.patch.set_facecolor(DARK)
gs  = gridspec.GridSpec(2, 3, figure=fig,
      hspace=0.50, wspace=0.38,
      left=0.06, right=0.97, top=0.87, bottom=0.08)

def style(ax):
    ax.set_facecolor(CARD)
    for sp in ax.spines.values():
        sp.set_color(BORDER)
    ax.tick_params(colors=TEXT, labelsize=9)
    for lbl in [ax.xaxis.label, ax.yaxis.label, ax.title]:
        lbl.set_color(TEXT)

# Cabeçalho
fig.text(0.5, 0.955,
    'Rede Neural MLP · Diagnóstico de Diabetes — Pima Indians Dataset',
    ha='center', fontsize=15, fontweight='bold', color=TEXT)
fig.text(0.5, 0.920,
    f'Arquitetura: 8 → 100 → 50 → 25 → 1  |  '
    f'Ativação: ReLU  |  Otimizador: Adam  |  '
    f'Acurácia: {acc*100:.1f}%  |  AUC: {roc_auc:.3f}  |  '
    f'Épocas: {mlp.n_iter_}',
    ha='center', fontsize=9.5, color=MUTED)

# ── Painel 1: Curva de Loss ─────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0]); style(ax1)
ax1.plot(mlp.loss_curve_, color=BLUE, lw=2, label='Treino')
if mlp.validation_scores_:
    ax1.plot([1 - s for s in mlp.validation_scores_],
             color=RED, lw=2, ls='--', label='Validação')
ax1.set_title('① Curva de Erro — Loss', fontweight='bold', pad=8)
ax1.set_xlabel('Épocas')
ax1.set_ylabel('Loss (Cross-Entropy)')
ax1.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
ax1.grid(alpha=0.15, color=MUTED)

# ── Painel 2: Matriz de Confusão ───────────────────────────
ax2 = fig.add_subplot(gs[0, 1]); style(ax2)
disp = ConfusionMatrixDisplay(cm, display_labels=['Saudável', 'Diabetes'])
disp.plot(ax=ax2, colorbar=False, cmap='Blues')
ax2.set_title('② Matriz de Confusão', fontweight='bold', pad=8)
ax2.set_facecolor(CARD)
ax2.tick_params(colors=TEXT)
ax2.xaxis.label.set_color(TEXT)
ax2.yaxis.label.set_color(TEXT)
ax2.title.set_color(TEXT)
for t in ax2.texts:
    t.set_fontsize(16); t.set_fontweight('bold'); t.set_color('white')
ax2.set_xlabel(
    f'Predito  |  Sensibilidade: {tp/(tp+fn):.2f}  |  Especificidade: {tn/(tn+fp):.2f}',
    color=MUTED)

# ── Painel 3: Curva ROC ─────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2]); style(ax3)
ax3.fill_between(fpr, tpr, alpha=0.12, color=BLUE)
ax3.plot(fpr, tpr, color=BLUE, lw=2.5, label=f'MLP (AUC = {roc_auc:.3f})')
ax3.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls='--', label='Aleatório (AUC = 0.5)')
ax3.set_title('③ Curva ROC', fontweight='bold', pad=8)
ax3.set_xlabel('Taxa de Falsos Positivos (1 - Especificidade)')
ax3.set_ylabel('Sensibilidade (Taxa TP)')
ax3.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
ax3.grid(alpha=0.15, color=MUTED)

# ── Painel 4: Distribuição de Probabilidades ────────────────
ax4 = fig.add_subplot(gs[1, 0]); style(ax4)
ax4.hist(y_proba[y_test == 0], bins=22, alpha=0.72, color=GREEN,
         label='Saudável (real)', density=True)
ax4.hist(y_proba[y_test == 1], bins=22, alpha=0.72, color=RED,
         label='Diabetes (real)', density=True)
ax4.axvline(0.5, color=YELL, lw=1.8, ls='--', label='Limiar = 0.5')
ax4.set_title('④ Distribuição das Probabilidades', fontweight='bold', pad=8)
ax4.set_xlabel('P(Diabetes)')
ax4.set_ylabel('Densidade')
ax4.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
ax4.grid(alpha=0.15, color=MUTED)

# ── Painel 5: Métricas por Classe ──────────────────────────
ax5 = fig.add_subplot(gs[1, 1]); style(ax5)
rep = classification_report(y_test, y_pred,
      target_names=['Saudável', 'Diabetes'], output_dict=True)
metrics  = ['precision', 'recall', 'f1-score']
mlabels  = ['Precisão', 'Recall', 'F1-Score']
x = np.arange(len(metrics))
w = 0.3
for i, (cls, col) in enumerate(zip(['Saudável', 'Diabetes'], [GREEN, RED])):
    vals = [rep[cls][m] for m in metrics]
    bars = ax5.bar(x + (i - 0.5) * w, vals, w, label=cls, color=col, alpha=0.85)
    for b, v in zip(bars, vals):
        ax5.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                 f'{v:.2f}', ha='center', fontsize=9, color=TEXT, fontweight='bold')
ax5.set_xticks(x)
ax5.set_xticklabels(mlabels)
ax5.set_ylim(0, 1.18)
ax5.set_title('⑤ Métricas por Classe', fontweight='bold', pad=8)
ax5.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
ax5.axhline(acc, color=BLUE, lw=1.2, ls=':', alpha=0.8)
ax5.text(1.5, acc + 0.03, f'Acurácia geral: {acc:.2f}',
         fontsize=8, color=BLUE, ha='center')
ax5.grid(axis='y', alpha=0.15, color=MUTED)

# ── Painel 6: Importância das Features (Permutation) ───────
ax6 = fig.add_subplot(gs[1, 2]); style(ax6)
imps = []
for i in range(X_test_sc.shape[1]):
    Xp = X_test_sc.copy()
    np.random.shuffle(Xp[:, i])
    imps.append(acc - accuracy_score(y_test, mlp.predict(Xp)))
imps = np.array(imps)
sidx = np.argsort(imps)
cols = [RED if v > 0.01 else BLUE if v > 0 else MUTED for v in imps[sidx]]
bars = ax6.barh(range(len(sidx)), imps[sidx], color=cols, alpha=0.85)
ax6.set_yticks(range(len(sidx)))
ax6.set_yticklabels([feature_names[i] for i in sidx], fontsize=9)
ax6.set_title('⑥ Importância das Features\n(Permutation Importance)',
              fontweight='bold', pad=8)
ax6.set_xlabel('Queda na Acurácia ao Embaralhar')
ax6.axvline(0, color=MUTED, lw=0.8)
ax6.grid(axis='x', alpha=0.15, color=MUTED)
for bar, val in zip(bars, imps[sidx]):
    if abs(val) > 0.002:
        ax6.text(
            val + 0.001 if val >= 0 else val - 0.001,
            bar.get_y() + bar.get_height() / 2,
            f'{val:+.3f}', va='center', fontsize=8,
            color=TEXT, ha='left' if val >= 0 else 'right')

plt.savefig('mlp_diabetes_resultado.png', dpi=150,
            bbox_inches='tight', facecolor=DARK)
plt.show()
print("\n✓ Figura salva como 'mlp_diabetes_resultado.png'")