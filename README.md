# TP : Transformers, mini-GPT from scratch

Travaux pratiques de deep learning (PyTorch) : implémentation d'un petit GPT causal au niveau caractère, entraîné sur Tiny Shakespeare, puis fine-tuning d'un GPT-2 pré-entraîné avec Hugging Face.

## Contenu

**Partie A : mini-GPT from scratch**
- Tokenisation char-level, embeddings et embeddings positionnels
- Self-attention causale, version naïve puis vectorisée multi-head (avec vérification d'équivalence et comparaison de coût)
- Bloc Transformer, modèle GPT, génération autorégressive
- Entraînement et ablations (learning rate, profondeur, nombre de têtes, taille de contexte, dropout), un seul paramètre modifié à la fois

**Partie B : fine-tuning de GPT-2** (GPU recommandé)
- Chargement de GPT-2, préparation du dataset, `Trainer` Hugging Face
- Comparaison "entraîner de zéro" vs "adapter un modèle pré-entraîné"

## Principaux résultats des ablations

| Modification | val loss | écart à la réf. |
|---|---:|---:|
| référence (4 couches, 4 têtes, contexte 128, lr 1e-3) | 2.305 | |
| lr 3e-4 | 2.479 | +0.17 |
| profondeur 1 | 2.429 | +0.12 |
| profondeur 8 | 2.231 | -0.07 |
| 1 tête | 2.220 | -0.09 |
| 8 têtes | 2.313 | +0.01 |
| contexte 16 | 2.212 | -0.09 |
| dropout 0 | 2.239 | -0.07 |

À 300 itérations, les modèles sortent à peine du plateau bigramme : les écarts reflètent surtout la vitesse d'apprentissage de chaque configuration plutôt que sa qualité finale (analyse détaillée dans le notebook).

## Structure

```
ODL_lab_transformers_2026.ipynb   notebook du TP
tinyshakespeare.txt               corpus (retéléchargé automatiquement s'il manque)
abl_cache/                        checkpoints des runs d'ablation (rechargés au lieu de réentraîner)
requirements.txt
```

## Lancer le notebook

```bash
pip install -r requirements.txt
jupyter notebook ODL_lab_transformers_2026.ipynb
```

Les runs d'ablation déjà présents dans `abl_cache/` sont rechargés automatiquement ; supprimer le dossier pour tout réentraîner. La partie B est pensée pour Colab ou une machine avec GPU.

## Données

Tiny Shakespeare, issu du dépôt [karpathy/char-rnn](https://github.com/karpathy/char-rnn).
