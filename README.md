# Pac-Man AI — une IA apprend à jouer Pac-Man

Un agent **DQN** (Deep Q-Network) apprend Pac-Man en partant de zéro, sur un
Pac-Man recodé de A à Z, puis le tout est monté en vidéo verticale (série
« IA × jeu vidéo »).

![Labyrinthe bleu néon vu de haut : les quatre fantômes colorés sortent de leur maison pendant que l'IA débutante joue, compteur « 525 parties · score 320 » à gauche](docs/demo.gif)

## Ce que ça fait

- **Environnement maison** (Gymnasium) : labyrinthe 19 × 21, 182 gommes,
  super-gommes et quatre fantômes aux comportements classiques (poursuite,
  embuscade, flanc, timide). L'agent ne voit pas l'image : il reçoit
  **27 capteurs** (murs, gomme la plus proche, position et état des fantômes…)
  et choisit parmi **4 directions**.
- **Apprentissage** : DQN de Stable-Baselines3 (MLP 256 × 256, CPU),
  800 000 pas, avec 5 paliers sauvegardés pour montrer la progression.
- **Rendu** : le jeu, la courbe d'apprentissage et un panneau « dans la tête de
  l'IA » qui affiche les valeurs Q des 4 directions à chaque décision.

## Résultat

Score moyen de la politique déterministe sur 12 parties d'évaluation, à chaque
palier (`runs/stages.json`) :

| Palier | Pas d'entraînement | Parties jouées | Score moyen |
|---:|---:|---:|---:|
| 0 | 8 000 | 525 | 320 |
| 1 | 48 000 | 2 882 | 310 |
| 2 | 144 000 | 6 899 | 998 |
| 3 | 360 000 | 10 601 | 1 768 |
| 4 | 800 000 | 19 487 | 7 713 |

Évaluation finale sur 20 parties : score moyen **6 477** (`runs/curve.json`).

<img src="docs/poster.jpg" width="270" alt="Image de la vidéo : l'IA entraînée (19 487 parties, score 7 713) joue ; le panneau « Dans la tête de l'IA » montre les barres des quatre directions, la flèche gauche est choisie">

## Lancer

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python env.py                  # auto-test : 200 parties aléatoires + labyrinthe validé
python train.py --steps 6000   # essai rapide (quelques secondes)
python train.py                # entraînement complet (800 000 pas) → runs/
```

`render.py` (aperçu du rendu) et `build.py` (montage de la vidéo) utilisent en
plus ma lib de montage `studio` (dépôt séparé, non public ; chemin via
`STUDIO_PATH`), ffmpeg et des polices macOS. Les artefacts (`runs/` : modèles,
vidéos) sont régénérables et non versionnés.

## Structure

```
env.py         Pac-Man (Gymnasium) : labyrinthe, fantômes, récompenses, capteurs
train.py       entraînement DQN + paliers stage_0..4, stages.json, curve.json
render.py      rendu pygame 1080 × 1920 : HUD, courbe, panneau des valeurs Q
build.py       montage de la vidéo finale (échec → apprentissage → maîtrise)
voiceover.py   texte de la voix off (Coqui XTTS-v2)
docs/          démo, image de la vidéo, notes de publication
```

## Technologies

Python · PyTorch · Stable-Baselines3 (DQN) · Gymnasium · NumPy · pygame · ffmpeg

## Crédits

Pac-Man est une marque de Bandai Namco Entertainment ; projet personnel non
affilié. Le labyrinthe, les personnages et tout le rendu sont dessinés en code
(primitives pygame) : aucun sprite, son ou autre asset du jeu original.

Même série : [Football-AI](https://github.com/pierre-moreau-phd/Football-AI) ·
[Penalty-AI](https://github.com/pierre-moreau-phd/Penalty-AI) ·
[Flappy-NEAT](https://github.com/pierre-moreau-phd/Flappy-NEAT)

---

Projet de Pierre Moreau — https://pierre-moreau-phd.github.io/CV/
