# Reinforcement Learning — applied experiments

[![Reinforcement learning tests](https://github.com/Maryam-ELALAMI/Reinforcement-Learning/actions/workflows/rl-smoke.yml/badge.svg)](https://github.com/Maryam-ELALAMI/Reinforcement-Learning/actions/workflows/rl-smoke.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.1.1-green)

**Maryam EL-ALAMI · Ingénieure en intelligence artificielle**

Quatre expérimentations d'apprentissage par renforcement issues du module Machine Learning II (ENIAD, 2024–2025), révisées pour isoler les algorithmes, fiabiliser les environnements et comparer les politiques sur des épisodes reproductibles.

## Expérimentations

| Notebook | Environnement | Méthode | Objectif |
|---|---|---|---|
| [TP1](TP1.ipynb) | CartPole-v1 | Politique aléatoire, contrôle manuel | Explorer les observations, les actions et les durées |
| [TP2](TP2.ipynb) | FrozenLake-v1, glissant | Q-Learning tabulaire | Atteindre le but avec une politique gloutonne |
| [TP3](TP3.ipynb) | [TrafficEnvironment](env_traffic.py) | Q-Learning / SARSA | Maximiser le débit de véhicules et comparer les politiques |
| [TP4](TP4.ipynb) | Taxi-v3 | PPO-Clip tabulaire, acteur-critique | Optimiser une politique probabiliste de transport |

Les TP5 et TP6 (DQN TF-Agents et TorchRL) ne font pas partie des notebooks disponibles dans ce dépôt.

## Résultats reproductibles

Exécution locale intégrale des quatre notebooks avec Python 3.12, Gymnasium 1.1.1, NumPy 2.3.5 et Matplotlib 3.10.8 :

| Expérience | Protocole | Résultat |
|---|---|---|
| CartPole | 3 séries de 10 épisodes aléatoires | 22,63 pas en moyenne |
| FrozenLake | 5 000 épisodes d'entraînement ; 100 épisodes de test appariés | 0/100 aléatoire ; 63/100 Q-Learning |
| Trafic | 1 000 épisodes par algorithme ; 100 épisodes de test chacun (100 pas) | Q-Learning 397,31 ± 15,95 ; SARSA 398,63 ± 15,48 véhicules |
| Taxi | 400 épisodes d'entraînement ; 20 épisodes de test appariés avant/après | -701,25 → -628,55 ; gain moyen +72,70 |

Les écarts ± du trafic sont les écarts-types des récompenses sur les épisodes de test, pas des intervalles de confiance. Ces mesures correspondent à une configuration et à des graines fixées ; elles ne sont pas des garanties de convergence. Les résultats du simulateur corrigé ne sont pas directement comparables à ceux des anciennes versions. L'agent Taxi améliore son score mais ne résout pas encore la tâche de façon fiable. Les algorithmes trafic ne montrent pas de progression nette dans cette expérience : une politique aléatoire peut déjà fournir un débit élevé dans ce modèle simplifié.

La vidéo [CartPole](pondule.mp4) est une illustration historique du dépôt.

## Méthodologie

- **Gymnasium :** les boucles respectent la terminaison et la troncature ; la limite de temps externe n'est pas assimilée à un état terminal pour les cibles d'apprentissage.
- **Q-Learning :** cible off-policy fondée sur la valeur maximale de l'état suivant, avec exploration epsilon-greedy.
- **SARSA :** cible on-policy utilisant l'action effectivement choisie. L'environnement trafic conserve les véhicules par voie ; l'état discret inclut la phase des feux. Les files supérieures à 9 sont regroupées (approximation documentée).
- **PPO :** acteur softmax sur des logits tabulaires, anciennes probabilités figées par lot, objectif PPO-Clip et gradient explicite, critique mis à jour séparément. Ce TP est une version tabulaire pédagogique, non un modèle profond.
- **Évaluation :** entraînement et évaluation sur des graines distinctes ; comparaison des agents d'un même TP sur les mêmes graines.

## Installation et exécution

Python 3.12 est la version testée. Depuis la racine du dépôt :

```bash
git clone https://github.com/Maryam-ELALAMI/Reinforcement-Learning.git
cd Reinforcement-Learning
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell : .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m notebook
```

Ouvrir les notebooks et utiliser **Run All**. Le rendu graphique et la saisie manuelle du TP1 sont facultatifs : définir `MANUAL = True` pour les activer sur une machine disposant d'un écran. Le mode par défaut est non interactif et convient à la CI.

## Tests et intégration continue

```bash
python -m unittest discover -s tests -v
```

La suite couvre les terminaisons et troncatures, la conservation des véhicules, les graines, les mises à jour de Q-Learning/SARSA, le calcul des retours et avantages, les deux branches du clipping PPO, le gradient numérique et la normalisation des politiques. Elle exécute aussi toutes les cellules des quatre notebooks avec les vrais environnements Gymnasium. GitHub Actions installe les dépendances et rend l'intégration obligatoire avec `RL_REQUIRE_GYM=1`.

Voir [le protocole de vérification](docs/MODEL_VERIFICATION.md) pour les limites et les commandes détaillées.

## Organisation

- `TP1.ipynb` – `TP4.ipynb` : exercices, code, visualisations et analyse.
- `env_traffic.py` : simulateur stochastique à quatre voies.
- `tests/` : tests unitaires, régressions et exécution intégrale des notebooks.
- `docs/` : protocole et interprétation des résultats.
- `.github/workflows/` : CI GitHub Actions.

Les modèles sont entraînés dans les notebooks, aucun poids préentraîné n'est nécessaire.
