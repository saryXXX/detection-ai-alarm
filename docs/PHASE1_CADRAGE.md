# Wake-Up Move Alarm — Réveil intelligent par Landmark Tracking
> **Projet Semestriel 4 : Visual Tracking & Intelligent Applications**
> **Niveau :** 5ème Année Génie Informatique (Cours décalés) — AU 2026–2027
> **Enseignante :** Dr. Ing. Rihab LAAJILI
> **Axe :** Landmark Tracking — **sujet libre** (§2.4 : à faire valider par l'enseignante)

---

## 📋 Table des matières
1. [Étape 1 — Problématique, objectifs & fonctionnalités](#étape-1--problématique-objectifs--fonctionnalités)
2. [Étape 2 — Étude de l'existant](#étape-2--étude-de-lexistant)
3. [Étape 3 — Choix techniques argumentés](#étape-3--choix-techniques-argumentés)
4. [Étape 4 — Dataset, annotations & scénarios](#étape-4--dataset-annotations--scénarios)
5. [Évaluation prévue](#5-évaluation-prévue)
6. [Limites & risques](#6-limites--risques)
7. [Questions probables du jury](#7-questions-probables-du-jury)

---

## Étape 1 — Problématique, objectifs & fonctionnalités

### A. Contexte et problématique
* **Constat :** le bouton *snooze* et le fait d'éteindre le réveil « à moitié endormi » sont la première cause de retard le matin. Juste après le réveil, l'**inertie du sommeil** (*sleep inertia*) dégrade la vigilance pendant plusieurs minutes : on éteint le réveil sans s'en souvenir.
* **Limites des réveils « à mission » existants :** les calculs mentaux, les QR codes ou le fait de secouer le téléphone peuvent se faire **sans sortir du lit**, et une mission « photo » se contourne avec une photo de photo.
* **Idée :** se lever et bouger est ce qui réveille réellement (activité physique + lumière + posture debout). Le réveil ne s'arrête **que si la caméra a vu l'utilisateur, debout, enchaîner 5 mouvements**. Ceux-ci sont reconnus en direct par **suivi des points caractéristiques du corps** (*Landmark Tracking*).

### B. Fonctionnalités de base
| | Fonctionnalité | Exploitation du tracking |
|---|---|---|
| ⏰ | Réveil programmable (heure, jours de répétition), chanson choisie par l'utilisateur, en boucle | — |
| 🦴 | Détection des 17 points clés du corps, en temps réel sur le flux webcam | détection |
| 🎯 | Suivi temporel de la personne (ID persistant) et lissage temporel des landmarks | **tracking** |
| 🏋️ | Reconnaissance de 7 mouvements : 3 postures tenues (bras levés, T-pose, mains sur la tête) et 4 mouvements comptés en répétitions (développé, inclinaisons latérales, squats, jumping jacks) | angles et distances articulaires **au cours du temps** |
| ✅ | Validation **étape par étape** : barre de progression, compteur de répétitions, conseils (« Descends plus bas », « Recule, je ne vois pas tes jambes ») | machine à états temporelle |
| 🔕 | Arrêt de la musique uniquement à la fin de la routine | — |
| 🖥️ | Interface Streamlit (configuration et défi en direct) + CLI OpenCV | — |

### C. « Extra touches » (valeur ajoutée)
1. **Verrouillage de la personne réveillée (anti-triche multi-personnes).** ByteTrack attribue un ID à chaque personne, et le défi suit **uniquement** la personne la plus proche au déclenchement. Un colocataire qui fait les mouvements à sa place est affiché « ignored ».
2. **Anti-retour au lit.** Si l'utilisateur quitte le champ plus de *N* secondes, le mouvement en cours est remis à zéro. En **mode strict**, c'est toute la routine qui recommence.
3. **Ordre aléatoire** chaque matin, pour éviter l'automatisme.
4. **Volume progressif**, de 30 % à 100 %.
5. **Ordonnanceur en arrière-plan.** Le réveil sonne même si l'onglet est fermé et rouvre automatiquement la page du défi. Fermer la fenêtre ou rafraîchir la page n'arrête pas l'alarme.
6. **Historique de réveil** : temps mis pour se réveiller, temps par mouvement, sorties du champ, avec graphiques.
7. **Sécurité matérielle.** Si la caméra est en panne, un long code aléatoire à recopier permet d'arrêter l'alarme. Il n'y a pas de bouton « stop » ni de *snooze* sinon.
8. **Mode vidéo** : analyse d'une vidéo enregistrée (démonstration, évaluation, vidéo inédite le jour de la soutenance).

---

## Étape 2 — Étude de l'existant

### A. Applications de réveil « à mission »
| Solution | Mécanisme d'arrêt | Limite |
|---|---|---|
| Réveil classique | bouton / *snooze* | s'éteint en dormant |
| Alarmy (mission photo, secousses, calcul) | photo d'un lieu enregistré, secouer, calculs | photo contournable, calculs faisables au lit |
| Sleep as Android (CAPTCHA) | QR / NFC, calcul, « moutons » | pas de vérification de l'activité physique |
| Réveils « marcher N pas » | podomètre du téléphone | il suffit de secouer le téléphone |
| **Notre solution** | **5 mouvements vérifiés par vision** | demande une caméra et un minimum de lumière |

### B. Modèles d'estimation de pose
| Modèle | Points | Multi-personnes | Tracking intégré | Vitesse CPU | Remarques |
|---|---|---|---|---|---|
| **MediaPipe Pose (BlazePose)** | 33 (+ z) | ✗ (1 personne) | suivi interne ROI | très rapide | excellent en mono-personne. Pas d'ID, donc impossible d'ignorer une 2e personne. Nouvelle API *Tasks* uniquement |
| **YOLO11-Pose (Ultralytics)** ✅ | 17 (COCO) | ✓ | ✓ ByteTrack / BoT-SORT | ~30 ms/frame (n, 640 px) | détection, pose et IDs en un seul appel. Même écosystème que nos autres projets |
| MoveNet Lightning / Thunder | 17 | ✗ (MultiPose limité) | ✗ | très rapide | TensorFlow, pas d'IDs |
| OpenPose | 25 | ✓ | ✗ | lent sans GPU | lourd, ancien |
| RTMPose (MMPose) | 17 / 133 | ✓ (avec détecteur) | ✗ | rapide | précis, mais chaîne d'outils MMLab lourde à installer |

### C. Reconnaissance des mouvements
| Approche | Avantages | Inconvénients |
|---|---|---|
| **Règles géométriques sur angles et distances + machine à états** ✅ | aucune donnée d'entraînement massive, explicable, seuils réglables sans modifier le code | une règle par mouvement |
| Classifieur sur fenêtres de landmarks (LSTM, ST-GCN) | plus général | nécessite beaucoup de vidéos annotées par mouvement |
| Comptage de répétitions générique (RepNet, TransRAC) | aucune règle | lourd, peu robuste pour ce cas d'usage |

---

## Étape 3 — Choix techniques argumentés

```
Webcam ─▶ YOLO11n-Pose ─▶ ByteTrack ─▶ Verrouillage personne ─▶ Lissage EMA ─▶ Règles par mouvement ─▶ Machine à états (tenue / répétitions) ─▶ Session (5 étapes, absences) ─▶ Musique stop
```

* **YOLO11n-Pose pré-entraîné COCO-Keypoints, sans fine-tuning.** Le modèle gère plusieurs personnes et le tracking ByteTrack est natif. Il tourne en temps réel sur CPU portable et s'installe avec `pip` sur Python 3.14. Le fine-tuning n'est pas nécessaire (§4.2) : les 17 points COCO suffisent pour nos 7 mouvements. Nous le justifierons par la mesure de base (*baseline*) de l'étape 6.
* **Modèle `n` par défaut, `s` en option** : le compromis vitesse/précision sera mesuré par `tools/evaluate_moves.py --models ...`.
* **Normalisation par la largeur des épaules.** Tous les seuils de distance sont exprimés en largeurs d'épaules, ce qui les rend indépendants de la distance à la caméra.
* **Règles symétriques gauche/droite.** Elles restent valides avec ou sans effet miroir de l'aperçu.
* **Robustesse temporelle** : lissage EMA des landmarks, *debounce* des phases (2 images consécutives), tolérance de 0,35 s aux pertes de détection pendant une tenue, et hystérésis entre les seuils haut et bas (par exemple, squat en bas ≤ 115°, en haut ≥ 155°).
* **Configuration sans modification de code** (§4.4) : les seuils sont dans `configs/moves.json` et la routine, l'heure et la caméra dans `configs/alarm_settings.json`.
* **Python modulaire** : `src/` (pose_tracker, moves, challenge, alarm_controller, audio_player, visualizer), `tools/` (collecte, évaluation), `tests/` (pytest), `app.py` (Streamlit), `main.py` (CLI).
* **Audio** : MCI Windows natif (MP3/WAV, aucune dépendance), `ffplay` ou `afplay` ailleurs.

---

## Étape 4 — Dataset, annotations & scénarios

### A. Sources
* **Pré-entraînement** : COCO-Keypoints (via les poids Ultralytics).
* **Données propres** : vidéos filmées par le binôme avec `tools/record_clips.py`, qui enregistre et annote automatiquement dans `data/clips/labels.csv`.
* *Références externes possibles pour comparaison* : Penn Action (squats, jumping jacks) et les jeux de données de comptage de répétitions (Countix, RepCount).

### B. Annotation
Une ligne par clip : `clip, move, expected, split, person, conditions`.
* `move` : l'un des 7 mouvements, ou `none` pour un clip **négatif** (allongé dans le lit, marcher, s'étirer au hasard, une autre personne qui bouge).
* `expected` : nombre de répétitions réellement faites, ou 1/0 pour une posture tenue.

### C. Scénarios et matrice de conditions
| Facteur | Variantes |
|---|---|
| Lumière | jour, lampe de chevet, pénombre |
| Distance | 1,5 m (haut du corps), 2,5 m (corps entier) |
| Tenue | pyjama, sweat ample, couverture sur les épaules |
| Caméra | webcam de portable sur bureau, téléphone posé sur une étagère |
| Personnes | 2 membres du binôme + 2 volontaires |
| Perturbations | 2e personne dans le champ, sortie du champ, exécution partielle (squat pas assez profond) |

### D. Découpage
* **dev** (réglage des seuils) : ≈ 10 clips par mouvement + 20 négatifs.
* **test** (jamais utilisé pour régler) : filmé **un autre jour, dans une autre pièce**, avec au moins une personne absente du dev. C'est la base de la démonstration sur vidéo inédite (§4.4).

---

## 5. Évaluation prévue
| Niveau | Métrique |
|---|---|
| Tracking | % d'images où la personne est détectée, nombre de changements d'ID, points visibles en moyenne, ms/image, FPS |
| Reconnaissance | précision, rappel et F1 par mouvement. Un **faux positif** (mouvement détecté sur un autre clip ou un négatif) signifie que l'alarme serait contournable |
| Comptage | MAE du nombre de répétitions, exactitude stricte et à ±1 |
| Usage réel | temps pour arrêter l'alarme, nombre de sorties du champ (historique) |
| Modèles | comparaison YOLO11n / YOLO11s / YOLOv8n-Pose sur les mêmes clips |

Commande : `python tools/evaluate_moves.py --split test --models yolo11n-pose.pt yolo11s-pose.pt`, qui produit `reports/evaluation_test.md`.

## 6. Limites & risques
* **Obscurité totale** : il faut une lampe (ou une caméra IR). La lumière aide d'ailleurs aussi au réveil.
* **Champ de la caméra** : squats et jumping jacks exigent le corps entier, ce que l'interface signale. Une routine « haut du corps » reste possible.
* **Contournement** : l'application garantit que *quelqu'un* est debout et bouge devant la caméra, pas une identité. Les mouvements dynamiques et le verrouillage d'ID limitent la triche par photo ou par un tiers.
* **Vie privée** : tout le traitement est local et aucune image n'est stockée (hors clips d'évaluation volontaires).

## 7. Questions probables du jury
* *Pourquoi pas MediaPipe ?* Il suit une seule personne et ne fournit pas d'ID. Le verrouillage de la personne réveillée exige un tracker multi-personnes.
* *Pourquoi des règles plutôt qu'un classifieur ?* 7 mouvements bien définis, peu de données, besoin d'explications (« descends plus bas ») et de seuils réglables sans réentraînement. Un classifieur est envisagé en perspective.
* *Où est le tracking ?* Dans les IDs ByteTrack (verrouillage, anti-tiers), le lissage temporel des landmarks, et les machines à états qui n'existent qu'au fil du temps (durée de tenue, cycles haut-bas-haut, absence).
