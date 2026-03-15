# Analyse de Match de Football par Intelligence Artificielle

## Description du Projet

Ce projet vise à analyser automatiquement des vidéos de matchs de football en utilisant la vision par ordinateur et le deep learning. Le système détecte et suit les joueurs, arbitres et le ballon en temps réel, puis extrait des statistiques comme la possession du ballon par équipe, la distance parcourue et la vitesse de chaque joueur.

---

## Technologies Utilisées

| Outil | Rôle |
|---|---|
| **YOLOv8x** (Ultralytics) | Détection d'objets (joueurs, arbitres, ballon) |
| **ByteTrack** (Supervision) | Suivi des joueurs frame par frame avec ID unique |
| **OpenCV (cv2)** | Lecture/écriture vidéo, dessin des annotations |
| **Roboflow** | Préparation et annotation du dataset |
| **pandas / numpy** | Traitement des données, interpolation |
| **pickle** | Mise en cache des résultats de tracking |

---

## Ce Qui A Été Fait Jusqu'à Maintenant

### Etape 1 — Préparation du Dataset (Roboflow)

- Téléchargement du dataset depuis Roboflow Universe : **"football-players-detection v1"**
- **372 images** de matchs de football annotées manuellement
- **Format** : YOLO v5 PyTorch (compatible YOLOv8)
- **4 classes** : `player`, `goalkeeper`, `referee`, `ball`
- **Pré-traitement** : auto-orientation + redimensionnement à **640×640 pixels**
- **Split du dataset** :
  - Train : 298 images
  - Validation : 49 images
  - Test : 25 images

### Etape 2 — Fine-tuning du Modèle YOLOv8

- Modèle de base : `yolov8x.pt` (le plus grand et le plus précis de la famille YOLOv8)
- Entraînement sur le dataset Roboflow (100 epochs, imgsz=640)
- Le modèle fine-tuné est sauvegardé dans `models/best.pt`
- Script de test initial : `yolo_inference.py` — teste rapidement la détection sur la vidéo

```python
from ultralytics import YOLO
model = YOLO('yolov8x.pt')
model.train(data='training/football-players-detection-1/data.yaml', epochs=100, imgsz=640)
```

### Etape 3 — Structure du Projet

```
football_analysis/
│
├── main.py                     # Point d'entrée principal
├── yolo_inference.py           # Script de test rapide YOLO
├── yolov8x.pt                  # Modèle YOLO de base (pré-entraîné)
│
├── input_videos/
│   └── 08fd33_4.mp4            # Vidéo d'entrée à analyser
│
├── output_videos/
│   └── output_video.avi        # Vidéo annotée (résultat final)
│
├── stubs/
│   └── track_stibs.pk1         # Cache pickle des tracks (évite de relancer YOLO)
│
├── models/
│   └── best.pt                 # Modèle YOLOv8 fine-tuné sur le dataset football
│
├── utils/
│   ├── __init__.py
│   ├── video_utils.py          # Lecture et sauvegarde de vidéo
│   └── bbox_utils.py           # Fonctions géométriques (centre, largeur, distance)
│
├── trackers/
│   ├── __init__.py
│   └── tracker.py              # Classe Tracker principale
│
└── training/
    └── football-players-detection-1/   # Dataset Roboflow (images + labels)
```

### Etape 4 — Modules Développés

#### `utils/video_utils.py`
- `read_video(path)` : lit une vidéo MP4 et retourne une liste de frames (images numpy)
- `save_video(frames, path)` : sauvegarde les frames annotées en fichier `.avi` à 24 fps

#### `utils/bbox_utils.py`
- `get_center_of_bbox(bbox)` : calcule le centre (x, y) d'une bounding box
- `get_bbox_width(bbox)` : calcule la largeur d'une bounding box
- `get_foot_position(bbox)` : retourne le bas-centre (position des pieds du joueur)
- `measure_distance(p1, p2)` : distance euclidienne entre deux points
- `measure_xy_distance(p1, p2)` : distance séparée en X et en Y

#### `trackers/tracker.py` — Classe `Tracker`

**Détection (`detect_frames`)** :
- Traitement par batch de 20 frames pour optimiser la mémoire GPU
- Seuil de confiance à 0.1 pour détecter même les objets peu visibles
- Les `goalkeeper` sont automatiquement reclassifiés en `player` pour simplifier le pipeline

**Tracking (`get_object_tracks`)** :
- Utilise **ByteTrack** pour assigner un ID unique et stable à chaque joueur sur toute la vidéo
- Retourne un dictionnaire `tracks` avec 3 clés : `players`, `referees`, `ball`
- **Système de cache pickle** : si le fichier stub existe déjà, les résultats sont rechargés directement sans relancer YOLO (gain de temps majeur lors des tests)

**Interpolation du ballon (`interpolate_ball_positions`)** :
- Le ballon est parfois non détecté (occlusion, flou de mouvement)
- Utilise `pandas.interpolate()` pour estimer les positions manquantes entre deux détections

**Positions (`add_position_to_tracks`)** :
- Pour les joueurs et arbitres : position = **pieds** (bas-centre de la bbox) — utile pour mesurer les déplacements réels
- Pour le ballon : position = **centre** de la bbox

**Annotations visuelles** :
- `draw_ellipse` : ellipse colorée sous chaque joueur avec son numéro d'ID dans un rectangle
- `draw_traingle` : triangle au-dessus du ballon (vert) et au-dessus du joueur en possession (rouge)
- `draw_team_ball_control` : rectangle semi-transparent en bas de l'écran avec le **% de possession par équipe** mis à jour à chaque frame

---

## Architecture du Pipeline Complet

```
Vidéo d'entrée (MP4)
        |
        v
  Lecture des frames (OpenCV)
        |
        v
  Détection YOLO fine-tuné (batch de 20 frames)
  → players, referees, goalkeepers, ball
        |
        v
  ByteTrack → ID unique stable par joueur
        |
        v
  Interpolation des positions du ballon (pandas)
        |
        v
  Calcul des positions (pieds pour joueurs / centre pour ballon)
        |
        v
  [PROCHAINES ETAPES]
  → Classification équipes (K-Means couleurs)
  → Attribution possession ballon
  → Correction mouvement caméra (Optical Flow)
  → Transformation perspective (coordonnées réelles en mètres)
  → Calcul vitesse (km/h) et distance (m)
        |
        v
  Dessin des annotations sur chaque frame
        |
        v
  Sauvegarde vidéo annotée (.avi)
```

---

## Etat Actuel du `main.py`

Le `main.py` actuel :
1. Lit la vidéo d'entrée frame par frame
2. Initialise le Tracker avec le modèle `best.pt`
3. Charge les tracks depuis le cache pickle (ou relance la détection si absent)
4. Sauvegarde la vidéo de sortie

> La méthode `draw_annotations` est entièrement codée dans `tracker.py` et prête à l'emploi. Elle attend le tableau `team_ball_control` qui sera produit dans les prochaines étapes.

---

## Prochaines Etapes à Implémenter

### 1. Classification des Equipes par Couleur de Maillot
- Extraire les pixels du haut du corps de chaque joueur détecté
- Appliquer **K-Means clustering (k=2)** pour séparer les 2 équipes selon la couleur du maillot
- Assigner la couleur d'équipe à chaque joueur pour toute la vidéo
- **Fichier à créer** : `team_assigner/team_assigner.py`

### 2. Détection de la Possession du Ballon
- A chaque frame, calculer la distance entre le ballon et chaque joueur
- Le joueur le plus proche (en dessous d'un seuil de distance) est considéré en possession
- Générer le tableau `team_ball_control` (ex: `[1, 1, 2, 1, 2, 2, ...]`) pour chaque frame
- **Fichier à créer** : `player_ball_assigner/player_ball_assigner.py`

### 3. Estimation du Mouvement de Caméra
- La caméra du stade fait des panoramiques (gauche/droite), ce qui fausse les positions des joueurs
- Utiliser le **flux optique (Optical Flow Lucas-Kanade)** avec OpenCV pour mesurer le déplacement apparent de la caméra
- Corriger les positions de tous les joueurs en soustrayant ce mouvement à chaque frame
- **Fichier à créer** : `camera_movement_estimator/camera_movement_estimator.py`

### 4. Transformation de Perspective
- Convertir les coordonnées pixel (vue caméra inclinée) en coordonnées réelles du terrain (en mètres)
- Utiliser une **transformation homographique** basée sur les lignes et points connus du terrain
- Permet d'obtenir les vraies distances parcourues
- **Fichier à créer** : `view_transformer/view_transformer.py`

### 5. Calcul de la Vitesse et de la Distance
- Avec les positions réelles (en mètres après transformation) et le temps entre frames (1/24s)
- Calculer la **vitesse en km/h** et la **distance totale en mètres** pour chaque joueur
- Afficher ces statistiques sur la vidéo annotée finale
- **Fichier à créer** : `speed_and_distance_estimator/speed_and_distance_estimator.py`

### 6. Assemblage Final dans `main.py`
Connecter toutes les étapes dans le pipeline complet :

```python
def main():
    # 1. Lecture
    frames = read_video('input_videos/08fd33_4.mp4')

    # 2. Tracking (avec cache pickle)
    tracker = Tracker('models/best.pt')
    tracks = tracker.get_object_tracks(frames, read_from_stub=True, stub_path='stubs/track_stibs.pk1')
    tracks['ball'] = tracker.interpolate_ball_positions(tracks['ball'])
    tracker.add_position_to_tracks(tracks)

    # 3. Mouvement caméra
    camera_movement = camera_estimator.get_camera_movement(frames)
    camera_estimator.adjust_positions_to_tracks(tracks, camera_movement)

    # 4. Transformation perspective
    view_transformer.add_transformed_position_to_tracks(tracks)

    # 5. Equipes
    team_assigner.assign_team_color(frames[0], tracks['players'])
    for frame_num, player_track in enumerate(tracks['players']):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(frames[frame_num], track['bbox'], player_id)
            tracks['players'][frame_num][player_id]['team'] = team
            tracks['players'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]

    # 6. Possession ballon
    team_ball_control = player_ball_assigner.assign_ball_to_player(tracks)

    # 7. Vitesse et Distance
    speed_estimator.add_speed_and_distance_to_tracks(tracks)

    # 8. Annotations et Sauvegarde
    output_frames = tracker.draw_annotations(frames, tracks, team_ball_control)
    save_video(output_frames, 'output_videos/output_video.avi')
```

---

## Résultat Final Attendu

Une vidéo annotée en temps réel avec :
- Chaque joueur encadré avec son **numéro de suivi** et la **couleur de son équipe** (ex: rouge vs bleu)
- Le **ballon** marqué d'un triangle vert
- Le joueur **en possession du ballon** marqué d'un triangle rouge
- La **possession en % par équipe** affichée en bas de l'écran, mise à jour frame par frame
- La **vitesse** (km/h) et la **distance** (m) affichées pour chaque joueur

---

## Installation et Lancement

```bash
# Installer les dépendances
pip install ultralytics supervision opencv-python pandas numpy roboflow

# Lancer l'analyse
python main.py
```

---

## Références

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Supervision / ByteTrack (Roboflow)](https://github.com/roboflow/supervision)
- [Roboflow Universe](https://universe.roboflow.com)
- Dataset : `football-players-detection v1` — exporté le 09/03/2026

Download yolov8x.pt from:
https://github.com/ultralytics/assets/releases
