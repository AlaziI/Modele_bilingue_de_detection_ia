# Mise en place du détecteur

Ce guide explique, étape par étape, comment installer et faire fonctionner le détecteur de textes générés par IA
sur une autre machine, à partir d'un clone de ce dépôt :

- **partie A** : installation locale, sur un ordinateur personnel (pour l'utiliser, le tester ou le modifier) ;
- **partie B** : hébergement en ligne, sur un serveur accessible depuis Internet.

Les commandes sont données pour **Ubuntu 24.04** (ou Debian 12 et versions ultérieures), le système sur lequel le
projet a été développé et testé. Les particularités de Windows et de macOS sont indiquées en A.9.

Pour la présentation du projet, la méthode et les résultats, voir le [README](README.md).

## Sommaire

- [Vue d'ensemble : comment le projet fonctionne](#vue-densemble--comment-le-projet-fonctionne)
- [Installation automatique en une commande (installer.sh)](#installation-automatique-en-une-commande-installersh)
- [Partie A : installation locale](#partie-a--installation-locale)
  - A.1 Configuration matérielle
  - A.2 Logiciels système
  - A.3 Récupérer le dépôt (avec Git LFS)
  - A.4 Environnement Python
  - A.5 Vérifier l'installation (tests)
  - A.6 Lancer le détecteur
  - A.7 Lancement manuel, sans `lancer.sh`
  - A.8 Notebooks Jupyter et réentraînement
  - A.9 Windows et macOS
- [Partie B : hébergement en ligne](#partie-b--hébergement-en-ligne)
  - B.1 Choisir un serveur
  - B.2 Préparer le serveur
  - B.3 Installer le projet
  - B.4 Lancer l'API comme service (systemd)
  - B.5 Nginx en reverse proxy
  - B.6 HTTPS avec Let's Encrypt
  - B.7 Pare-feu
  - B.8 Vérifier le déploiement
  - B.9 Mettre à jour le site
  - B.10 Variante : interface hébergée séparément
  - B.11 Variante : plateforme d'hébergement (PaaS)
  - B.12 Sécurité et limites
- [Variables d'environnement](#variables-denvironnement)
- [Dépannage](#dépannage)

---

## Vue d'ensemble : comment le projet fonctionne

Le détecteur se compose de trois parties :

| Partie | Dossier | Technologie | Rôle |
|---|---|---|---|
| Modèles | `models/` | scikit-learn, LightGBM, CatBoost | détecteurs déjà entraînés, chargés en mémoire au démarrage de l'API |
| API | `api/` (et `src/detector/`) | Python, FastAPI, Uvicorn | reçoit les textes ou les documents, renvoie la probabilité qu'ils soient générés par IA |
| Interface | `frontend/` | React, Vite (Node.js) | pages web pour analyser un texte, comparer deux textes, analyser un lot de documents |

En fonctionnement normal, **un seul programme tourne** : l'API. Une fois l'interface compilée
(`npm run build`, qui produit `frontend/dist/`), l'API sert à la fois :

- l'interface web, à l'adresse `/` ;
- les points d'accès de l'API, à la racine (`/health`, `/predict`...) et sous `/api/...` (chemins utilisés par
  l'interface) ;
- la documentation interactive de l'API, à `/docs`.

```
navigateur  ──>  API (Uvicorn, port 8000)  ──>  modèles chargés en mémoire
                   ├─ /            interface compilée (frontend/dist)
                   ├─ /api/...     points d'accès utilisés par l'interface
                   └─ /docs        documentation de l'API
```

Node.js n'est donc nécessaire que pour **compiler** l'interface (ou pour la développer), pas pour la faire tourner.

Les modèles chargés par l'API sont :

| Fichier | Langue | Obligatoire |
|---|---|---|
| `models/detecteur_final.joblib` (29 Mo) | anglais | oui : sans lui, l'API répond `"statut": "modele_absent"` |
| `models/detecteur_fr.joblib` (7 Mo) | français | non : sans lui, l'API reste anglaise |

La langue de chaque texte est reconnue automatiquement et le bon détecteur est choisi.

---

## Installation automatique en une commande (installer.sh)

Le script `installer.sh` exécute à votre place toutes les étapes de la partie A (A.2 à A.5), dans l'ordre, sur
Ubuntu 24.04 ou plus récent (ou Debian 12 ou plus récent). Après le clone :

```bash
cd Modele_bilingue_de_detection_ia
```

```bash
./installer.sh
```

```bash
./lancer.sh
```

Ce que fait `installer.sh`, en 7 étapes affichées à l'écran :

| Étape | Action | Section du guide |
|---|---|---|
| 1 | installe les paquets système qui manquent (`git`, `git-lfs`, `python3`, `python3-venv`, `nodejs`, `npm`, `curl`, `poppler-utils`, `libreoffice-writer-nogui`...) ; votre mot de passe est demandé par `sudo` seulement s'il manque quelque chose | A.2 |
| 2 | vérifie Python (3.12 ou plus récent) et Node.js (18 ou plus récent), ainsi que les outils de lecture des documents | A.2 |
| 3 | télécharge les deux grands modèles Git LFS s'ils ne sont que des pointeurs, et vérifie la présence des modèles de l'API | A.3 |
| 4 | crée l'environnement Python `.venv`, installe `requirements.txt` et vérifie que le modèle anglais se charge | A.4 |
| 5 | installe les dépendances de l'interface (`npm ci`) et la compile dans `frontend/dist/` | A.7 |
| 6 | déclare le noyau Jupyter, si l'option `--jupyter` est donnée | A.8 |
| 7 | lance les tests automatiques | A.5 |

Options :

| Option | Effet |
|---|---|
| `--avec-ocr` | ajoute la lecture des PDF scannés (paquets `tesseract-ocr`, `tesseract-ocr-fra` et bibliothèques Python de l'OCR) |
| `--jupyter` | déclare le noyau « Python (detectia) » pour les notebooks |
| `--sans-systeme` | n'installe aucun paquet système (pas de `sudo`) : signale seulement ce qui manque |
| `--sans-tests` | saute les tests finaux (gagne environ une minute) |
| `--aide` | affiche l'aide |

Le script peut être relancé autant de fois que nécessaire : ce qui est déjà en place est conservé (un
environnement `.venv` trop ancien ou cassé est recréé). En cas d'échec, il indique l'étape concernée ; la
section [Dépannage](#dépannage) donne la solution des problèmes courants. Pour comprendre chaque étape ou faire
l'installation à la main, suivre la partie A ci-dessous.

---

## Partie A : installation locale

### A.1 Configuration matérielle

| Ressource | Minimum | Recommandé |
|---|---|---|
| Processeur | 2 cœurs, 64 bits (x86_64 ou ARM64) | 4 cœurs |
| Mémoire vive | 2 Go libres pour utiliser le détecteur (l'API occupe environ 400 Mo) | 8 Go pour réentraîner les modèles |
| Disque | 3 Go libres | 5 Go |

Le disque se répartit ainsi : environ 450 Mo pour le dépôt (dont 336 Mo pour les deux grands modèles Git LFS),
1 à 1,5 Go pour l'environnement Python, environ 100 Mo pour les dépendances de l'interface, plus LibreOffice si
vous l'installez.

### A.2 Logiciels système

Mettre à jour la liste des paquets, puis installer les outils :

```bash
sudo apt update
```

```bash
sudo apt install -y git git-lfs python3 python3-venv python3-pip nodejs npm curl poppler-utils libreoffice-writer-nogui
```

À quoi sert chaque paquet :

| Paquet | Obligatoire | Rôle |
|---|---|---|
| `git` | oui | cloner le dépôt |
| `git-lfs` | recommandé | télécharger les deux grands modèles (165 et 171 Mo) stockés avec Git LFS ; ils ne servent qu'aux expériences, pas à l'API |
| `python3`, `python3-venv`, `python3-pip` | oui | faire tourner l'API et les modèles |
| `nodejs`, `npm` | oui pour l'interface | compiler l'interface web |
| `curl` | oui pour `lancer.sh` | le script s'en sert pour attendre que l'API soit prête |
| `poppler-utils` | recommandé | lecture fiable des PDF (`pdftotext`) ; sans lui, `pypdf` prend le relais mais colle ou coupe parfois les mots |
| `libreoffice-writer-nogui` | recommandé | lecture des fichiers `.doc`, `.odt`, `.rtf`, et surlignage de ces formats ; sans lui, ces formats sont refusés |

**Vérifier les versions** :

```bash
python3 --version
```

```bash
node --version
```

- **Python 3.12 ou plus récent** est nécessaire (le projet est développé et testé avec Python 3.14 ; Ubuntu 24.04
  fournit Python 3.12). Sur un système plus ancien (Ubuntu 22.04 fournit Python 3.10), installer une version
  récente de Python, par exemple avec le dépôt `deadsnakes` (`sudo add-apt-repository ppa:deadsnakes/ppa` puis
  `sudo apt install python3.12 python3.12-venv`) et remplacer `python3` par `python3.12` dans la suite.
- **Node.js 18 ou plus récent** est nécessaire pour l'outil de compilation Vite. Si `node --version` affiche une
  version plus ancienne, installer une version récente depuis https://nodejs.org (ou avec `nvm`).

**Facultatif : lecture des PDF scannés (OCR).** Un PDF qui n'est qu'une image de pages (scanné) n'a pas de texte
à extraire. Pour le lire par reconnaissance de caractères :

```bash
sudo apt install -y tesseract-ocr tesseract-ocr-fra
```

puis, une fois l'environnement Python créé (étape A.4) :

```bash
.venv/bin/pip install pytesseract==0.3.13 pdf2image==1.17.0 pillow==12.3.0
```

Sans OCR, les pages scannées sont ignorées et un avertissement l'indique.

### A.3 Récupérer le dépôt (avec Git LFS)

Activer Git LFS pour votre compte (une seule fois par machine), **avant** de cloner :

```bash
git lfs install
```

Cloner le dépôt et entrer dans le dossier :

```bash
git clone https://github.com/AlaziI/Modele_bilingue_de_detection_ia.git
```

```bash
cd Modele_bilingue_de_detection_ia
```

Vérifier que les grands modèles ont bien été téléchargés :

```bash
ls -lh models/
```

`detecteur_complet.joblib` doit faire environ 158 Mio et `detecteur_rapide.joblib` environ 164 Mio. S'ils ne font
que quelques centaines d'octets, ce sont des pointeurs Git LFS : Git LFS n'était pas installé au moment du clone.
Il suffit alors de lancer :

```bash
git lfs pull
```

Ces deux fichiers ne sont pas utilisés par l'API ; leur absence n'empêche pas le détecteur de fonctionner.

Contenu du dépôt après le clone :

```
api/                   API FastAPI
frontend/              interface React (sources)
src/detector/          code du détecteur
models/                modèles entraînés
data/raw/              corpus anglais (Kaggle DAIGT v2, compressé)
data/fr/               dataset francophone
data/processed/        résultats intermédiaires des expériences
scripts/               entraînement et expériences
notebooks/             notebooks Jupyter commentés
tests/                 tests automatiques
reports/               rapports, métriques et figures
lancer.sh              démarrage en une commande
requirements.txt       dépendances Python (versions figées)
```

### A.4 Environnement Python

On installe les bibliothèques Python dans un **environnement virtuel** : un dossier `.venv/` propre au projet, qui
n'interfère ni avec le système ni avec d'autres projets. Le script `lancer.sh` s'attend à le trouver exactement à
cet endroit (`.venv/` à la racine du dépôt).

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install --upgrade pip
```

```bash
.venv/bin/pip install -r requirements.txt
```

L'installation télécharge environ 500 Mo et prend quelques minutes.

**Pourquoi les versions sont-elles figées ?** Les modèles de `models/` ont été enregistrés (sérialisés avec
`joblib`) avec des versions précises de scikit-learn, LightGBM, CatBoost et tokenizers. Une autre version peut
refuser de les charger ou donner des résultats différents. Ne mettez donc pas ces bibliothèques à jour sans
réentraîner les modèles.

Il n'est pas nécessaire d'« activer » l'environnement : toutes les commandes de ce guide appellent directement
`.venv/bin/python`. Si vous préférez l'activer (pour taper simplement `python`) : `source .venv/bin/activate`.

### A.5 Vérifier l'installation (tests)

```bash
.venv/bin/python -m pytest -q tests
```

Résultat attendu : `62 passed, 2 skipped` (environ 40 secondes). Les deux tests sautés vérifient l'interface
compilée ; ils passent aussi (`64 passed`) une fois l'interface compilée à l'étape suivante.

Les tests chargent les vrais modèles, interrogent l'API (prédiction, lot, lecture de documents, surlignage,
limites de taille, en-têtes de sécurité) et vérifient le surlignage des documents Word et PDF.

### A.6 Lancer le détecteur

**Mode normal** (recommandé pour utiliser le détecteur) :

```bash
./lancer.sh
```

Au premier lancement, le script installe les dépendances de l'interface (`npm install`), la compile, puis
démarre l'API. Quand il affiche `✓ Détecteur prêt : http://localhost:8000`, ouvrir cette adresse dans un
navigateur. La documentation de l'API est à http://localhost:8000/docs. **Ctrl+C** arrête tout.

**Mode développement** (pour modifier l'interface, avec rechargement automatique à chaque modification) :

```bash
./lancer.sh dev
```

L'interface est alors à http://localhost:5173 (serveur Vite), et l'API à http://localhost:8000.

**Changer les ports** si 8000 ou 5173 sont déjà pris :

```bash
API_PORT=8001 ./lancer.sh
```

```bash
API_PORT=8001 VITE_PORT=5174 ./lancer.sh dev
```

Avant de démarrer, le script vérifie que `.venv/bin/python`, `models/detecteur_final.joblib` et `npm` existent et
que les ports sont libres ; sinon, il affiche un message qui dit quoi faire. L'API n'écoute que sur la machine
elle-même (`127.0.0.1`) : elle n'est pas accessible depuis le réseau.

Pour essayer l'API en ligne de commande, dans un autre terminal :

```bash
curl -s localhost:8000/health
```

```bash
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"texte": "In conclusion, technology has profoundly transformed the way students learn, communicate and collaborate.", "langue": "auto"}'
```

```bash
curl -s -F "fichier=@mon_document.pdf" localhost:8000/extraire
```

### A.7 Lancement manuel, sans `lancer.sh`

Utile pour comprendre ce que fait le script, ou si `ss` n'est pas disponible (macOS).

1. Compiler l'interface (une fois, puis après chaque modification de `frontend/`) :

   ```bash
   cd frontend && npm ci && npm run build && cd ..
   ```

   `npm ci` installe exactement les versions de `frontend/package-lock.json`. Le résultat est dans `frontend/dist/`.

2. Démarrer l'API, qui sert aussi l'interface compilée :

   ```bash
   .venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```

3. Ouvrir http://localhost:8000.

Pour développer l'interface sans la recompiler à chaque fois : laisser l'API tourner (étape 2), puis, dans un
second terminal, `cd frontend && npm run dev`, et ouvrir http://localhost:5173. Vite relaie alors les appels
`/api/...` vers l'API (réglage `proxy` de `frontend/vite.config.js`).

Sans l'étape 1, l'API fonctionne quand même (points d'accès et `/docs`), mais la page d'accueil `/` n'existe pas.

### A.8 Notebooks Jupyter et réentraînement

Rien de tout cela n'est nécessaire pour utiliser le détecteur ; c'est pour comprendre ou refaire le travail.

**Notebooks.** Déclarer l'environnement Python du projet auprès de Jupyter, puis ouvrir les notebooks (avec
JupyterLab, Jupyter Notebook ou VS Code) et choisir le noyau « Python (detectia) » :

```bash
.venv/bin/python -m ipykernel install --user --name detectia --display-name "Python (detectia)"
```

`notebooks/01_pipeline_local.ipynb` refait tout le pipeline pas à pas (environ 5 minutes en profil rapide).
`notebooks/00_original_kaggle.ipynb` est la solution Kaggle d'origine, gardée pour référence ; ses prérequis
sont indiqués dans sa première cellule.

**Réentraîner le détecteur anglais.** Le corpus est fourni (`data/raw/train_v2_drcat_02.csv.gz`) :

```bash
.venv/bin/python scripts/train.py --profil rapide
```

```bash
.venv/bin/python scripts/train.py --profil complet
```

```bash
.venv/bin/python scripts/phase8_export.py
```

Le profil complet demande environ 35 minutes sur un PC à 4 cœurs et plusieurs Go de mémoire (il a été exécuté avec un plafond de 4,5 Go). `phase8_export.py`
régénère `models/detecteur_final.joblib`, le modèle utilisé par l'API (redémarrer l'API ensuite). Les autres
scripts d'expériences sont décrits dans le README.

**Détecteur français.** Le dataset est fourni dans `data/fr/`, mais le script d'entraînement
(`scripts/phase13_detecteur_fr.py`) lit les fichiers intermédiaires de l'outil qui a construit ce dataset, qui ne
fait pas partie du dépôt. Le modèle français fourni est prêt à l'emploi.

### A.9 Windows et macOS

**Windows.** Le plus simple est d'utiliser **WSL 2** (sous-système Linux de Windows) :

1. dans PowerShell en administrateur : `wsl --install -d Ubuntu-24.04`, puis redémarrer ;
2. ouvrir le terminal « Ubuntu » et suivre ce guide tel quel, à partir de A.2 ;
3. ouvrir http://localhost:8000 dans le navigateur de Windows.

Travailler dans le dossier personnel Linux (`~/`), pas dans `/mnt/c/...`, beaucoup plus lent.

Sans WSL, il faut installer Python, Node.js, Git et Git LFS pour Windows, remplacer `.venv/bin/python` par
`.venv\Scripts\python.exe`, et lancer l'API à la main (A.7) : `lancer.sh` est un script Bash. Pour les PDF,
installer Poppler pour Windows et ajouter son dossier `bin` au `PATH` ; pour `.doc` / `.odt` / `.rtf`, installer
LibreOffice.

**macOS.** Avec Homebrew (https://brew.sh) :

```bash
brew install git git-lfs python@3.12 node poppler
```

```bash
brew install --cask libreoffice
```

Suivre ensuite le guide à partir de A.3 (en utilisant `python3.12 -m venv .venv`). `lancer.sh` utilise la
commande Linux `ss` pour vérifier les ports : sous macOS, lancer l'API à la main (A.7).

---

## Partie B : hébergement en ligne

Cette partie met le détecteur en ligne sur un serveur Linux, accessible à une adresse comme
`https://detecteur.exemple.org`. L'architecture recommandée est la suivante :

```
Internet  ──HTTPS (443)──>  Nginx  ──HTTP──>  Uvicorn sur 127.0.0.1:8000 (service systemd)
                         (certificat,          (API + interface compilée)
                          limites de taille)
```

- **Uvicorn** exécute l'API ; il n'écoute que sur la machine elle-même.
- **systemd** démarre l'API au démarrage du serveur et la relance si elle s'arrête.
- **Nginx** reçoit les visiteurs, gère le HTTPS et transmet les requêtes à l'API.

Dans les exemples, remplacez `detecteur.exemple.org` par votre nom de domaine.

### B.1 Choisir un serveur

Un serveur virtuel (VPS) chez n'importe quel hébergeur convient (OVHcloud, Hetzner, Scaleway, DigitalOcean,
Contabo, AWS, Azure, Google Cloud...) :

| Ressource | Minimum | Recommandé |
|---|---|---|
| Système | Ubuntu 24.04 LTS | Ubuntu 24.04 LTS |
| Processeur | 1 vCPU | 2 vCPU |
| Mémoire | 2 Go | 4 Go (plusieurs utilisateurs simultanés, LibreOffice) |
| Disque | 10 Go | 20 Go |

Il faut aussi un **nom de domaine** (ou sous-domaine) dont l'enregistrement DNS de type `A` pointe vers l'adresse
IP publique du serveur : c'est indispensable pour obtenir un certificat HTTPS.

Pas besoin de carte graphique (GPU) : les modèles tournent sur le processeur.

### B.2 Préparer le serveur

Se connecter au serveur (`ssh utilisateur@adresse_ip`), puis installer les paquets :

```bash
sudo apt update && sudo apt upgrade -y
```

```bash
sudo apt install -y git git-lfs python3 python3-venv python3-pip nodejs npm poppler-utils libreoffice-writer-nogui nginx certbot python3-certbot-nginx
```

(Facultatif, OCR des PDF scannés : `sudo apt install -y tesseract-ocr tesseract-ocr-fra`.)

Créer un utilisateur système dédié, sans droits d'administration, qui fera tourner l'API :

```bash
sudo adduser --system --group --home /opt/detecteur detecteur
```

Faire tourner l'API sous un compte dédié limite les dégâts possibles si elle était un jour compromise.

### B.3 Installer le projet

Toutes les commandes suivantes s'exécutent en tant qu'utilisateur `detecteur` :

```bash
sudo -u detecteur -H bash
```

```bash
cd /opt/detecteur && git lfs install && git clone https://github.com/AlaziI/Modele_bilingue_de_detection_ia.git app
```

```bash
cd /opt/detecteur/app && python3 -m venv .venv && .venv/bin/pip install --upgrade pip && .venv/bin/pip install -r requirements.txt
```

```bash
cd /opt/detecteur/app/frontend && npm ci && npm run build
```

```bash
cd /opt/detecteur/app && .venv/bin/python -m pytest -q tests
```

Les tests doivent tous passer (`64 passed`). Quitter ensuite le compte `detecteur` :

```bash
exit
```

Remarque : sur un serveur, Git LFS est facultatif (les deux grands modèles ne servent pas à l'API). Pour gagner
de la place et du temps, on peut cloner sans eux : `GIT_LFS_SKIP_SMUDGE=1 git clone ...`.

### B.4 Lancer l'API comme service (systemd)

Créer le fichier de service :

```bash
sudo nano /etc/systemd/system/detecteur.service
```

et y coller :

```ini
[Unit]
Description=Détecteur de textes générés par IA (API FastAPI)
After=network.target

[Service]
Type=simple
User=detecteur
Group=detecteur
WorkingDirectory=/opt/detecteur/app
Environment=HOME=/opt/detecteur
# Réglages facultatifs (voir « Variables d'environnement ») :
# Environment=MAX_TEXTES_LOT=100
ExecStart=/opt/detecteur/app/.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1 --proxy-headers
Restart=always
RestartSec=5
# Durcissement : l'API n'a besoin d'écrire que dans des dossiers temporaires
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=full
ProtectHome=true

[Install]
WantedBy=multi-user.target
```

Explications :

- `--host 127.0.0.1` : l'API n'est joignable que par Nginx, pas directement depuis Internet ;
- `--workers 1` : nombre de processus. **Chaque processus charge les modèles et occupe environ 400 Mo.** Avec
  4 Go de mémoire et 2 vCPU, on peut monter à `--workers 2` ou `3`. Avec un seul processus, les requêtes sont
  quand même traitées en parallèle (pool de fils d'exécution) ;
- `--proxy-headers` : Uvicorn tient compte des en-têtes transmis par Nginx (adresse réelle du visiteur, HTTPS) ;
- `Environment=HOME=...` : LibreOffice a besoin d'un dossier personnel valide ;
- `Restart=always` : l'API redémarre automatiquement en cas d'arrêt.

Activer et démarrer le service :

```bash
sudo systemctl daemon-reload
```

```bash
sudo systemctl enable --now detecteur
```

```bash
sudo systemctl status detecteur
```

Le statut doit indiquer `active (running)`. Les journaux (chargement des modèles, erreurs) :

```bash
sudo journalctl -u detecteur -f
```

Vérifier que l'API répond localement (le chargement des modèles prend quelques secondes après le démarrage) :

```bash
curl -s http://127.0.0.1:8000/health
```

### B.5 Nginx en reverse proxy

Créer la configuration du site :

```bash
sudo nano /etc/nginx/sites-available/detecteur
```

```nginx
server {
    listen 80;
    server_name detecteur.exemple.org;

    # Taille maximale d'une requête : l'API accepte jusqu'à 12 Mo (lot de 100 textes) et des documents.
    # Au-delà de cette valeur, Nginx répond 413 avant même d'atteindre l'API.
    client_max_body_size 25m;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # L'analyse d'un long document et les conversions LibreOffice peuvent prendre plusieurs minutes
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;
    }
}
```

Activer le site, désactiver le site par défaut, vérifier la configuration et recharger Nginx :

```bash
sudo ln -s /etc/nginx/sites-available/detecteur /etc/nginx/sites-enabled/
```

```bash
sudo rm -f /etc/nginx/sites-enabled/default
```

```bash
sudo nginx -t && sudo systemctl reload nginx
```

Le site est maintenant accessible en HTTP : http://detecteur.exemple.org.

### B.6 HTTPS avec Let's Encrypt

Certbot obtient un certificat gratuit, modifie la configuration de Nginx pour le HTTPS et redirige le HTTP vers
le HTTPS :

```bash
sudo certbot --nginx -d detecteur.exemple.org
```

Répondre aux questions (adresse e-mail, acceptation des conditions). Le renouvellement est automatique ; pour le
tester :

```bash
sudo certbot renew --dry-run
```

### B.7 Pare-feu

N'ouvrir que SSH et le web. **Autoriser SSH avant d'activer le pare-feu**, sinon la connexion au serveur sera
coupée :

```bash
sudo ufw allow OpenSSH
```

```bash
sudo ufw allow "Nginx Full"
```

```bash
sudo ufw enable
```

Le port 8000 reste fermé : l'API n'est joignable qu'à travers Nginx.

### B.8 Vérifier le déploiement

Depuis votre ordinateur :

```bash
curl -s https://detecteur.exemple.org/health
```

La réponse doit contenir `"statut":"ok"` et, dans `modeles`, les détecteurs `en` et `fr`. Ouvrir ensuite
https://detecteur.exemple.org dans un navigateur, analyser un texte, importer un document PDF et un document
Word, et télécharger un rapport. La documentation de l'API est à https://detecteur.exemple.org/docs.

### B.9 Mettre à jour le site

Après avoir poussé des modifications sur GitHub, sur le serveur :

```bash
sudo -u detecteur -H bash -c 'cd /opt/detecteur/app && git pull && git lfs pull && .venv/bin/pip install -r requirements.txt && cd frontend && npm ci && npm run build'
```

```bash
sudo systemctl restart detecteur
```

Le redémarrage recharge les modèles : le service est indisponible quelques secondes. L'interface est servie
avec des en-têtes de cache adaptés (la page est toujours revérifiée), les visiteurs voient donc directement la
nouvelle version.

### B.10 Variante : interface hébergée séparément

Par défaut, l'API sert l'interface : un seul serveur, une seule adresse, aucun réglage. Si vous voulez héberger
l'interface ailleurs (hébergement de pages statiques, autre domaine), il faut :

1. compiler l'interface en lui indiquant l'adresse publique de l'API :

   ```bash
   cd frontend && VITE_API_URL=https://api.exemple.org npm run build
   ```

   puis publier le contenu de `frontend/dist/` sur l'hébergement statique ;

2. autoriser l'adresse de l'interface à appeler l'API (CORS), dans le service systemd :

   ```ini
   Environment=CORS_ORIGINES=https://interface.exemple.org
   ```

   (plusieurs adresses : les séparer par des virgules, sans espace), puis `sudo systemctl daemon-reload` et
   `sudo systemctl restart detecteur`.

Attention : l'API envoie une politique de sécurité (`Content-Security-Policy`) prévue pour une interface servie
par elle-même. Elle ne gêne pas une interface hébergée sur un autre domaine, qui applique sa propre politique.

### B.11 Variante : plateforme d'hébergement (PaaS)

Le détecteur peut aussi tourner sur une plateforme qui exécute des applications Python (Render, Railway, Fly.io,
Koyeb, Google Cloud Run...). Les réglages à reporter dans l'interface de la plateforme :

| Réglage | Valeur |
|---|---|
| Version de Python | 3.12 ou plus récente |
| Commande de construction | `pip install -r requirements.txt && cd frontend && npm ci && npm run build` |
| Commande de démarrage | `python -m uvicorn api.main:app --host 0.0.0.0 --port $PORT --proxy-headers` |
| Mémoire | 1 Go au minimum (2 Go conseillés) |
| Vérification de santé | `/health` |

Limites à connaître :

- l'environnement de construction doit disposer de Node.js 18 ou plus récent ; sinon, compiler l'interface sur
  votre machine et publier `frontend/dist/` autrement (par exemple en le versionnant dans une branche dédiée) ;
- `pdftotext` et LibreOffice ne sont en général pas installés : les PDF sont alors lus par `pypdf` (moins
  précis) et les formats `.doc`, `.odt`, `.rtf` ne sont pas acceptés. Pour en disposer, il faut une plateforme
  qui permet d'installer des paquets système (image Docker personnalisée, par exemple) ;
- certaines plateformes ne récupèrent pas les fichiers Git LFS : ce n'est pas un problème, l'API n'en a pas
  besoin ;
- les offres gratuites mettent souvent l'application en veille : le premier appel après une pause attend le
  redémarrage et le chargement des modèles.

### B.12 Sécurité et limites

- **Pas d'authentification.** Toute personne qui connaît l'adresse peut utiliser le détecteur. Pour réserver
  l'accès, ajouter une authentification dans Nginx (`auth_basic`, avec un fichier créé par `htpasswd` du paquet
  `apache2-utils`) ou n'ouvrir le serveur qu'à un réseau interne.
- **Les documents ne sont pas conservés** : un fichier envoyé est écrit dans un dossier temporaire le temps de la
  lecture, puis supprimé.
- **Protections déjà intégrées à l'API** : taille maximale des requêtes, nombre maximal de textes par lot,
  en-têtes de sécurité (`Content-Security-Policy`, `X-Frame-Options`, `X-Content-Type-Options`,
  `Referrer-Policy`).
- **Limiter le nombre de requêtes** (facultatif, contre les abus) : dans Nginx, ajouter
  `limit_req_zone $binary_remote_addr zone=detecteur:10m rate=5r/s;` dans le bloc `http` de
  `/etc/nginx/nginx.conf`, et `limit_req zone=detecteur burst=20 nodelay;` dans le bloc `location /`.
- **Mises à jour du système** : `sudo apt install unattended-upgrades` applique automatiquement les correctifs
  de sécurité d'Ubuntu.
- **Rappel sur les résultats** : le détecteur donne une probabilité, pas une preuve. Un résultat « IA » doit
  être vérifié par un humain avant toute décision concernant un étudiant.

---

## Variables d'environnement

L'API se règle par variables d'environnement (lues dans `api/config.py`). Toutes ont une valeur par défaut :
aucune n'est obligatoire.

| Variable | Valeur par défaut | Rôle |
|---|---|---|
| `DETECTEUR_MODELE` | `models/detecteur_final.joblib` | chemin du détecteur anglais |
| `DETECTEUR_MODELE_FR` | `models/detecteur_fr.joblib` | chemin du détecteur français (facultatif) |
| `CORS_ORIGINES` | `http://localhost:5173,http://127.0.0.1:5173` | adresses autorisées à appeler l'API depuis un navigateur, séparées par des virgules ; utile seulement si l'interface est servie par une autre adresse que l'API (B.10) |
| `MAX_CARACTERES` | `20000` | longueur maximale d'un texte (environ 3 500 mots) ; au-delà, l'API refuse le texte ou découpe le document en sections |
| `MAX_TEXTES_LOT` | `100` | nombre maximal de textes par lot, et de sections analysées dans un document |
| `MAX_OCTETS` | `6 × MAX_TEXTES_LOT × MAX_CARACTERES` (12 Mo) | taille maximale d'une requête ; si vous l'augmentez, augmentez aussi `client_max_body_size` dans Nginx |
| `FRONTEND_DIST` | `frontend/dist` | dossier de l'interface compilée servie par l'API |

Variables lues par d'autres outils :

| Variable | Lue par | Rôle |
|---|---|---|
| `API_PORT` | `lancer.sh`, `frontend/vite.config.js` | port de l'API (défaut 8000) |
| `VITE_PORT` | `lancer.sh` | port de l'interface en mode développement (défaut 5173) |
| `VITE_API_URL` | compilation de l'interface | adresse de l'API appelée par l'interface (défaut `/api`, c'est-à-dire le même serveur) |

Exemple en local :

```bash
MAX_TEXTES_LOT=50 .venv/bin/python -m uvicorn api.main:app --port 8000
```

Sur un serveur, ajouter une ligne `Environment=NOM=valeur` par variable dans le fichier de service systemd (B.4).

---

## Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| `lancer.sh` : « Environnement Python absent » | `.venv/` n'existe pas, ou n'est pas à la racine du dépôt | refaire l'étape A.4 depuis la racine du dépôt |
| `lancer.sh` : « Modèle absent » | `models/detecteur_final.joblib` manque | vérifier le clone (`git status`, `ls models/`) ; à défaut, le régénérer (A.8) |
| `lancer.sh` : « npm introuvable » | Node.js n'est pas installé | `sudo apt install nodejs npm` (A.2) |
| `lancer.sh` : « Le port 8000 est déjà utilisé » | une autre API ou un autre programme tourne | arrêter le processus indiqué (`kill <numéro>`) ou changer de port (`API_PORT=8001 ./lancer.sh`) |
| `./lancer.sh: Permission non accordée` | le fichier a perdu son droit d'exécution | `chmod +x lancer.sh`, ou `bash lancer.sh` |
| `pip install` échoue sur une version introuvable | Python trop ancien (avant 3.12) | installer Python 3.12 ou plus récent (A.2) et recréer `.venv` |
| Au chargement d'un modèle : `ModuleNotFoundError: No module named 'detector'` | le code charge un modèle sans avoir ajouté `src/` au chemin Python | lancer l'API depuis la racine du dépôt ; dans un script : `sys.path.insert(0, "src")` avant `joblib.load` |
| Avertissement `InconsistentVersionWarning` ou erreur au chargement d'un modèle | version de scikit-learn, LightGBM ou CatBoost différente de celle de `requirements.txt` | `.venv/bin/pip install -r requirements.txt` pour revenir aux versions figées |
| Au chargement de `detecteur_complet.joblib` ou `detecteur_rapide.joblib` : `KeyError: 118` ou autre erreur de lecture | le fichier est un pointeur Git LFS de quelques octets, pas le vrai modèle | `git lfs install` puis `git lfs pull` (A.3) |
| `npm run build` échoue (erreur de syntaxe, `crypto`, version) | Node.js trop ancien | installer Node.js 18 ou plus récent (A.2) |
| La page d'accueil répond `{"detail":"Not Found"}` | l'interface n'a pas été compilée | `cd frontend && npm ci && npm run build`, puis redémarrer l'API |
| `/health` répond `"statut": "modele_absent"` | le détecteur anglais n'a pas été trouvé | vérifier le chemin (`DETECTEUR_MODELE`) et les journaux de l'API |
| Un texte français est analysé par le détecteur anglais | `models/detecteur_fr.joblib` manque | le remettre en place et redémarrer l'API |
| Les `.doc`, `.odt` ou `.rtf` sont refusés | LibreOffice n'est pas installé | `sudo apt install libreoffice-writer-nogui` |
| Texte d'un PDF avec des mots coupés ou collés | `pdftotext` n'est pas installé, `pypdf` sert de secours | `sudo apt install poppler-utils` |
| Un PDF ne donne aucun texte | PDF scanné (images) | installer l'OCR (A.2, facultatif) |
| En ligne : erreur `413 Request Entity Too Large` | limite de Nginx trop basse | augmenter `client_max_body_size` (B.5) |
| En ligne : erreur `504 Gateway Timeout` sur un long document | délai de Nginx trop court | augmenter `proxy_read_timeout` (B.5) |
| En ligne : erreur `502 Bad Gateway` | l'API ne tourne pas | `sudo systemctl status detecteur` et `sudo journalctl -u detecteur -n 50` |
| Le serveur manque de mémoire, l'API est tuée | trop de processus pour la mémoire disponible | réduire `--workers`, ou prendre un serveur avec plus de mémoire |
| L'interface d'un autre domaine reçoit une erreur CORS | son adresse n'est pas autorisée | ajouter son adresse à `CORS_ORIGINES` (B.10) |
| Réentraînement : `FileNotFoundError` sur `train_v2_drcat_02.csv` | le corpus manque dans `data/raw/` | vérifier que `data/raw/train_v2_drcat_02.csv.gz` est présent (`git status`) |
| Réentraînement interrompu (« Processus arrêté », `Killed`) | mémoire insuffisante | utiliser le profil `rapide`, fermer les autres programmes, ou une machine de 8 Go |
