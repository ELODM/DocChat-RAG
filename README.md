# DocChat RAG — Chatbot Intelligent sur Documents PDF

> **L'IA générative au service de l'analyse documentaire autonome et intuitive.**

![Banner](https://img.shields.io/badge/Status-Finalis%C3%A9-success?style=for-the-badge) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white) ![LangChain](https://img.shields.io/badge/LangChain-0.1.0-orange?style=for-the-badge) ![Streamlit](https://img.shields.io/badge/Streamlit-1.28-red?style=for-the-badge)

---

## 📖 Présentation Générale

### 🎯 Objectif du Projet
**DocChat RAG** est une solution d'intelligence artificielle conçue pour révolutionner l'interaction avec des documents techniques et administratifs. Elle permet aux utilisateurs d'interroger leurs fichiers PDF en langage naturel, obtenant des réponses précises, sourcées et contextuelles, sans avoir à parcourir manuellement des centaines de pages.

### 🧩 Problématique
Dans un contexte académique ou professionnel, la recherche d'information spécifique au sein de documents volumineux est une tâche chronophage et sujette à l'erreur humaine. Les méthodes de recherche par mots-clés traditionnelles manquent souvent de nuance et de compréhension sémantique.

### 🚀 Valeur Ajoutée
Ce projet combine la puissance des **Large Language Models (LLM)** avec la précision de la recherche vectorielle (**RAG - Retrieval-Augmented Generation**). Il offre une compréhension profonde du contenu, capable de synthétiser, d'expliquer et de localiser l'information instantanément, transformant ainsi des documents statiques en une base de connaissances interactive.

---

## ✨ Fonctionnalités Principales

L'application est structurée autour de modules clés garantissant performance et simplicité d'utilisation :

- 📂 **Ingestion de Documents** : Chargement fluide et sécurisé de fichiers PDF multiples via une interface Drag & Drop.
- 🔍 **Extraction Intelligente** : Analyse et découpage automatique du texte (chunking) optimisé pour le contexte sémantique.
- 🧠 **Indexation Vectorielle** : Conversion du texte en vecteurs mathématiques (embeddings) et stockage dans une base FAISS haute performance.
- 💬 **Assistant Conversationnel** : Chatbot interactif capable de maintenir le contexte d'une conversation (mémoire conversationnelle).
- cite **Citations de Sources** : Transparence totale avec affichage des segments de documents utilisés pour générer chaque réponse.

---

## 🏗️ Architecture Technique

Le projet repose sur une architecture modulaire séparant clairement l'interface utilisateur, la logique métier et le traitement des données.

```mermaid
graph TD
    User([Utilisateur]) <--> UI[Interface Streamlit]
    UI -->|Upload PDF| Loader[Chargeur PyPDF2]
    Loader -->|Texte Brut| Splitter[Découpeur de Texte]
    Splitter -->|Chunks| Embed[Modèle d'Embedding OpenAI]
    Embed -->|Vecteurs| VectorStore[(Base Vectorielle FAISS)]
    
    User <-->|Question| UI
    UI -->|Requête| Chain[Chaîne RAG LangChain]
    Chain -->|Recherche Sémantique| VectorStore
    VectorStore -->|Contexte Pertinent| Chain
    Chain -->|Contexte + Question| LLM[GPT-3.5 / GPT-4]
    LLM -->|Réponse Générée| UI
```

### Structure du Code
- `src/` : Contient toute la logique métier (chargement, vectorisation, chaîne de chat).
- `app.py` : Point d'entrée de l'application Streamlit.
- `config/` : Gestion centralisée des configurations et variables d'environnement.
- `data/` : Dossier de persistance locale pour les index vectoriels.

---

## 🛠️ Technologies & Outils

| Domaine | Technologies Utilisées | Usage Principal |
| :--- | :--- | :--- |
| **Langage** | ![Python](https://img.shields.io/badge/-Python-3776AB?style=flat&logo=python&logoColor=white) | Logique backend et data processing |
| **Framework LLM** | 🦜️🔗 **LangChain** | Orchestration de la chaîne RAG et gestion du contexte |
| **Interface** | 👑 **Streamlit** | Création de l'interface web interactive |
| **Base Vectorielle** | ⚡ **FAISS** (Facebook AI Similarity Search) | Indexation et recherche de similarité ultra-rapide |
| **IA & Embeddings** | 🤖 **OpenAI API** | Modèles GPT-3.5/4 et text-embedding-ada-002 |
| **Traitement PDF** | 📄 **PyPDF2** | Extraction fiable du texte depuis les fichiers PDF |
| **Déploiement** | 🐳 **Docker** | Conteneurisation pour une portabilité maximale |

---

## 📊 État d'Avancement du Projet

| Module | Statut | Note |
| :--- | :---: | :--- |
| **Interface Utilisateur** | ✅ Finalisé | Design épuré et responsive |
| **Pipeline d'Ingestion** | ✅ Finalisé | Support multi-fichiers robuste |
| **Moteur RAG** | ✅ Finalisé | Récupération précise et contextuelle |
| **Citabilité des Sources** | ✅ Finalisé | Affichage clair des sources |
| **Déploiement Docker** | ✅ Finalisé | Images optimisées et docker-compose prêt |
| **Support Multi-langue** | 🚧 En cours | Prévu pour la v2.0 |

**Maturité du projet** : 🟢 **Production Ready** (Prototype fonctionnel et stable)

---

## ⚙️ Installation & Exécution

### Prérequis
- Python 3.10 ou supérieur
- Une clé API OpenAI valide
- Docker (optionnel, pour l'exécution conteneurisée)

### Option 1 : Installation Locale (Recommandée pour le développement)

1. **Cloner le dépôt**
   ```bash
   git clone https://github.com/ELODM/DocChat-RAG.git
   cd DocChat-RAG
   ```

2. **Créer un environnement virtuel**
   ```bash
   python -m venv venv
   # Activation :
   source venv/bin/activate  # macOS/Linux
   # .\venv\Scripts\activate # Windows
   ```

3. **Installer les dépendances**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configurer l'environnement**
   Renommez le fichier `.env.example` en `.env` et ajoutez votre clé API :
   ```env
   OPENAI_API_KEY=sk-votre-cle-api-ici
   ```

5. **Lancer l'application**
   ```bash
   streamlit run app.py
   ```

### Option 2 : Exécution avec Docker

Lancez l'application en une seule commande grâce à Docker Compose :

```bash
docker-compose up --build
```
L'application sera accessible sur `http://localhost:8501`.

---

## 💡 Utilisation

1.  **Démarrage** : Accédez à l'application via votre navigateur.
2.  **Chargement** : Utilisez la barre latérale pour uploader vos cours, rapports ou documents techniques (PDF).
3.  **Traitement** : Cliquez sur "Traiter les documents". L'IA indexe le contenu en quelques secondes.
4.  **Interaction** : Posez une question dans le chat (ex: *"Quelles sont les conclusions principales du rapport ?"*).
5.  **Analyse** : Consultez la réponse générée et vérifiez les sources citées pour valider l'information.

---

## ✅ Bonnes Pratiques & Choix Techniques

-   **Modularité** : Le choix de séparer la logique (loaders, vector store, chain) de l'interface permet une **maintenabilité** accrue et facilite les tests unitaires.
-   **Performance RAG** : L'utilisation de **FAISS** en local a été privilégiée pour sa rapidité d'exécution et sa faible empreinte mémoire, idéale pour des déploiements légers, comparativement à des solutions cloud comme Pinecone.
-   **Sécurité des Données** : Aucune donnée documentaire n'est stockée de manière permanente sur des serveurs tiers (hors traitement éphémère par l'API OpenAI), garantissant une confidentialité accrue.

---

## 🔮 Améliorations Futures (Roadmap)

-   [ ] **Support Multi-formats** : Ajout de la prise en charge des fichiers Word (.docx) et Text (.txt).
-   [ ] **Mode Local LLM** : Intégration de modèles open-source (Llama 2, Mistral) pour une exécution 100% hors ligne et privée via Ollama.
-   [ ] **Historique Persistant** : Sauvegarde des conversations dans une base de données SQLite.

---

## 👤 Auteur & Contact



-   **GitHub** : [github.com/ELODM](https://github.com/ELODM)
-   **LinkedIn** : [Salma El-Odmi](https://www.linkedin.com/in/salma-el-odmi/) 


---

