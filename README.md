# Football Big Data Project – Tottenham Hotspur

## Objectif du projet
Ce projet Big Data a pour objectif d’analyser et de prédire les performances du club **Tottenham Hotspur** à partir de données de matchs de football.  
Il combine le traitement **batch**, le **machine learning**, le **streaming de données** et la **visualisation** des résultats.

---

## Technologies utilisées
- Docker & Docker Compose
- Hadoop HDFS
- Apache Spark
  - Spark SQL
  - Spark MLlib
  - Spark Structured Streaming
- PostgreSQL
- Grafana

---

## Architecture générale

CSV (matchs)  
→ HDFS  
→ Spark (Batch / ML / Streaming)  
→ PostgreSQL  
→ Grafana  

---

## Données
Les données sont des fichiers CSV contenant les matchs de Premier League :
- équipes (Home / Away)
- scores
- résultats
- saisons

Les fichiers sont stockés dans **HDFS** et utilisés pour :
- l’analyse batch
- l’entraînement du modèle ML
- le streaming de données

---

## Traitement Batch
Spark est utilisé en mode batch pour :
- lire les données depuis HDFS
- filtrer les matchs de Tottenham
- calculer des indicateurs de performance (KPI)

---

## Machine Learning (Spark MLlib)
Un modèle de classification est implémenté avec **Spark MLlib**.

### Objectif
Prédire le résultat d’un match de Tottenham :
- Win (victoire)
- Draw (match nul)
- Loss (défaite)

### Résultat
- Accuracy obtenue : **≈ 0.66**

Ce score est cohérent avec la nature aléatoire des matchs de football et le nombre limité de variables utilisées.  
Le modèle est exécuté en **batch**.

---

## Streaming (Spark Structured Streaming)
Un pipeline de streaming est utilisé pour simuler un flux de données en temps réel.

### Fonctionnement
- Les fichiers CSV sont ajoutés progressivement dans HDFS (`incoming`)
- Chaque fichier déclenche un micro-batch Spark
- Spark calcule des KPI pour Tottenham (HOME / AWAY)
- Les résultats sont stockés dans PostgreSQL

---

## Base de données (PostgreSQL)
PostgreSQL est utilisée pour stocker :
- les résultats du streaming
- les KPI calculés par Spark

Elle sert d’interface entre Spark et Grafana.

---

## Visualisation (Grafana)
Grafana est connecté à PostgreSQL afin de :
- afficher les KPI calculés par Spark Streaming
- visualiser les résultats en temps réel
- suivre l’évolution des métriques

Grafana n’est pas directement connecté à Spark ou MLlib.

---

## Commandes pour lancer le projet

### Prérequis
- Docker
- Docker Compose
- Git

### Cloner le projet
```bash
git clone https://github.com/TON_USERNAME/football-bigdata.git
cd football-bigdata
# ===============================
# FOOTBALL BIG DATA PROJECT
# COMMANDES FINALES
# ===============================

# 1. Lancer toute l’infrastructure
docker compose up -d

# 2. Vérifier les services
docker compose ps

# 3. Créer les dossiers HDFS
docker exec -it namenode bash -lc "/opt/hadoop*/bin/hdfs dfs -mkdir -p \
/data/football/raw \
/data/football/streaming/incoming \
/data/football/streaming/_checkpoints \
/data/football/streaming/tottenham_kpi_snapshot"

# 4. Copier les fichiers CSV dans le conteneur NameNode
docker cp ./data/. namenode:/tmp/

# 5. Charger les données batch dans HDFS
docker exec -it namenode bash -lc "/opt/hadoop*/bin/hdfs dfs -put -f /tmp/*.csv /data/football/raw"

# 6. Lancer le job Spark Batch (KPI)
docker exec -it spark-client bash -lc "spark-submit --master yarn /app/src/kpi_tottenham.py"

# 7. Lancer le modèle Machine Learning (Spark MLlib)
docker exec -it spark-client bash -lc "spark-submit --master yarn /app/src/ml_tottenham_wdl.py"

# 8. Lancer le streaming Spark
docker exec -it spark-client bash -lc "/spark/bin/spark-shell --master yarn -i /app/src/batch/streaming_tottenham.scala"

# 9. Simuler l’arrivée de données en streaming
docker exec -it namenode bash -lc "/opt/hadoop*/bin/hdfs dfs -put -f /tmp/E0.csv /data/football/streaming/incoming/test_stream.csv"

# 10. Vérifier les fichiers streaming
docker exec -it namenode bash -lc "/opt/hadoop*/bin/hdfs dfs -ls /data/football/streaming/incoming"

# 11. Accéder à PostgreSQL
docker exec -it postgres psql -U football -d football

# 12. Vérifier les résultats du streaming
SELECT * FROM tottenham_kpi_stream ORDER BY ts DESC;

# 13. Requête Grafana (Time Series)
SELECT
  ts AS "time",
  points,
  home_or_away AS metric
FROM tottenham_kpi_stream
WHERE $__timeFilter(ts)
ORDER BY ts;

# 14. Requête Grafana (un seul point – dernière valeur)
SELECT
  ts AS "time",
  points
FROM tottenham_kpi_stream
ORDER BY ts DESC
LIMIT 1;

# 15. Arrêter l’infrastructure
docker compose down
