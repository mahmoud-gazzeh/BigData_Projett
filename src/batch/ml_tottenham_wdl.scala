from pyspark.sql import SparkSession, functions as F, Window
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

TEAM = "Tottenham"

spark = SparkSession.builder.appName("Tottenham-ML-WDL-FIXED").getOrCreate()

# 1) Lire les matchs (RAW)
df = (
    spark.read.option("header", True)
    .option("inferSchema", True)
    .csv("hdfs:///data/football/raw/matches/*.csv")
)

# 2) Parsing date + colonnes utiles
df = df.withColumn("match_date", F.to_date(F.col("Date"), "dd/MM/yyyy"))

needed = ["match_date", "HomeTeam", "AwayTeam", "FTR", "B365H", "B365D", "B365A"]
for c in needed:
    if c not in df.columns:
        raise Exception(f"Colonne manquante dans le CSV: {c}")

df = df.select(*needed)

# 3) Filtrer seulement les matchs de Tottenham
df = df.filter((F.col("HomeTeam") == TEAM) | (F.col("AwayTeam") == TEAM))

# 4) is_home + label (W/D/L vu côté Tottenham)
df = df.withColumn("is_home", F.when(F.col("HomeTeam") == TEAM, F.lit(1)).otherwise(F.lit(0)))

# Label W/D/L (2=Win, 1=Draw, 0=Loss) côté Tottenham
df = df.withColumn(
    "label",
    F.when((F.col("FTR") == "D"), F.lit(1))
     .when((F.col("FTR") == "H") & (F.col("HomeTeam") == TEAM), F.lit(2))
     .when((F.col("FTR") == "A") & (F.col("AwayTeam") == TEAM), F.lit(2))
     .otherwise(F.lit(0))
)

# 5) Créer une colonne "points du match" (pour construire la forme récente)
df = df.withColumn(
    "points",
    F.when(F.col("label") == 2, F.lit(3))
     .when(F.col("label") == 1, F.lit(1))
     .otherwise(F.lit(0))
)

# 6) Features bookmakers adaptées à Tottenham (avant match)
# Bet365 : B365H = odds home win, B365A = odds away win, B365D = odds draw
# Donc si Tottenham est home : win=B365H, loss=B365A
# Si Tottenham est away : win=B365A, loss=B365H
df = df.withColumn("odds_win", F.when(F.col("is_home") == 1, F.col("B365H")).otherwise(F.col("B365A")))
df = df.withColumn("odds_draw", F.col("B365D"))
df = df.withColumn("odds_loss", F.when(F.col("is_home") == 1, F.col("B365A")).otherwise(F.col("B365H")))

# 7) Construire la "forme récente" : moyenne sur les 5 matchs PRECEDENTS
# Important : on exclut le match courant => rowsBetween(-5, -1)
w_prev5 = Window.orderBy(F.col("match_date")).rowsBetween(-5, -1)

df = df.withColumn("prev5_points_avg", F.avg("points").over(w_prev5))
df = df.withColumn("prev5_points_sum", F.sum("points").over(w_prev5))

# (Optionnel mais utile) : rolling W/D/L counts (précédents 5 matchs)
df = df.withColumn("prev5_wins", F.sum(F.when(F.col("label") == 2, 1).otherwise(0)).over(w_prev5))
df = df.withColumn("prev5_draws", F.sum(F.when(F.col("label") == 1, 1).otherwise(0)).over(w_prev5))
df = df.withColumn("prev5_losses", F.sum(F.when(F.col("label") == 0, 1).otherwise(0)).over(w_prev5))

# 8) Gérer les nulls au début (les 5 premiers matchs n’ont pas d’historique)
fill_defaults = {
    "prev5_points_avg": 0.0,
    "prev5_points_sum": 0.0,
    "prev5_wins": 0.0,
    "prev5_draws": 0.0,
    "prev5_losses": 0.0
}
df = df.fillna(fill_defaults)

# 9) Construire la saison (pour split temps : 2022-23 train, 2023-24 test)
# Règle simple : saison_start = year si mois>=8 sinon year-1
df = df.withColumn("y", F.year("match_date"))
df = df.withColumn("m", F.month("match_date"))
df = df.withColumn("season_start", F.when(F.col("m") >= 8, F.col("y")).otherwise(F.col("y") - 1))
df = df.withColumn("season", F.concat_ws("-", F.col("season_start"), (F.col("season_start") + 1)))

# Garder uniquement 2022-23 et 2023-24 (comme tes fichiers)
df = df.filter(F.col("season").isin("2022-2023", "2023-2024"))

# 10) Dataset final (features AVANT match uniquement)
feature_cols = [
    "is_home",
    "odds_win", "odds_draw", "odds_loss",
    "prev5_points_avg", "prev5_points_sum",
    "prev5_wins", "prev5_draws", "prev5_losses"
]

df_ml = df.select("match_date", "season", "label", *feature_cols).na.drop()

# 11) Split temporel
train = df_ml.filter(F.col("season") == "2022-2023")
test  = df_ml.filter(F.col("season") == "2023-2024")

print("Train count =", train.count())
print("Test count  =", test.count())

# 12) Assembler -> Model
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
train_v = assembler.transform(train)
test_v = assembler.transform(test)

lr = LogisticRegression(maxIter=100, family="multinomial")
model = lr.fit(train_v)

# 13) Évaluation
pred = model.transform(test_v)

acc_eval = MulticlassClassificationEvaluator(metricName="accuracy")
f1_eval  = MulticlassClassificationEvaluator(metricName="f1")

acc = acc_eval.evaluate(pred)
f1 = f1_eval.evaluate(pred)

print("ACCURACY =", acc)
print("F1 =", f1)

# 14) Sauvegarde (nouveau chemin pour ne pas écraser l'ancien)
model.write().overwrite().save("hdfs:///data/football/models/tottenham_wdl_lr_fixed")

spark.stop()
