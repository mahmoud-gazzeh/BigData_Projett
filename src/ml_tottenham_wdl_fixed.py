from pyspark.sql import SparkSession, functions as F, Window
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

TEAM = "Tottenham"

HDFS_INPUT = "hdfs://namenode:8020/data/football/raw/matches/*.csv"
HDFS_MODEL_OUT = "hdfs://namenode:8020/data/football/models/tottenham_wdl_lr_allseasons_v2"

spark = SparkSession.builder.appName("Tottenham-ML-WDL-ALLSEASONS-V2").getOrCreate()

# Compat Spark 3 pour dates anciennes (jj/mm/aa)
spark.conf.set("spark.sql.legacy.timeParserPolicy", "LEGACY")

# -----------------------------
# 1) Lire les matchs (RAW)
# -----------------------------
df = (
    spark.read.option("header", True)
    .option("inferSchema", True)
    .csv(HDFS_INPUT)
)

# Vérifier colonnes minimales
required_cols = ["Date", "HomeTeam", "AwayTeam", "FTR", "B365H", "B365D", "B365A"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise Exception(f"Colonnes manquantes dans tes CSV: {missing}")

# -----------------------------
# 2) Normaliser noms d'équipes (IMPORTANT)
# -----------------------------
df = df.withColumn("HomeTeam", F.trim(F.col("HomeTeam")))
df = df.withColumn("AwayTeam", F.trim(F.col("AwayTeam")))

# Harmoniser Tottenham Hotspur -> Tottenham
df = df.withColumn("HomeTeam", F.regexp_replace(F.col("HomeTeam"), "Tottenham Hotspur", "Tottenham"))
df = df.withColumn("AwayTeam", F.regexp_replace(F.col("AwayTeam"), "Tottenham Hotspur", "Tottenham"))

# -----------------------------
# 3) Parsing date (robuste)
# -----------------------------
df = df.withColumn(
    "match_date",
    F.coalesce(
        F.to_date(F.col("Date"), "dd/MM/yyyy"),
        F.to_date(F.col("Date"), "d/M/yyyy"),
        F.to_date(F.col("Date"), "dd/MM/yy"),
        F.to_date(F.col("Date"), "d/M/yy"),
    ),
)

# Garder colonnes utiles
df = df.select("match_date", "HomeTeam", "AwayTeam", "FTR", "B365H", "B365D", "B365A")

# Drop si date/non parsée
df = df.na.drop(subset=["match_date", "HomeTeam", "AwayTeam", "FTR"])

# -----------------------------
# 4) match_id (pour joins)
# -----------------------------
df = df.withColumn(
    "match_id",
    F.concat_ws("_", F.col("match_date").cast("string"), F.col("HomeTeam"), F.col("AwayTeam")),
)

# -----------------------------
# 5) Dataset par équipe (2 lignes par match) -> forme équipe/adversaire
# -----------------------------
home = df.select(
    "match_id", "match_date",
    F.col("HomeTeam").alias("team"),
    F.col("AwayTeam").alias("opponent"),
    F.lit(1).alias("is_home_team"),
    F.col("FTR").alias("FTR")
)

away = df.select(
    "match_id", "match_date",
    F.col("AwayTeam").alias("team"),
    F.col("HomeTeam").alias("opponent"),
    F.lit(0).alias("is_home_team"),
    F.col("FTR").alias("FTR")
)

df_team = home.unionByName(away)

# Points de "team"
df_team = df_team.withColumn(
    "points",
    F.when((F.col("is_home_team") == 1) & (F.col("FTR") == "H"), 3)
     .when((F.col("is_home_team") == 0) & (F.col("FTR") == "A"), 3)
     .when(F.col("FTR") == "D", 1)
     .otherwise(0)
)

w_team = Window.partitionBy("team").orderBy("match_date").rowsBetween(-10, -1)

df_team = (
    df_team.withColumn("prev10_points_avg", F.avg("points").over(w_team))
           .withColumn("prev10_points_sum", F.sum("points").over(w_team))
           .fillna({"prev10_points_avg": 0.0, "prev10_points_sum": 0.0})
)

team_stats = df_team.select(
    "match_id", "team",
    F.col("prev10_points_avg").alias("team_prev10_points_avg"),
    F.col("prev10_points_sum").alias("team_prev10_points_sum")
)

opp_stats = team_stats.select(
    "match_id",
    F.col("team").alias("opponent"),
    F.col("team_prev10_points_avg").alias("opp_prev10_points_avg"),
    F.col("team_prev10_points_sum").alias("opp_prev10_points_sum"),
)

# -----------------------------
# 6) Filtrer Tottenham (ROBUSTE)
# -----------------------------
df_spurs = df.filter(F.col("HomeTeam").contains(TEAM) | F.col("AwayTeam").contains(TEAM))

# is_home Tottenham
df_spurs = df_spurs.withColumn("is_home", F.when(F.col("HomeTeam").contains(TEAM), 1).otherwise(0))

# opponent
df_spurs = df_spurs.withColumn(
    "opponent",
    F.when(F.col("HomeTeam").contains(TEAM), F.col("AwayTeam")).otherwise(F.col("HomeTeam"))
)

# Label Tottenham : 2=Win, 1=Draw, 0=Loss
df_spurs = df_spurs.withColumn(
    "label",
    F.when(F.col("FTR") == "D", 1)
     .when((F.col("FTR") == "H") & (F.col("HomeTeam").contains(TEAM)), 2)
     .when((F.col("FTR") == "A") & (F.col("AwayTeam").contains(TEAM)), 2)
     .otherwise(0)
)

# Odds (pré-match) adaptées à Tottenham
df_spurs = df_spurs.withColumn("odds_win",  F.when(F.col("is_home") == 1, F.col("B365H")).otherwise(F.col("B365A")))
df_spurs = df_spurs.withColumn("odds_draw", F.col("B365D"))
df_spurs = df_spurs.withColumn("odds_loss", F.when(F.col("is_home") == 1, F.col("B365A")).otherwise(F.col("B365H")))

# -----------------------------
# 7) Join forme Spurs + forme adversaire
# -----------------------------
spurs_form = team_stats.filter(F.col("team") == TEAM).select(
    "match_id",
    F.col("team_prev10_points_avg").alias("spurs_prev10_points_avg"),
    F.col("team_prev10_points_sum").alias("spurs_prev10_points_sum"),
)

df_spurs = df_spurs.join(spurs_form, on="match_id", how="left")
df_spurs = df_spurs.join(opp_stats, on=["match_id", "opponent"], how="left")

df_spurs = df_spurs.fillna({
    "spurs_prev10_points_avg": 0.0,
    "spurs_prev10_points_sum": 0.0,
    "opp_prev10_points_avg": 0.0,
    "opp_prev10_points_sum": 0.0
})

# Debug utile (tu peux le laisser)
print("Tottenham matches total =", df_spurs.count())

# -----------------------------
# 8) Saison (info) + dataset ML
# -----------------------------
df_spurs = df_spurs.withColumn("y", F.year("match_date"))
df_spurs = df_spurs.withColumn("m", F.month("match_date"))
df_spurs = df_spurs.withColumn("season_start", F.when(F.col("m") >= 8, F.col("y")).otherwise(F.col("y") - 1))
df_spurs = df_spurs.withColumn("season", F.concat_ws("-", F.col("season_start"), F.col("season_start") + 1))

features = [
    "is_home",
    "odds_win", "odds_draw", "odds_loss",
    "spurs_prev10_points_avg", "spurs_prev10_points_sum",
    "opp_prev10_points_avg", "opp_prev10_points_sum",
]

df_ml = df_spurs.select("season", "match_date", "label", *features).na.drop()

# -----------------------------
# 9) Split temporel robuste (pas basé sur string season)
# -----------------------------
train = df_ml.filter(F.col("match_date") < F.lit("2023-08-01"))
test  = df_ml.filter(F.col("match_date") >= F.lit("2023-08-01"))

print("Train count =", train.count())
print("Test count  =", test.count())

assembler = VectorAssembler(inputCols=features, outputCol="features")
train_v = assembler.transform(train)
test_v = assembler.transform(test)

# -----------------------------
# 10) Modèle (LogReg multinomial)
# -----------------------------
lr = LogisticRegression(maxIter=200, family="multinomial")
model = lr.fit(train_v)

pred = model.transform(test_v)

acc = MulticlassClassificationEvaluator(metricName="accuracy").evaluate(pred)
f1  = MulticlassClassificationEvaluator(metricName="f1").evaluate(pred)

print("ACCURACY =", acc)
print("F1 =", f1)

# -----------------------------
# 11) Sauvegarde modèle
# -----------------------------
model.write().overwrite().save(HDFS_MODEL_OUT)

spark.stop()
