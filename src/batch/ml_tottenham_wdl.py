from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

spark = SparkSession.builder.appName("Tottenham-ML-WDL").getOrCreate()

# Lire les matchs
df = (
    spark.read.option("header", True)
    .option("inferSchema", True)
    .csv("hdfs:///data/football/raw/matches/*.csv")
)

# Filtrer Tottenham
df = df.filter(
    (F.col("HomeTeam") == "Tottenham") | (F.col("AwayTeam") == "Tottenham")
)

# Feature engineering
df = (
    df.withColumn("is_home", F.when(F.col("HomeTeam") == "Tottenham", 1).otherwise(0))
    .withColumn(
        "goals_for",
        F.when(F.col("HomeTeam") == "Tottenham", F.col("FTHG")).otherwise(F.col("FTAG"))
    )
    .withColumn(
        "goals_against",
        F.when(F.col("HomeTeam") == "Tottenham", F.col("FTAG")).otherwise(F.col("FTHG"))
    )
)

# Label W/D/L
df = df.withColumn(
    "label",
    F.when(F.col("goals_for") > F.col("goals_against"), 2)
     .when(F.col("goals_for") == F.col("goals_against"), 1)
     .otherwise(0)
)

# Vector ML
assembler = VectorAssembler(
    inputCols=["is_home", "goals_for", "goals_against"],
    outputCol="features"
)

data = assembler.transform(df).select("features", "label")

# Split
train, test = data.randomSplit([0.8, 0.2], seed=42)

# Model
lr = LogisticRegression(maxIter=20)
model = lr.fit(train)

# Evaluation
pred = model.transform(test)
evaluator = MulticlassClassificationEvaluator(metricName="accuracy")
acc = evaluator.evaluate(pred)

print("MODEL ACCURACY =", acc)

# Save model
model.write().overwrite().save("hdfs:///data/football/models/tottenham_wdl_lr")

spark.stop()
