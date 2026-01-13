from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("Tottenham-KPI-SQL").getOrCreate()

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("hdfs:///data/football/raw/matches/*.csv")
)

base = df.select(
    F.col("Date"),
    F.col("HomeTeam"),
    F.col("AwayTeam"),
    F.col("FTHG").cast("int").alias("home_goals"),
    F.col("FTAG").cast("int").alias("away_goals"),
    F.col("FTR").alias("result")
)

spurs = base.filter(
    (F.col("HomeTeam") == "Tottenham") | (F.col("AwayTeam") == "Tottenham")
)

spurs_kpi = (
    spurs
    .withColumn("spurs_home", F.when(F.col("HomeTeam") == "Tottenham", 1).otherwise(0))
    .withColumn(
        "spurs_goals",
        F.when(F.col("HomeTeam") == "Tottenham", F.col("home_goals"))
         .otherwise(F.col("away_goals"))
    )
    .withColumn(
        "conceded_goals",
        F.when(F.col("HomeTeam") == "Tottenham", F.col("away_goals"))
         .otherwise(F.col("home_goals"))
    )
    .withColumn(
        "spurs_result",
        F.when((F.col("HomeTeam") == "Tottenham") & (F.col("result") == "H"), "W")
         .when((F.col("AwayTeam") == "Tottenham") & (F.col("result") == "A"), "W")
         .when(F.col("result") == "D", "D")
         .otherwise("L")
    )
)

kpi_summary = (
    spurs_kpi.groupBy("spurs_home")
    .agg(
        F.count("*").alias("matches"),
        F.sum(F.when(F.col("spurs_result") == "W", 1).otherwise(0)).alias("wins"),
        F.sum(F.when(F.col("spurs_result") == "D", 1).otherwise(0)).alias("draws"),
        F.sum(F.when(F.col("spurs_result") == "L", 1).otherwise(0)).alias("losses"),
        F.round(F.avg("spurs_goals"), 3).alias("avg_scored"),
        F.round(F.avg("conceded_goals"), 3).alias("avg_conceded")
    )
    .withColumn(
        "home_or_away",
        F.when(F.col("spurs_home") == 1, "HOME").otherwise("AWAY")
    )
    .select(
        "home_or_away",
        "matches",
        "wins",
        "draws",
        "losses",
        "avg_scored",
        "avg_conceded"
    )
)

out_path = "hdfs:///data/football/curated/tottenham_kpi_summary"
kpi_summary.coalesce(1).write.mode("overwrite").parquet(out_path)

spark.stop()
