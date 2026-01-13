import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.sql.DataFrame

// ---------------------------
// 1) Schema
// ---------------------------
val schema = StructType(Seq(
  StructField("Div", StringType, true),
  StructField("Date", StringType, true),
  StructField("Time", StringType, true),
  StructField("HomeTeam", StringType, true),
  StructField("AwayTeam", StringType, true),
  StructField("FTHG", IntegerType, true),
  StructField("FTAG", IntegerType, true),
  StructField("FTR", StringType, true)
))

// ---------------------------
// 2) Source streaming (HDFS incoming)
// ---------------------------
val stream = spark.readStream
  .option("header", "true")
  .schema(schema)
  .option("maxFilesPerTrigger", 1)
  .csv("hdfs://namenode:8020/data/football/streaming/incoming")

// ---------------------------
// 3) Tottenham filter + features
// ---------------------------
val spurs = stream
  .filter(col("HomeTeam") === "Tottenham" || col("AwayTeam") === "Tottenham")
  .withColumn("is_home", when(col("HomeTeam") === "Tottenham", 1).otherwise(0))
  .withColumn("goals_for", when(col("HomeTeam") === "Tottenham", col("FTHG")).otherwise(col("FTAG")))
  .withColumn("goals_against", when(col("HomeTeam") === "Tottenham", col("FTAG")).otherwise(col("FTHG")))
  .withColumn("points",
    when(col("goals_for") > col("goals_against"), 3)
      .when(col("goals_for") === col("goals_against"), 1)
      .otherwise(0)
  )

val kpi = spurs.groupBy(col("is_home"))
  .agg(
    count(lit(1)).alias("matches"),
    sum(col("points")).alias("points"),
    sum(col("goals_for")).alias("goals_for"),
    sum(col("goals_against")).alias("goals_against")
  )
  .withColumn("home_or_away", when(col("is_home") === 1, "HOME").otherwise("AWAY"))
  .select("home_or_away","matches","points","goals_for","goals_against")

// ---------------------------
// 4) JDBC config Postgres
// ---------------------------
val jdbcUrl = "jdbc:postgresql://postgres:5432/football"
val jdbcProps = new java.util.Properties()
jdbcProps.setProperty("user", "football")
jdbcProps.setProperty("password", "football")
jdbcProps.setProperty("driver", "org.postgresql.Driver")

// ---------------------------
// 5) WriteStream: HDFS snapshot + Postgres append
// ---------------------------
val q = kpi.writeStream
  .outputMode("update")
  .foreachBatch { (batchDF: DataFrame, batchId: Long) =>

    // A) HDFS snapshot (comme avant)
    batchDF
      .coalesce(1)
      .write
      .mode("overwrite")
      .parquet("hdfs://namenode:8020/data/football/streaming/tottenham_kpi_snapshot")

    // B) Postgres append (pour Grafana)
    // - On ajoute ts pour avoir un axe temps dans Grafana
    val out = batchDF.withColumn("ts", current_timestamp())
      .select(
        col("ts"),
        col("home_or_away"),
        col("matches").cast("int"),
        col("points").cast("int"),
        col("goals_for").cast("int"),
        col("goals_against").cast("int")
      )

    out.write
      .mode("append")
      .jdbc(jdbcUrl, "tottenham_kpi_stream", jdbcProps)
  }
  .option("checkpointLocation", "hdfs://namenode:8020/data/football/streaming/_checkpoints/tottenham_kpi")
  .start()

println("STREAMING STARTED. Drop files into HDFS: hdfs:///data/football/streaming/incoming")
q.awaitTermination()
