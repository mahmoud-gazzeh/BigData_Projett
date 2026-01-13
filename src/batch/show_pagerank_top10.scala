cat > /app/src/batch/graphx_teams_pagerank_winner_loser_winner_loser.scala <<'EOF'
import org.apache.spark.sql.functions._
import org.apache.spark.graphx._
import org.apache.spark.rdd.RDD

// 1) Lire tous les matchs
val input = "hdfs://namenode:8020/data/football/raw/matches/*.csv"

val df = spark.read
  .option("header","true")
  .option("inferSchema","true")
  .csv(input)
  .select("HomeTeam","AwayTeam","FTR")
  .na.drop()

// 2) Construire les arêtes winner -> loser (on ignore les draws)
val wl = df
  .filter(col("FTR").isin("H","A"))
  .withColumn("winner", when(col("FTR")==="H", col("HomeTeam")).otherwise(col("AwayTeam")))
  .withColumn("loser",  when(col("FTR")==="H", col("AwayTeam")).otherwise(col("HomeTeam")))
  .select("winner","loser")

// 3) Construire la liste des équipes (sommets)
val teams = wl.select(col("winner").alias("team"))
  .union(wl.select(col("loser").alias("team")))
  .distinct()

// VertexId assignment
val vertices: RDD[(VertexId, String)] =
  teams.rdd.map(_.getString(0)).zipWithUniqueId().map{ case (name, id) => (id, name) }

// Map name -> id (driver)
val nameToId = vertices.map{ case (id, name) => (name, id) }.collectAsMap()
val bc = sc.broadcast(nameToId)

// 4) Arêtes (une arête par match : winner -> loser)
val edges: RDD[Edge[Int]] = wl.rdd.map { r =>
  val w = r.getString(0)
  val l = r.getString(1)
  Edge(bc.value(w), bc.value(l), 1)
}

// 5) Graph + PageRank
val g = Graph(vertices, edges)

// PageRank
val pr = g.pageRank(0.0001).vertices // (id, rank)

// Degrés
val inDeg  = g.inDegrees
val outDeg = g.outDegrees

// 6) Résultat DataFrame
val prDF = pr.toDF("id","pagerank")
val vDF  = vertices.toDF("id","team")
val inDF  = inDeg.toDF("id","inDegree")
val outDF = outDeg.toDF("id","outDegree")

val result = vDF
  .join(prDF, Seq("id"), "left")
  .join(inDF, Seq("id"), "left")
  .join(outDF, Seq("id"), "left")
  .na.fill(0, Seq("pagerank","inDegree","outDegree"))
  .select("team","pagerank","inDegree","outDegree")
  .orderBy(desc("pagerank"))

val outPath = "hdfs://namenode:8020/data/football/graph/teams_pagerank_winner_loser_winner_loser_winner_loser"
result.write.mode("overwrite").parquet(outPath)

println(s"✅ Winner->Loser PageRank saved to: $outPath")
EOF
