import org.apache.spark.sql.functions._
import org.apache.spark.graphx._
import org.apache.spark.rdd.RDD

// 1) Lire les matchs depuis HDFS
val matches = spark.read
  .option("header","true")
  .option("inferSchema","true")
  .csv("hdfs://namenode:8020/data/football/raw/matches/*.csv")
  .select("HomeTeam","AwayTeam","FTHG","FTAG","FTR")
  .na.drop()

// 2) Créer la liste unique des équipes (vertices)
val teams = matches.select(col("HomeTeam").as("team"))
  .union(matches.select(col("AwayTeam").as("team")))
  .distinct()

// attribuer un ID numérique à chaque équipe
val teamsWithId = teams.rdd.zipWithUniqueId().map { case (row, id) =>
  (id, row.getString(0))
}.toDF("id","team")

// 3) Construire les arêtes (edges) : Home -> Away
// poids = 3 si Home gagne, 1 si nul, 0 si perd (du point de vue Home)
val edgesDF = matches
  .join(teamsWithId.withColumnRenamed("id","src").withColumnRenamed("team","HomeTeam"), Seq("HomeTeam"))
  .join(teamsWithId.withColumnRenamed("id","dst").withColumnRenamed("team","AwayTeam"), Seq("AwayTeam"))
  .withColumn("points_home",
    when(col("FTR")==="H", 3).when(col("FTR")==="D", 1).otherwise(0)
  )
  .select("src","dst","points_home")

// convertir en RDD GraphX
val vertices: RDD[(VertexId, String)] =
  teamsWithId.rdd.map(r => (r.getAs[Long]("id"), r.getAs[String]("team")))

val edges: RDD[Edge[Int]] =
  edgesDF.rdd.map(r => Edge(r.getAs[Long]("src"), r.getAs[Long]("dst"), r.getAs[Int]("points_home")))

val graph = Graph(vertices, edges)

// 4) Mesures Graph : PageRank + degrés
val pr = graph.pageRank(0.0001).vertices.toDF("id","pagerank")
val indeg = graph.inDegrees.toDF("id","inDegree")
val outdeg = graph.outDegrees.toDF("id","outDegree")

val ranked = teamsWithId
  .join(pr, Seq("id"), "left")
  .join(indeg, Seq("id"), "left")
  .join(outdeg, Seq("id"), "left")
  .na.fill(0, Seq("pagerank","inDegree","outDegree"))
  .orderBy(col("pagerank").desc)

// 5) Sauvegarder résultat en Parquet dans HDFS
ranked.coalesce(1).write.mode("overwrite")
  .parquet("hdfs://namenode:8020/data/football/graph/teams_pagerank")

// 6) Sous-graphe Tottenham : ses voisins (adversaires)
val spursId = teamsWithId.filter(col("team")==="Tottenham").select("id").collect()(0).getLong(0)

val opponents = edgesDF
  .filter(col("src")===lit(spursId) || col("dst")===lit(spursId))
  .join(teamsWithId.withColumnRenamed("id","src").withColumnRenamed("team","srcTeam"), Seq("src"))
  .join(teamsWithId.withColumnRenamed("id","dst").withColumnRenamed("team","dstTeam"), Seq("dst"))
  .groupBy("srcTeam","dstTeam")
  .agg(sum("points_home").alias("sum_points_home"))
  .orderBy(col("sum_points_home").desc)

opponents.coalesce(1).write.mode("overwrite")
  .parquet("hdfs://namenode:8020/data/football/graph/tottenham_neighbors")

println("GRAPHX DONE: saved pagerank + tottenham neighbors to HDFS")
System.exit(0)
