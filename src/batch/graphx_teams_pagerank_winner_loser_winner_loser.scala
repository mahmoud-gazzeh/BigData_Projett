
cat > /app/src/batch/show_pagerank_top10.scala <<'EOF'
import org.apache.spark.sql.functions._

val path = "hdfs://namenode:8020/data/football/graph/teams_pagerank_winner_loser"

val df = spark.read.parquet(path)

println("===== TOP 10 TEAMS BY PAGERANK (WINNER -> LOSER) =====")

df.orderBy(desc("pagerank"))
  .limit(10)
  .show(false)
